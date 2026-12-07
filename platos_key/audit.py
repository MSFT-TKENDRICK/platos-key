"""Recompute the finite-matrix bounds and archived per-row residuals from raw keys."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .law import PLAN, analyze, read_archive
from .width import basis, fit_point, row_metrics


def jl_single_vector_check():
    # For even d,D-d the beta CDF is a finite binomial sum.
    D, d, rho = 960, 128, .5
    a, n = d//2, D//2-1
    def binomial_sum(indices, x):
        return math.fsum(math.exp(math.log(math.comb(n, j)) + j*math.log(x) +
                                  (n-j)*math.log1p(-x)) for j in indices)
    exact_numeric = (binomial_sum(range(a, n+1), (1-rho)*d/D)
                     + binomial_sum(range(a), (1+rho)*d/D))
    t = rho/(2+rho)
    h = t*t/4-t**3/6
    bound = min(1., 2*(math.exp(-d*h)+math.exp(-D*h)))
    if not 0 < exact_numeric <= bound < 1:
        raise ValueError("failed finite-dimensional JL probability check")
    return {"D": D, "d": d, "N": 1, "rho": rho, "beta_tail_probability": exact_numeric,
            "chernoff_upper": bound}


def audit(raw):
    results = {}
    for pair in PLAN["pairs"]:
        r = raw[pair]
        x, y = [raw[role+"_keys"].astype(float) for role in pair.split("-")]
        train, test = r["splits"]["train"], r["splits"]["test"]
        x -= x[train].mean(0)
        y -= y[train].mean(0)
        H, Y = x[test], y[test]
        norm = np.linalg.norm(Y)
        sv = np.linalg.svd(Y, compute_uv=False)
        for method in PLAN["methods"]:
            group = results[pair+"/"+method] = []
            md = max(PLAN["widths_fit"]+PLAN["widths_holdout"])
            a, b = [basis(z[train], method, md, seed) for z, seed in ((x, 42), (y, 43))]
            for p in (p for p in r["points"] if p["method"] == method):
                d = p["d"]
                A, B = a[:, :d], b[:, :d]
                X, V = x[train]@A, y[train]@B
                U, W = H@A, Y@B
                s = np.linalg.norm(V)/np.linalg.norm(X)
                # R0=I, s0=s. Always legal; not assumed to be a good reference.
                delta = X.T@(V-s*X)
                sigma = np.linalg.svd(X, compute_uv=False)[-1]
                perturb = min(2., 2*np.linalg.norm(delta)/(s*sigma**2)) if sigma else 2.
                mismatch = np.linalg.norm(W-s*U)
                tail = np.linalg.norm(Y-W@B.T)
                upper = math.hypot(tail, mismatch+np.linalg.norm(U)*s*perturb)/norm
                lower = np.linalg.norm(sv[d:])/norm
                pred = fit_point(x[train], y[train], a, b, d)(H)
                err, en, cos = row_metrics(pred, Y, y[train].mean(0))
                for actual, key in ((err, "err2"), (en, "energy"), (cos, "cos")):
                    np.testing.assert_allclose(actual, p["aligned"][key], rtol=2e-8, atol=1e-10)
                E = np.sqrt(err.sum()/en.sum())
                if not lower-1e-9 <= E <= upper+1e-9:
                    raise ValueError(f"{pair}/{method}/{d}: failed full-space bound")
                row = {"d": d, "lower": lower, "residual": E, "upper": upper, "perturb": perturb,
                       "sigma_min": sigma, "scale": s}
                if method == "random_projection":
                    rho, t = .5, .5/2.5
                    h = t*t/4-t**3/6
                    ratios = [np.sum(zp*zp, axis=1)*z.shape[1]/(d*np.sum(z*z, axis=1))
                              for zp, z in ((U, H), (W, Y))]
                    row.update(rho=rho, max_squared_distortion=max(np.max(abs(v-1)) for v in ratios),
                               joint_failure_bound=min(1., sum(2*len(z)*(math.exp(-d*h)+math.exp(-z.shape[1]*h))
                                                               for z in (H, Y))))
                group.append(row)
    return results


def effect(report, bounds):
    out = {"schema": "h04.effect/1", "params": None, "gates": None, "verdict": report["verdict"],
           "family": report["family"], "groups": {}}
    for g, points in report["points"].items():
        lo, hi = points[0], points[-1]
        gaps = [p["swap"]-max(p["random"], p["shuffled"]) for p in points]
        out["groups"][g] = {
            "residual_change_4_to_128": hi["residual"]-lo["residual"],
            "residual_change_per_width_doubling": (hi["residual"]-lo["residual"])/math.log2(hi["d"]/lo["d"]),
            "min_width": report["grid_min"][g],
            "swap_rate_change_per_doubling": report["groups"][g]["models"]["swap"][1],
            "swap_rate_change_4_to_128": hi["swap"]-lo["swap"],
            "aligned_minus_strongest_control": {"d4": gaps[0], "d128": gaps[-1], "delta": gaps[-1]-gaps[0]},
            "bound_slack": {str(r["d"]): {"above_lower": r["residual"]-r["lower"],
                                            "below_upper": r["upper"]-r["residual"]} for r in bounds[g]},
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("outdir", type=Path)
    args = p.parse_args()
    raw = read_archive(args.archive)
    report, bounds = analyze(raw), audit(raw)
    for name, result in (("analysis", report), ("numeric-bounds", bounds), ("jl-probability", jl_single_vector_check()),
                         ("effect-vector", effect(report, bounds))):
        (args.outdir/f"h04-{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                                   encoding="utf-8", newline="\n")
    print(report["verdict"], report["family"], "control gate", report["controls_pass"])
