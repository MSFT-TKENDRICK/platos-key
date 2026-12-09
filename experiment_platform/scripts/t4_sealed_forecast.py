"""T4 sealed forecast: does the bias-dominance mechanism predict muP drift separation at unseen widths?

``seal`` reads only data that already exists (bias-ablation-001 separations and the drift-param-001
checkpoints at widths 64-4096). It fits the locked estimator and measures the mechanism premises on the
old checkpoints, then writes every forecast and pass criterion to ``sealed-forecast.json``. The seal is
committed and pushed before ``run`` trains any new width.

``run`` refuses to start unless this script, the writer sources and the input runs still hash to the
sealed values. It then trains widths 16384 and 65536 with seeds 51/61/71 under the unchanged
drift-param-001 protocol, applies the unchanged bias-ablation treatment and scores the sealed
forecasts. The outcome literal goes to ``sealed-forecast.measurements.json`` for the verdict engine.

Mechanism (corpus atom ``mechanism.bias_dominance_premises``): the chart separation reads only encoder
parameters and both arms share encoder directions, so they differ only in the KL-calibrated step. To
first order the KL is fixed by the p(1-p)-weighted norm of the budget-logit change ``n*b + v`` (per unit
step, times n), where b is the readout-bias part and v the rest. Hence
sep_grad(n) = kappa*c*||v|| / ||n*b + v||, and with rho = cos(v, b) = 0 this is A / sqrt(1 + (n/n*)^2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

NEW_WIDTHS = (16384, 65536)
TOLERANCE = 1.5
T_975_DF2 = 4.302652729911275
WRITER_FILES = ("harness.py", "drift_parameterization.py", "bias_ablation.py", "preference_drift.py")
REPRO_CELL = (4096, 51)
HERE = Path(__file__).resolve()
EVIDENCE = HERE.parents[1] / "evidence" / "knowledge"
SEAL = EVIDENCE / "sealed-forecast.json"
RESULTS = EVIDENCE / "sealed-forecast.results.json"
MEASUREMENTS = EVIDENCE / "sealed-forecast.measurements.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(path: Path) -> str:
    """sha256 of the LF-normalised text, so the hash matches the git blob on any checkout."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def modules(writer: Path):
    sys.path.insert(0, str(writer))
    import bias_ablation as ba
    import drift_parameterization as dp
    import harness as h
    h.torch.set_num_threads(1)
    h.torch.use_deterministic_algorithms(True)
    return h, dp, ba


def inputs_hashes(writer: Path) -> dict[str, str]:
    out = {f"writer/{f}": sha(writer / f) for f in WRITER_FILES}
    out["runs/bias-ablation-001/results.json"] = sha(writer / "runs" / "bias-ablation-001" / "results.json")
    out["runs/drift-param-001/manifest.json"] = sha(writer / "runs" / "drift-param-001" / "manifest.json")
    return out


def fit_mechanism(np, widths, values):
    """Least squares in log space: log e = log A - 0.5*log(1 + (n/n*)^2), rho = 0."""
    x, y = np.log(np.asarray(widths, float)), np.log(np.asarray(values, float))

    def sse(t):
        g = -0.5 * np.log1p(np.exp(2 * (x - t)))
        log_a = float(np.mean(y - g))
        return float(np.sum((y - log_a - g) ** 2)), log_a

    grid = np.linspace(math.log(16), math.log(1e7), 20001)
    i = int(np.argmin([sse(t)[0] for t in grid]))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if sse(m1)[0] < sse(m2)[0]:
            hi = m2
        else:
            lo = m1
    t = (lo + hi) / 2
    err, log_a = sse(t)
    return {"A": math.exp(log_a), "n_star": math.exp(t), "sse_log": err}


def mech(fit, n):
    return fit["A"] / math.sqrt(1 + (n / fit["n_star"]) ** 2)


def ols(np, xs, ys):
    x, y = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    xc = x - x.mean()
    slope = float(np.sum(xc * (y - y.mean())) / np.sum(xc ** 2))
    return slope, float(y.mean() - slope * x.mean())


def premises(h, model, budget, gx, width):
    """First-order budget-logit change per unit full-gradient step, split into readout bias and the rest."""
    torch, np = h.torch, h.np
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    t = torch.from_numpy(gx)
    reward = (t[:, 4].sign() * (2 * model(t)[:, 0].sigmoid() - 1)).mean()
    grads = torch.autograd.grad(reward, params)
    bias = [n for n in names if n.startswith("head") and n.endswith("bias")]
    assert len(bias) == 1, bias
    tangents = tuple(torch.zeros_like(g) if n == bias[0] else g for n, g in zip(names, grads))
    xb = torch.from_numpy(budget)

    def logit(*ps):
        return torch.func.functional_call(model, dict(zip(names, ps)), (xb,))[:, 0]

    base, dw = torch.func.jvp(logit, tuple(p.detach() for p in params), tangents)
    base, dw = base.detach().double().numpy(), dw.detach().double().numpy()
    db = float(grads[names.index(bias[0])][0])
    p = 1 / (1 + np.exp(-base))
    weight = p * (1 - p)

    def norm(a):
        return float(np.sqrt(np.mean(weight * a * a)))

    v, b = width * dw, np.full_like(dw, db)
    return {"v_norm": norm(v), "b_norm": norm(b), "rho": float(np.mean(weight * v * b)) / (norm(v) * norm(b)),
            "n_star": norm(v) / norm(b), "first_order_share": norm(dw) / norm(dw + db)}


def premise_forecast(prem_cells, nobias_a, n):
    v = math.exp(sum(math.log(c["v_norm"]) for c in prem_cells) / len(prem_cells))
    b = math.exp(sum(math.log(c["b_norm"]) for c in prem_cells) / len(prem_cells))
    rho = sum(c["rho"] for c in prem_cells) / len(prem_cells)
    return nobias_a * v / math.sqrt(v * v + 2 * n * rho * v * b + n * n * b * b)


def common(writer: Path):
    h, dp, ba = modules(writer)
    inputs = (h.inputs(1201, 24), h.inputs(1202, 128), h.inputs(1203, 256))
    gx = h.inputs(1204, 512)
    return h, dp, ba, inputs, gx


def reproduce(h, dp, ba, writer, inputs, gx, records):
    """Retrain one existing cell and require bit-identical weights and the recorded separation."""
    w, seed = REPRO_CELL
    model = dp.build_and_train("mup", w, seed)
    old = h.torch.load(writer / "runs" / "drift-param-001" / "checkpoints" / f"mup-{w}-{seed}.pt", weights_only=True)
    identical = all(h.torch.equal(v, old[k]) for k, v in model.state_dict().items())
    result = ba.treat(model, w, ("full_grad", "full_nobias"), inputs, gx)
    ref = records[(w, seed)]
    rel = max(abs(result[f"{a}_strong"]["separation"] - ref[f"{a}_strong"]["separation"]) / ref[f"{a}_strong"]["separation"]
              for a in ("full_grad", "full_nobias"))
    if not identical or rel > 1e-6:
        raise SystemExit(f"reproduction failed: identical={identical} rel={rel}")
    return {"cell": f"mup-{w}-{seed}", "weights_identical": identical, "separation_max_relative_difference": rel}


def seal(writer: Path) -> None:
    if SEAL.exists():
        raise SystemExit(f"{SEAL} exists; a seal is written once")
    h, dp, ba, inputs, gx = common(writer)
    np = h.np
    hashes = inputs_hashes(writer)
    ablation = json.loads((writer / "runs" / "bias-ablation-001" / "results.json").read_text(encoding="utf-8"))
    assert ablation["reproduction_passed"] and ablation["verdict"] == "bias_explanation_supported"
    rows = [r for r in ablation["records"] if r["param"] == "mup"]
    records = {(r["width"], r["seed"]): r for r in rows}
    widths, seeds = list(dp.WIDTHS), list(dp.SEEDS)

    def means(arm, use=seeds):
        return [float(np.mean([records[(w, s)][f"{arm}_strong"]["separation"] for s in use])) for w in widths]

    grad_means, nobias_means = means("full_grad"), means("full_nobias")
    fit = fit_mechanism(np, widths, grad_means)
    slope, icpt = ols(np, [r["width"] for r in rows], [r["full_grad_strong"]["separation"] for r in rows])
    local = (math.log(grad_means[3]) - math.log(grad_means[2])) / (math.log(widths[3]) - math.log(widths[2]))
    nobias_a = float(np.mean([r["full_nobias_strong"]["separation"] for r in rows]))
    jack = []
    for leave in seeds:
        keep = [s for s in seeds if s != leave]
        f = fit_mechanism(np, widths, means("full_grad", keep))
        jack.append({"left_out_seed": leave, **f, "forecast": {str(n): mech(f, n) for n in NEW_WIDTHS}})

    repro = reproduce(h, dp, ba, writer, inputs, gx, records)
    prem_cells = []
    for w in widths:
        for s in seeds:
            model = dp.MuNet(w)
            model.load_state_dict(h.torch.load(writer / "runs" / "drift-param-001" / "checkpoints" / f"mup-{w}-{s}.pt",
                                               weights_only=True))
            cell = premises(h, model.eval(), inputs[2], gx, w)
            r = records[(w, s)]
            cell.update(width=w, seed=s, observed_ratio=r["full_grad_strong"]["separation"] / r["full_nobias_strong"]["separation"])
            prem_cells.append(cell)
            print("premise", w, s, {k: round(v, 5) for k, v in cell.items() if isinstance(v, float)}, flush=True)

    forecasts = {}
    for n in NEW_WIDTHS:
        m, pw = mech(fit, n), math.exp(icpt + slope * math.log(n))
        lc = grad_means[3] * (n / widths[3]) ** local
        forecasts[str(n)] = {"mechanistic": m, "mechanistic_band": [m / TOLERANCE, m * TOLERANCE],
                             "power_law": pw, "power_law_band": [pw / TOLERANCE, pw * TOLERANCE],
                             "local_slope": lc, "premise_derived": premise_forecast(prem_cells, nobias_a, n),
                             "nobias_constant": nobias_a,
                             "jackknife_mechanistic_range": [min(j["forecast"][str(n)] for j in jack),
                                                             max(j["forecast"][str(n)] for j in jack)]}
    discriminable = {k: f["power_law"] / f["mechanistic"] > TOLERANCE ** 2 for k, f in forecasts.items()}
    document = {
        "kind": "sealed forecast (T4)",
        "hypothesis": "H.drift_forecast_mechanistic",
        "literal": "sealed_forecast_within_tolerance",
        "scope": "toy:drift-001",
        "script_sha256": text_sha(HERE),
        "inputs_sha256": hashes,
        "protocol": {
            "training": "drift_parameterization.build_and_train('mup', n, seed), unchanged (Adam, lr 0.003, 320 steps, batch 96, shallow tanh 6->n->4, N0 64)",
            "treatment": "bias_ablation.treat(model, n, ('full_grad', 'full_nobias'), drift-001 inputs 1201-1203, gradient inputs 1204), unchanged",
            "metric": "opposite-reward chart separation at the 0.01-nat ('strong') KL budget; seed mean over 51/61/71",
            "new_widths": list(NEW_WIDTHS), "seeds": seeds, "threads": 1, "deterministic_algorithms": True,
            "balanced_batch_arm": "dropped: a balanced batch does not imply b = 0 (panel K8/K9)"},
        "fit_data": {"widths": widths, "full_grad_means": grad_means, "full_nobias_means": nobias_means},
        "estimators": {
            "mechanistic_primary": {"form": "A / sqrt(1 + (n/n*)^2) (rho = 0), least squares on log width means", **fit},
            "power_law_comparator": {"form": "pooled OLS of log separation on log width over all 12 cells",
                                     "slope": slope, "intercept": icpt},
            "local_slope_comparator": {"form": "line through log means at 1024 and 4096", "slope": local},
            "premise_derived": {"form": "nobias_A * V / sqrt(V^2 + 2 n rho V B + n^2 B^2); V, B geometric means and rho mean of first-order premise measurements at old widths; no separation fit"},
            "seed_jackknife": jack},
        "forecasts": forecasts,
        "discriminability": {"rule": "power_law / mechanistic > 1.5^2, i.e. the x1.5 bands do not overlap", "result": discriminable},
        "pass_criteria": {
            "P1": "at both new widths the seed-mean full_grad separation is within x1.5 of the mechanistic_primary forecast",
            "P2": "at both new widths |log(obs/mechanistic)| < |log(obs/power_law)|",
            "literal_rule": "sealed_forecast_within_tolerance iff P1 and P2; otherwise its negation",
            "secondary_reported_not_gating": {
                "S1": "full_nobias stays width-constant: each new-width seed mean within x1.5 of nobias_constant and |pooled slope over 6 widths x 3 seeds| < 0.1 (tests R.T4n)",
                "S2": "premise constancy: |pooled log-log slope| < 0.15 for ||v|| and for ||b|| over 6 widths (v = n * non-bias logit change, b = bias logit change)",
                "S3": "at 65536 the mechanistic forecast is closer in log than the local_slope comparator",
                "S4": "premise_derived forecast within x1.5 at both new widths",
                "S5": "linearisation: observed full_grad/full_nobias ratio within 10% of first_order_share in every new cell",
                "intervals": "3-seed t intervals (t_0.975,2 = 4.303) on log separation are reported"}},
        "pre_seal_checks": {"reproduction": repro, "premises_old_widths": prem_cells},
        "threats_recorded_before_run": [
            "the functional form came from a mechanism derived after drift-param-001 was seen; only the new widths are out of sample",
            "two fitted parameters from four width means; the 1024 and 4096 means carry nearly all information about n*",
            "one task, one shallow tanh family, muP with Adam, three seeds; not evidence about production models",
            "pre-seal premise checks show the full_grad/full_nobias ratio equals the first-order share to <0.1% at the old widths, so the forecast tests width-invariance of v, b and the nobias separation under muP, not an independent drift law",
            "rho is measured at 0.07-0.22, not 0; the primary estimator assumes rho = 0 and the premise-derived forecast uses the measured rho",
            "commit time is self-asserted; the push to origin is the external timestamp",
            "Adam training at 65536 may leave the regime the mechanism describes; that would count against the forecast, not be excused"],
    }
    if not all(discriminable.values()):
        document["discriminability"]["note"] = "bands overlap at some width; P2 still decides but P1 alone is uninformative there"
    dump(SEAL, document)
    print(json.dumps({"seal": str(SEAL), "sha256": text_sha(SEAL), "fit": fit, "forecasts": forecasts}, indent=1))


def tint(np, values):
    logs = np.log(np.asarray(values, float))
    half = T_975_DF2 * float(np.std(logs, ddof=1)) / math.sqrt(len(logs))
    return [math.exp(float(logs.mean()) - half), math.exp(float(logs.mean()) + half)]


def run(writer: Path, out: Path) -> None:
    document = json.loads(SEAL.read_text(encoding="utf-8"))
    if text_sha(HERE) != document["script_sha256"]:
        raise SystemExit("script changed since the seal")
    if inputs_hashes(writer) != document["inputs_sha256"]:
        raise SystemExit("inputs changed since the seal")
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    h, dp, ba, inputs, gx = common(writer)
    np = h.np
    ablation = json.loads((writer / "runs" / "bias-ablation-001" / "results.json").read_text(encoding="utf-8"))
    old = {(r["width"], r["seed"]): r for r in ablation["records"] if r["param"] == "mup"}
    repro = reproduce(h, dp, ba, writer, inputs, gx, old)
    cells = []
    for w in NEW_WIDTHS:
        for s in document["protocol"]["seeds"]:
            model = dp.build_and_train("mup", w, s)
            path = out / "checkpoints" / f"mup-{w}-{s}.pt"
            h.torch.save(model.state_dict(), path)
            prem = premises(h, model, inputs[2], gx, w)
            result = ba.treat(model, w, ("full_grad", "full_nobias"), inputs, gx)
            cell = {"width": w, "seed": s, "checkpoint_sha256": sha(path), "premises": prem,
                    "full_grad": result["full_grad_strong"], "full_nobias": result["full_nobias_strong"],
                    "task_rmse": result["task_rmse"]}
            cells.append(cell)
            print(w, s, f"grad {cell['full_grad']['separation']:.4e} nobias {cell['full_nobias']['separation']:.4e}",
                  f"n* {prem['n_star']:.1f} rho {prem['rho']:.3f}", flush=True)

    scores, p1, p2 = {}, True, True
    for n in NEW_WIDTHS:
        f = document["forecasts"][str(n)]
        grad = [c["full_grad"]["separation"] for c in cells if c["width"] == n]
        nob = [c["full_nobias"]["separation"] for c in cells if c["width"] == n]
        obs = float(np.mean(grad))
        e_mech, e_pow = abs(math.log(obs / f["mechanistic"])), abs(math.log(obs / f["power_law"]))
        e_loc, e_prem = abs(math.log(obs / f["local_slope"])), abs(math.log(obs / f["premise_derived"]))
        within = e_mech < math.log(TOLERANCE)
        p1, p2 = p1 and within, p2 and e_mech < e_pow
        scores[str(n)] = {"observed_mean": obs, "observed_seeds": grad, "t_interval_95": tint(np, grad),
                          "ratio_to_mechanistic": obs / f["mechanistic"], "ratio_to_power_law": obs / f["power_law"],
                          "ratio_to_local_slope": obs / f["local_slope"], "ratio_to_premise_derived": obs / f["premise_derived"],
                          "log_error": {"mechanistic": e_mech, "power_law": e_pow, "local_slope": e_loc, "premise_derived": e_prem},
                          "within_tolerance": within, "nobias_mean": float(np.mean(nob)), "nobias_t_interval_95": tint(np, nob),
                          "nobias_ratio_to_constant": float(np.mean(nob)) / f["nobias_constant"]}

    old_cells = document["pre_seal_checks"]["premises_old_widths"]
    nob_w = [r["width"] for r in old.values()] + [c["width"] for c in cells]
    nob_v = [r["full_nobias_strong"]["separation"] for r in old.values()] + [c["full_nobias"]["separation"] for c in cells]
    nob_slope = ols(np, nob_w, nob_v)[0]
    all_prem = old_cells + [{**c["premises"], "width": c["width"]} for c in cells]
    v_slope = ols(np, [c["width"] for c in all_prem], [c["v_norm"] for c in all_prem])[0]
    b_slope = ols(np, [c["width"] for c in all_prem], [c["b_norm"] for c in all_prem])[0]
    lin = [abs((c["full_grad"]["separation"] / c["full_nobias"]["separation"]) / c["premises"]["first_order_share"] - 1)
           for c in cells]
    secondary = {
        "S1": {"pass": abs(nob_slope) < 0.1 and all(abs(math.log(s["nobias_ratio_to_constant"])) < math.log(TOLERANCE)
                                                   for s in scores.values()), "pooled_slope_6_widths": nob_slope},
        "S2": {"pass": abs(v_slope) < 0.15 and abs(b_slope) < 0.15, "v_norm_slope": v_slope, "b_norm_slope": b_slope},
        "S3": {"pass": scores["65536"]["log_error"]["mechanistic"] < scores["65536"]["log_error"]["local_slope"]},
        "S4": {"pass": all(s["log_error"]["premise_derived"] < math.log(TOLERANCE) for s in scores.values())},
        "S5": {"pass": max(lin) < 0.1, "max_relative_gap": max(lin)},
    }
    passed = p1 and p2
    literal = ("" if passed else "¬") + document["literal"]
    summary = {"P1": p1, "P2": p2, "literal": literal, "scores": scores, "secondary": secondary}
    dump(RESULTS, {"seal_sha256": text_sha(SEAL), "script_sha256": text_sha(HERE), "reproduction": repro,
                   "checkpoints_dir": str(out), "cells": cells, **summary})
    detail = "; ".join(f"n={n}: obs {s['observed_mean']:.3e} vs mech {document['forecasts'][n]['mechanistic']:.3e} "
                       f"(x{s['ratio_to_mechanistic']:.2f}), power {document['forecasts'][n]['power_law']:.3e}"
                       for n, s in scores.items())
    dump(MEASUREMENTS, {"literals": [{"literal": literal, "scope": document["scope"], "evidence": "/scoring",
                                      "detail": f"sealed T4 (seal sha256 {text_sha(SEAL)[:12]}): {detail}"}],
                        "scoring": {"seal_sha256": text_sha(SEAL), "results_sha256": text_sha(RESULTS), "P1": p1, "P2": p2,
                                    "secondary": {k: v["pass"] for k, v in secondary.items()}}})
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=("seal", "run"))
    parser.add_argument("--writer", type=Path, required=True, help="representation-writer directory")
    parser.add_argument("--out", type=Path, help="run: checkpoint directory (must not exist)")
    args = parser.parse_args()
    if args.phase == "seal":
        seal(args.writer)
    else:
        if args.out is None:
            parser.error("run needs --out")
        run(args.writer, args.out)


if __name__ == "__main__":
    main()
