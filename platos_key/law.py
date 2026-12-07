"""Fit the registered models without consulting held-out widths; replay measured outcomes."""

import argparse
import hashlib
import io
import json
import math
import unicodedata
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "evidence/h04-prereg.json").read_bytes())


def line(x, y, positive=False):
    x, y = np.array(x), np.array(y)
    dx = x-x.mean()
    b = float(dx@(y-y.mean())/(dx@dx)) if dx@dx else 0.
    b = max(0., b) if positive else b
    return [float(y.mean()-b*x.mean()), b]


def compare(groups):
    expected = {p+"/"+m for p in PLAN["pairs"] for m in PLAN["methods"]}
    if groups.keys() != expected:
        raise ValueError("incomplete or unexpected pair-method grid")
    models, losses = {}, {"rank": 0., "tail": 0.}
    for group, rows in groups.items():
        if sorted(r["d"] for r in rows) != sorted(PLAN["widths_fit"]+PLAN["widths_holdout"]):
            raise ValueError(f"{group}: incomplete or duplicate widths")
        fit = [r for r in rows if r["d"] in PLAN["widths_fit"]]
        y = [r["residual"] for r in fit]
        models[group] = {"flat": float(np.mean(y)),
                         "swap": line([math.log2(r["d"]) for r in fit], [r["swap"] for r in fit])}
        for f in losses:
            a, b = line([r[f] for r in fit], y, positive=True)
            models[group][f] = [a, b]
            losses[f] += sum((a+b*r[f]-r["residual"])**2 for r in fit)
    family = min(losses, key=losses.get)
    report = {"family": family, "fit_sse": losses, "groups": {}, "verdict": "SURVIVES"}
    for group, rows in groups.items():
        model = models[group]
        a, b = model[family]
        c, s = model["swap"]
        checks = []
        for r in sorted(rows, key=lambda r: r["d"]):
            if r["d"] not in PLAN["widths_holdout"]:
                continue
            pred, obs = a+b*r[family], r["residual"]
            factor = max(pred/obs, obs/pred) if min(obs, pred) > 0 else None
            sp = min(1., max(0., c+s*math.log2(r["d"])))
            checks.append({"d": r["d"], "pred": pred, "obs": obs, "factor": factor,
                           "swap_prediction": sp, "swap_observed": r["swap"], "swap_AE": abs(sp-r["swap"])})
        sse = sum((h["pred"]-h["obs"])**2 for h in checks)
        flat = sum((model["flat"]-h["obs"])**2 for h in checks)
        ok = b > 0 and sse < flat and all(h["factor"] is not None and h["factor"] <= 2 for h in checks)
        report["groups"][group] = {"models": model, "holdout": checks, "sse": sse,
                                   "flat_sse": flat, "passed": ok}
        if not ok:
            report["verdict"] = "KILL"
    return report


def crossings(ds, errors, epsilon):
    return next((d for d, e in zip(ds, errors, strict=True) if e <= epsilon), None)


def point_metrics(pair, p):
    target = [s[2] for s in pair["swaps"]]
    if not target:
        raise ValueError("no causal swaps available")
    def rate(out):
        return sum(a == b for a, b in zip(out, target, strict=True))/len(target)
    lam = np.array(pair["lambda"])
    k = lam.sum()**2/(lam@lam)
    a = p["aligned"]
    return {"d": p["d"], "rank": math.sqrt(k/p["d"]), "tail": math.sqrt(lam[p["d"]:].sum()/lam.sum()),
            "k_eff": k, "residual": math.sqrt(sum(a["err2"])/sum(a["energy"])),
            "cosine": float(np.mean(a["cos"])), "swap": rate(a["argmax"]),
            "random": rate(p["random"]["argmax"]), "shuffled": rate(p["shuffled"]["argmax"]),
            "no_swap": rate(pair["anchors"]["no_swap"]), "self": rate(pair["anchors"]["self"]),
            "n_swaps": len(target)}


def cluster_crossings(points, subjects):
    labels, inv = np.unique(subjects, return_inverse=True)
    ds = [p["d"] for p in points]
    def sums(key):
        return np.array([np.bincount(inv, p["aligned"][key]) for p in points])
    num, den = sums("err2"), sums("energy")
    weights = np.random.default_rng(2026).multinomial(len(labels), [1/len(labels)]*len(labels), size=500)
    means = np.sqrt(num.sum(1)/den.sum(1))
    samples = np.sqrt((weights@num.T)/(weights@den.T))
    result = {}
    for eps in PLAN["epsilons"]:
        draws = [crossings(ds, sample, eps) for sample in samples]
        finite = [x for x in draws if x is not None]
        result[str(eps)] = {"observed": crossings(ds, means, eps), "no_cross_fraction": 1-len(finite)/len(draws),
                            "conditional_95": np.quantile(finite, [.025, .975], method="nearest").tolist()
                            if finite else None}
    return result


def read_archive(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        raw = {}
        for name, digest in manifest["sha256"].items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"invalid digest: {name}")
            if name.endswith(".json"):
                raw[name[:-5]] = json.loads(data)
            else:
                raw[name[:-4]+"_keys"] = np.load(io.BytesIO(data), allow_pickle=False)
    return raw


def analyze(raw):
    groups, mins, meta = {}, {}, {}
    for name in PLAN["pairs"]:
        pair = raw[name]
        meta[name] = {k: len(v) for k, v in pair["splits"].items()}
        meta[name].update(n_joint_test=len(pair["jointly_recalled_test"]), n_swaps=len(pair["swaps"]))
        subjects = [unicodedata.normalize("NFC", raw["facts"]["facts"][i]["subject"].strip()).casefold()
                    for i in pair["splits"]["test"]]
        for method in PLAN["methods"]:
            g = name+"/"+method
            points = sorted((p for p in pair["points"] if p["method"] == method), key=lambda p:p["d"])
            groups[g] = [point_metrics(pair, p) for p in points]
            mins[g] = cluster_crossings(points, subjects)
    report = compare(groups)
    report.update(points=groups, grid_min=mins, population=meta,
                  controls_pass=all(max(p["random"], p["shuffled"]) <= p["no_swap"]+.10
                                    for pts in groups.values() for p in pts))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(read_archive(args.archive))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print(result["verdict"], result["family"], "negative controls", result["controls_pass"])
