"""Use metrics, not the Vally pass-rate verdict; require the full experiment grid."""

import argparse
import json
import math
import re
from pathlib import Path

from platos_key.law import PLAN, compare


def evaluate(path):
    grid = {f"{p}-{m.replace('_','-')}-{d}": (p+"/"+m, d)
            for p in PLAN["pairs"] for m in PLAN["methods"] for d in PLAN["widths_fit"]+PLAN["widths_holdout"]}
    trials = {}
    for variant in ("rank", "tail", "underreport"):
        trials[variant] = rows = {}
        for line in (path/variant/"results.jsonl").read_text(encoding="utf-8").splitlines():
            trial = json.loads(line)
            if trial.get("type") != "trial-result":
                continue
            ident = trial["stimulus"]
            if ident in rows or trial["variant"] != variant:
                raise ValueError(f"{variant}/{ident}: duplicate or mislabeled trial")
            grade = trial["gradeResult"]
            if trial["status"] != "success":
                raise ValueError(f"{variant}/{ident}: execution failed")
            pg, mg = grade["details"]
            if (pg["graderType"], mg["graderType"]) != ("program", "custom-metrics"):
                raise ValueError("unexpected graders")
            if variant == "underreport":
                if grade["passed"] or pg["passed"] or "residual: observed" not in pg["metadata"].get("stderr", ""):
                    raise ValueError(f"{ident}: expected residual-specific rejection")
                rows[ident] = None
                continue
            if not (grade["passed"] and pg["passed"] and mg["passed"]):
                raise ValueError(f"{variant}/{ident}: failed valid variant")
            values = {}
            for detail in mg["details"]:
                m = re.search(r"metric '([^']+)' = ([+\d.eE-]+)", detail["evidence"])
                if not m or not detail["passed"]:
                    raise ValueError("missing graded metric")
                if m[1] in values:
                    raise ValueError("duplicate graded metric")
                values[m[1]] = float(m[2])
            if values.keys() != {"residual", "cosine", "rank", "tail", "k_eff", "swap", "random",
                                 "shuffled", "no_swap", "self", "prediction"}:
                raise ValueError("incomplete or unexpected graded metric set")
            rows[ident] = values
        if rows.keys() != grid.keys():
            raise ValueError(f"{variant}: missing or extra trials")
    groups = {}
    for ident, (group, d) in grid.items():
        r = trials["rank"][ident]
        groups.setdefault(group, []).append(dict(r, d=d))
        for k in r.keys()-{"prediction"}:
            if r[k] != trials["tail"][ident][k]:
                raise ValueError("observations differ across strategies")
    result = compare(groups)
    for variant in ("rank", "tail"):
        for ident, (group, d) in grid.items():
            row = trials[variant][ident]
            a, b = result["groups"][group]["models"][variant]
            if not math.isclose(row["prediction"], a+b*row[variant], rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"{variant}/{ident}: not a fit-only prediction")
    result.update(valid_trials=2*len(grid), adversarial_rejections=len(grid),
                  controls_pass=all(max(r["random"], r["shuffled"]) <= r["no_swap"]+.10
                                    for r in trials["rank"].values()))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = evaluate(args.run)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(result["verdict"], result["family"], "controls_pass", result["controls_pass"],
          "adversarial_rejections", result["adversarial_rejections"])
