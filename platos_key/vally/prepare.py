"""Generate actual trial tasks and independent grader fixtures from hash-checked evidence."""

import argparse
import json
from pathlib import Path

from platos_key.law import PLAN, analyze, read_archive

HERE = Path(__file__).resolve().parent


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")


def prepare(path):
    raw = read_archive(path)
    report = analyze(raw)
    folder = HERE/"fixtures"
    folder.mkdir(exist_ok=True)
    spec = {"name": "h04-width", "description": "Recompute empirical metrics and predict held-out widths.",
            "type": "capability", "agent_environment": {"files": [{"src": "solver.py", "dest": "solver.py"}]},
            "defaults": {"runs": 1, "timeout": "120s", "executor": {"name": "process", "config": {
                "program": "python", "args": ["solver.py", "rank"]}}}, "stimuli": []}
    for group, rows in report["points"].items():
        pair, method = group.split("/")
        fit = [{k: r[k] for k in ("d", "rank", "tail", "residual")} for r in rows if r["d"] in PLAN["widths_fit"]]
        for row in rows:
            d = row["d"]
            ident = f"{pair}-{method.replace('_','-')}-{d}"
            p = next(p for p in raw[pair]["points"] if p["method"] == method and p["d"] == d)
            tokens = {k: p[k]["argmax"] for k in ("shuffled", "random")}
            tokens.update(swap=p["aligned"]["argmax"], no_swap=raw[pair]["anchors"]["no_swap"],
                          self=raw[pair]["anchors"]["self"])
            data = {k: p["aligned"][k] for k in ("err2", "energy", "cos")}
            data.update(targets=[s[2] for s in raw[pair]["swaps"]], predictions=tokens,
                        **{"lambda": raw[pair]["lambda"]})
            dump(folder/(ident+".json"), {"d": d, "fit": fit, "raw": data})
            metrics = {k: v for k, v in row.items() if k not in ("d", "n_swaps")}
            preds = {}
            for f in ("rank", "tail"):
                a, b = report["groups"][group]["models"][f]
                preds[f] = a+b*row[f]
            dump(folder/(ident+"-gold.json"), {"fit": PLAN["widths_fit"], "metrics": metrics,
                                                "predictions": preds})
            gold = dict(metrics, prediction=preds["rank"])
            spec["stimuli"].append({
                "name": ident, "prompt": "Compute metrics and predict the current residual from fit widths.",
                "agent_environment": {"files": [{"src": "fixtures/"+ident+".json", "dest": "task.json"}]},
                "grading_environment": {"files": [{"src": "verify.py", "dest": ".vally-grading/verify.py"},
                                                   {"src": "fixtures/"+ident+"-gold.json",
                                                    "dest": ".vally-grading/gold.json"}]},
                "golden_command": "python solver.py rank", "golden_custom_metrics": {"inline": gold},
                "graders": [{"type": "program", "name": "evidence-"+ident, "config": {"program": "python",
                            "args": [".vally-grading/verify.py"], "timeout": "60s"}},
                            {"type": "custom-metrics", "name": "metrics-"+ident, "config": {"assertions":
                                [{"metric": k, "gt": -2} for k in gold]}}]})
    # JSON is a YAML 1.2 document; use stdlib for deterministic serialization.
    dump(HERE/"eval.yaml", spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    prepare(parser.parse_args().archive)
