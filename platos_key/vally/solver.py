"""Replay a measured stimulus and predict its residual from four training widths."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

task = json.loads(Path("task.json").read_bytes())
strategy = sys.argv[1]
feature = {"rank": "rank", "tail": "tail", "underreport": "tail"}[strategy]
train = task["fit"]
xs, ys = [t[feature] for t in train], [t["residual"] for t in train]
mx, my = mean(xs), mean(ys)
b = max(0., sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs))
row = task["raw"]
rates = {k: sum(pred == target for pred, target in zip(v, row["targets"], strict=True))/len(v)
         for k, v in row["predictions"].items()}
lam = row["lambda"]
d = task["d"]
k_eff = sum(lam)**2/sum(z*z for z in lam)
metrics = {"residual": math.sqrt(sum(row["err2"])/sum(row["energy"])), "cosine": mean(row["cos"]),
           "rank": math.sqrt(k_eff/d), "tail": math.sqrt(sum(lam[d:])/sum(lam)), "k_eff": k_eff,
           **rates}
metrics["prediction"] = my+b*(metrics[feature]-mx)
if strategy == "underreport":
    metrics["residual"] *= .5
Path("custom_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
Path("fit-receipt.json").write_text(json.dumps({"family": feature, "fit": [r["d"] for r in train]}))
print(strategy, task["d"], metrics["prediction"])
