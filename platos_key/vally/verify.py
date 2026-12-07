import json
import math
import os
from pathlib import Path

ws = Path(os.environ.get("EVALUATE_WORKSPACE", "."))
gold = json.loads((Path(__file__).parent / "gold.json").read_bytes())
receipt = json.loads((ws / "fit-receipt.json").read_bytes())
got = json.loads((ws / "custom_metrics.json").read_bytes())
if receipt["fit"] != gold["fit"]:
    raise SystemExit("unexpected fit widths")
expected = dict(gold["metrics"], prediction=gold["predictions"][receipt["family"]])
if got.keys() != expected.keys():
    raise SystemExit("incomplete metrics")
for k, value in expected.items():
    if not math.isclose(value, got[k], rel_tol=1e-10, abs_tol=1e-12):
        raise SystemExit(f"{k}: observed {got[k]} != evidence {value}")
