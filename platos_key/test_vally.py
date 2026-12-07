import json
import tempfile
import unittest
from pathlib import Path

from platos_key.law import PLAN, line
from platos_key.vally.compare import evaluate


class VallyTest(unittest.TestCase):
    def test_passing_grades_cannot_hide_missing_metrics(self):
        widths = PLAN["widths_fit"]+PLAN["widths_holdout"]
        rows = {d: {"rank": 2/d**.5, "tail": 1/d, "residual": .25+2/d**.5, "swap": .2,
                    "shuffled": 0., "random": 0., "no_swap": 0., "self": .6,
                    "k_eff": 4.} for d in widths}  # intentionally missing cosine in both variants
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for var in ("rank", "tail", "underreport"):
                folder = root/var
                folder.mkdir()
                lines = []
                fit = [rows[d] for d in PLAN["widths_fit"]]
                f = "rank" if var == "rank" else "tail"
                a, b = line([r[f] for r in fit], [r["residual"] for r in fit], positive=True)
                for pair in PLAN["pairs"]:
                    for method in PLAN["methods"]:
                        for d, r in rows.items():
                            name = f"{pair}-{method.replace('_','-')}-{d}"
                            good = var != "underreport"
                            metrics = dict(r, prediction=a+b*r[f])
                            graders = [{"graderType": "program", "passed": good,
                                        "metadata": {"stderr": "" if good else "residual: observed mismatch"}},
                                       {"graderType": "custom-metrics", "passed": True, "details": [
                                           {"passed": True, "evidence": f"metric '{k}' = {v} satisfies all conditions"}
                                           for k, v in metrics.items()]}]
                            lines.append(json.dumps({"type": "trial-result", "status": "success",
                                                     "variant": var, "stimulus": name,
                                                     "gradeResult": {"passed": good, "details": graders}}))
                (folder/"results.jsonl").write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "metric set"):
                evaluate(root)
