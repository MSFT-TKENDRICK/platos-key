"""Enforce Vally comparisons, including the intended program-grader failures."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from compare_cost import load_variant

parser = argparse.ArgumentParser()
parser.add_argument("main", type=Path)
parser.add_argument("adversary", type=Path)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
reports = []
for parent, baseline, candidate, verdict, code in [
    (args.main, "champion-l6", "searched-threshold", "WIN", 0),
    (args.main, "static-greedy-threshold", "searched-threshold", "BELOW_KILL_THRESHOLD", 1),
    (args.adversary, "champion-l6", "wrong", "INVALID", 2),
    (args.adversary, "champion-l6", "underreport", "INVALID", 2),
]:
    matches = list(parent.glob(f"*/{candidate}/results.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"{parent}: expected one {candidate} run, got {len(matches)}")
    path, = matches
    valid, errors = load_variant(path.parents[1] / baseline / "results.jsonl")
    if errors or set(valid) != {"state-cell", "walk", "full-core"}:
        raise ValueError(f"baseline failed: {errors}")
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("compare_cost.py")),
                           str(path.parents[1]), "--baseline", baseline, "--candidate", candidate,
                           "--min-reduction", "0.05", "--stimulus", "full-core"],
                          capture_output=True, text=True)
    if proc.returncode != code:
        raise ValueError(f"unexpected comparator exit {proc.returncode}: {proc.stdout} {proc.stderr}")
    report = json.loads(proc.stdout)
    if report["verdict"] != verdict:
        raise ValueError(report)
    if verdict == "INVALID":
        # A missing interpreter, crashed executor or grader error is not an
        # adversarial control. Check every trial reached the intended property.
        bad = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            trial = json.loads(line)
            if trial.get("type") == "trial-result":
                details = trial["gradeResult"]["details"]
                grader, = [g for g in details if g["graderType"] == "program"]
                site = "Rejected: equivalence at" if candidate == "wrong" else "Rejected: misreported cost:"
                if (trial["status"] != "success" or grader["passed"]
                        or site not in grader.get("metadata", {}).get("stderr", "")):
                    raise ValueError(f"wrong failure for {candidate}: {grader}")
                bad[trial["stimulus"]] = site
        if set(bad) != {"state-cell", "walk", "full-core"}:
            raise ValueError(f"incomplete negative control: {bad}")
        report["verified_failure_sites"] = bad
    reports.append(report)
args.out.write_text(json.dumps(reports, indent=2)+"\n", encoding="utf-8")
print(" / ".join(r["verdict"] for r in reports))
