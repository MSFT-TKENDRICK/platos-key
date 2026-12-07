"""Deterministic cost comparator for a Vally experiment run.

Vally's built-in experiment verdict compares pass rates only. This reads every
variant's results.jsonl, requires every trial to pass every grader, extracts the
``params`` custom metric, and decides win / tie / loss against the baseline.

Exit codes: 0 = candidate strictly better on total cost with no per-stimulus
regression, 1 = tie or loss, 2 = invalid evidence (missing/failed trials).
"""
import argparse
import json
import re
import sys
import math
from pathlib import Path

METRIC_RE = re.compile(r"metric '([^']+)' = (-?\d+(?:\.\d+)?)")


def load_variant(results: Path):
    costs, problems = {}, []
    for line in results.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "trial-result":
            continue
        stim = rec["stimulus"]
        grade = rec.get("gradeResult") or {}
        details = grade.get("details", [])
        if (rec.get("status") != "success" or grade.get("passed") is not True
                or sorted(g.get("graderType", "") for g in details) != ["custom-metrics", "program"]
                or not all(g.get("passed") is True for g in details)):
            problems.append(f"{stim}: trial status={rec.get('status')} passed={grade.get('passed')}")
            continue
        value = None
        for g in grade.get("details", []):
            if g.get("graderType") != "custom-metrics":
                continue
            for a in g.get("details", []):
                m = METRIC_RE.search(a.get("evidence", ""))
                if m and m.group(1) == "params":
                    value = float(m.group(2))
        if value is None or not math.isfinite(value) or not value.is_integer() or value <= 0:
            problems.append(f"{stim}: invalid params metric in grader evidence")
            continue
        if stim in costs:
            problems.append(f"{stim}: duplicate trial (runs>1 unsupported)")
        costs[stim] = value
    return costs, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--stimulus", choices=["full-core", "walk", "state-cell"],
                    help="Compare one physical measurement after checking all three trials.")
    ap.add_argument("--min-reduction", type=float, default=0.0,
                    help="kill threshold: minimum fractional total-cost reduction")
    args = ap.parse_args()

    base, bp = load_variant(args.run_dir / args.baseline / "results.jsonl")
    cand, cp = load_variant(args.run_dir / args.candidate / "results.jsonl")
    problems = [f"[{args.baseline}] {p}" for p in bp] + [f"[{args.candidate}] {p}" for p in cp]
    expected = {"full-core", "walk", "state-cell"}
    if set(base) != expected or set(cand) != expected:
        problems.append("missing or unexpected successful stimulus")
    report = {"baseline": args.baseline, "candidate": args.candidate, "per_stimulus": {}}
    if problems:
        report.update(verdict="INVALID", problems=problems)
        print(json.dumps(report, indent=2))
        return 2

    regressions = []
    for s in sorted(base):
        delta = cand[s] - base[s]
        report["per_stimulus"][s] = {"baseline": base[s], "candidate": cand[s], "delta": delta}
        if delta > 0 and args.stimulus in (None, s):
            regressions.append(s)
    tb, tc = (base[args.stimulus], cand[args.stimulus]) if args.stimulus else (sum(base.values()), sum(cand.values()))
    report["decision_scope"] = args.stimulus or "aggregate-diagnostic-overlapping-cones"
    reduction = (tb - tc) / tb if tb else 0.0
    report.update(total_baseline=tb, total_candidate=tc, reduction=round(reduction, 6),
                  regressions=regressions)
    if regressions:
        verdict = "LOSS"
    elif tc < tb and reduction >= args.min_reduction:
        verdict = "WIN"
    elif tc < tb:
        verdict = "BELOW_KILL_THRESHOLD"
    else:
        verdict = "TIE"
    report["verdict"] = verdict
    print(json.dumps(report, indent=2))
    return 0 if verdict == "WIN" else 1


if __name__ == "__main__":
    sys.exit(main())
