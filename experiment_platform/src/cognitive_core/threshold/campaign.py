"""One static greedy pass vs repeated best-improvement joint rewrites on the same grammar."""

import argparse
import itertools
import json
from pathlib import Path

from ..compiled.ir import binding_ir
from .checker import Rejected, certify
from .synthesis import MODES, SEED, build
from .tape import emit


def campaign(n, *, grade=certify, static_only=False):
    root = binding_ir(n)
    log, seen = [], {}

    def evaluate(policy, phase):
        if policy not in seen:
            ir, _ = build(n, policy)
            entry = {"phase": phase, "policy": list(policy)}
            try:
                entry["certificate"] = grade(ir, emit(ir), root=root)
            except Rejected as exc:
                entry["rejected"] = str(exc)
            seen[policy] = len(log)
            log.append(entry)
        return seen[policy]

    def score(i):
        return log[i].get("certificate", {}).get("objective", [float("inf")])

    best = evaluate(SEED, "seed")
    choices = (MODES, MODES, (False, True), (False, True))
    for k, options in enumerate(choices):
        base = tuple(log[best]["policy"])
        best = min([best, *(evaluate(base[:k]+(v,)+base[k+1:], "greedy") for v in options)], key=score)
    static = best
    if static_only:
        return log, static, static
    while True:
        base = tuple(log[best]["policy"])
        pool = [best]
        # Coordinate and joint updates unlock selector polarity choices whose
        # intermediate (unshared) circuit costs more than their combination.
        for k, j in ((0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)):
            for a, b in itertools.product(choices[k], choices[j]):
                p = list(base)
                p[k], p[j] = a, b
                pool.append(evaluate(tuple(p), "joint"))
        winner = min(pool, key=score)
        if score(winner) >= score(best):
            if "certificate" not in log[best]:
                raise Rejected("no valid candidate")
            return log, static, best
        best = winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    log, static, best = campaign(8)
    result = {"schema": "threshold.campaign/1", "static": static, "best": best, "candidates": log}
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for i in (static, best):
        print(i, log[i]["policy"], log[i]["certificate"]["objective"])


if __name__ == "__main__":
    main()
