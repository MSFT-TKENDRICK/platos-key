"""Evaluator-challenge fixtures only; even the oracle cheat is not model execution."""

from .datasets import CAPACITY
from .oracles import SetJoin

NAMES = ("oracle-cheat", "ignores-delete", "stale-two-hop", "transposed", "symmetric")


def predictions(name, episode):
    oracle = SetJoin(CAPACITY)
    ever_true = set()
    rows = []
    for op, s, t in episode:
        if name == "ignores-delete" and op == "remove" and s in oracle.domain and t in oracle.domain:
            row = (1, 0, 0)
        elif op == "query" and name == "transposed":
            row = oracle.step((op, t, s))
        else:
            row = oracle.step((op, s, t))
            if name == "symmetric" and op != "query":
                oracle.step((op, t, s))
            if name == "stale-two-hop" and op == "add" and row[0]:
                ever_true.update((a, d) for a, b in oracle.direct for c, d in oracle.direct if b == c)
            if name == "stale-two-hop" and row[:2] == (1, 1):
                row = (1, 1, int((s, t) in ever_true))
        rows.append(row)
    return rows
