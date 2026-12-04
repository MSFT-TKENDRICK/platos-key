"""Recomputable oracle agreement checks. None exercises a candidate or compiler."""

from itertools import product

from .datasets import AUDIT_SEEDS, CAPACITY, contract, sequence
from .oracles import MatrixWalk, SetJoin


def require(condition, where):
    if not condition:
        raise ValueError(f"oracle disagreement at {where}")


def certify():
    goldens = 0
    for g in contract()["golden_scenarios"]:
        a, b = SetJoin(g["capacity"]), MatrixWalk(g["capacity"])
        for item, expected in zip(g["events"], g["expected"], strict=True):
            require(a.step(item) == b.step(item) == tuple(expected) and a.edges() == b.edges(), (g["name"], item))
            goldens += 1
    exhaustive = []
    for n in (1, 2, 3):
        pairs = list(product(range(n), repeat=2))
        valid = invalid = 0
        for mask in range(1 << (n * n)):
            edges = {p for k, p in enumerate(pairs) if mask & (1 << k)}
            for op, s, t in product(("add", "remove", "query", "unknown"), range(-1, n + 1), range(-1, n + 1)):
                a, b = SetJoin(n), MatrixWalk(n)
                a.direct = edges.copy()
                b.matrix = [[(i, j) in edges for j in range(n)] for i in range(n)]
                item = (op, s, t)
                x, y = a.step(item), b.step(item)
                accepted = s in range(n) and t in range(n) and op != "unknown"
                post = edges
                if accepted and op == "add":
                    post = edges | {(s, t)}
                if accepted and op == "remove":
                    post = edges - {(s, t)}
                require(x == y and x[0] == int(accepted) and a.edges() == b.edges() == post, (n, mask, item))
                valid += accepted
                invalid += not accepted
        exhaustive.append({"capacity": n, "states": 1 << (n * n), "valid": valid, "invalid": invalid})
    steps = 2048
    for seed in AUDIT_SEEDS:
        a, b, renamed = SetJoin(CAPACITY), MatrixWalk(CAPACITY), MatrixWalk(CAPACITY)

        def rename(i):
            return (3 * i + seed) % CAPACITY if 0 <= i < CAPACITY else i

        for j, item in enumerate(sequence(seed, steps)):
            op, s, t = item
            require(a.step(item) == b.step(item) == renamed.step((op, rename(s), rename(t))), (seed, j))
            require(a.edges() == b.edges() and {(rename(s), rename(t)) for s, t in a.edges()} == renamed.edges(),
                    (seed, j, "post-state"))
    return {"golden_events": goldens, "exhaustive": exhaustive, "sample": {
        "capacity": CAPACITY, "seeds": list(AUDIT_SEEDS), "steps": steps,
        "original_events": steps * len(AUDIT_SEEDS), "renamed_events": steps * len(AUDIT_SEEDS),
    }}
