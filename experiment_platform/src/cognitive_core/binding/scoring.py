"""Frozen exact-match decision; input providers return predictions, never scores."""

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from .events import Event, event
from .oracles import MatrixWalk, SetJoin

RULE = {
    "unit": "one event in its ordered episode, including semantically invalid events",
    "pass": "all planned events have exactly the expected integer triple; no extra predictions",
    "headline": "correct / planned, never correct / available",
    "missing_score": ["missing", "infrastructure_error", "censored"],
    "claim": "fixed sampled traces, not a proof of candidate transition equivalence",
}


@dataclass(frozen=True)
class Unavailable:
    status: str
    detail: str


def score(episodes: list, capacity: int, predict: Callable[[int, tuple[Event, ...]], object]) -> dict:
    cases = []
    counts: Counter[str] = Counter()
    diagnostics = []
    for i, episode in enumerate(episodes):
        events = tuple(map(event, episode))
        a, b = SetJoin(capacity), MatrixWalk(capacity)
        expected = [list(a.step(e)) for e in events]
        if expected != [list(b.step(e)) for e in events]:
            raise RuntimeError(f"frozen oracles disagree in episode {i}")
        values = predict(i, events)
        if not isinstance(values, Unavailable):
            if type(values) not in (list, tuple):
                values = Unavailable("malformed", "expected an array of event predictions")
            elif len(values) > len(expected):
                values = Unavailable("surplus", "more predictions than planned events")
        if isinstance(values, Unavailable):
            diagnostics.append({"episode": i, "status": values.status, "message": values.detail})
        for j, target in enumerate(expected):
            actual = None
            if isinstance(values, Unavailable):
                status = values.status
            elif j >= len(values):
                status = "missing"
            else:
                v = values[j]
                if type(v) not in (tuple, list) or len(v) != 3 or not all(type(x) is int and x in (0, 1) for x in v):
                    status = "malformed"
                else:
                    actual = list(v)
                    status = "correct" if actual == target else "incorrect"
            value = None if status in RULE["missing_score"] else int(status == "correct")
            cases.append({"episode": i, "event": j, "expected": target, "prediction": actual, "score": value, "status": status})
            counts[status] += 1
    return {"cases": cases, "counts": dict(counts), "diagnostics": diagnostics, "total": len(cases),
            "correct": counts["correct"], "scored": sum(c["score"] is not None for c in cases),
            "pass": bool(cases) and counts["correct"] == len(cases)}
