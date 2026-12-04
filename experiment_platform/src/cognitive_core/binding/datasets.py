"""Fixed episode schedules. SHA-256 counter draws are portable across Python versions."""

import hashlib
import json
from importlib.resources import files

from .events import Event

CAPACITY = 8
PLAN = {
    "development": {"seeds": [1009, 1013, 1019], "steps": 128, "include_goldens": True},
    "confirmation": {"seeds": [7001, 7013, 7019], "steps": 256, "include_goldens": False},
}
AUDIT_SEEDS = (31, 37, 41, 43)


def contract():
    return json.loads(files(__package__).joinpath("contract-v1.json").read_bytes())


def sequence(seed: int, length: int):
    for i in range(length):
        b = hashlib.sha256(f"binding-v1:{seed}:{i}".encode("ascii")).digest()
        op = ("add", "remove", "query", "query")[b[0] % 4]
        s, t = b[1] % CAPACITY, b[2] % CAPACITY
        if b[3] < 8:
            op = "unknown"
        if b[4] < 8:
            s = -1
        if b[5] < 8:
            t = CAPACITY
        yield op, s, t


def record(item: Event):
    return dict(zip(("operation", "source", "target"), item, strict=True))


def dataset(partition: str):
    plan = PLAN[partition]
    episodes = []
    if plan["include_goldens"]:
        # The 2-entity golden has ID 2 as an invalid boundary; lift it to the deployed upper bound.
        for g in contract()["golden_scenarios"]:
            events = [(op, CAPACITY if s == g["capacity"] else s, CAPACITY if t == g["capacity"] else t)
                      for op, s, t in g["events"]]
            episodes.append([record(e) for e in events])
    episodes.extend([record(e) for e in sequence(seed, plan["steps"])] for seed in plan["seeds"])
    return {"partition": partition, "capacity": CAPACITY, "episodes": episodes}
