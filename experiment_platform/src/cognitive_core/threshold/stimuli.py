"""Cost the physical dependency cone, not logical gadget counts or producer annotations."""

import itertools

import numpy as np

from ..binding import datasets, scoring
from ..binding.oracles import MatrixWalk
from ..compiled.runtime import unpack
from .checker import Decisions, require


def physical(image):
    header, layers, _ = unpack(image)
    start = sum(len(f["labels"])+1 for f in header["fields"]) + header["state_bits"]
    rows = {}
    for layer in layers:
        for lo, hi, bias in zip(layer.starts, [*layer.starts[1:], len(layer.indices)], layer.biases, strict=True):
            rows[start+len(rows)] = (int(bias), tuple(zip(layer.indices[lo:hi].tolist(),
                                                          map(int, layer.weights[lo:hi]), strict=True)))
    return header, rows


def projection(image, stimulus, walk):
    h, rows = physical(image)
    if stimulus == "full-core":
        cone = rows
    elif stimulus in ("state-cell", "walk"):
        root = h["next"][0] if stimulus == "state-cell" else walk
        require(root in rows, "not a physical module")
        cone, stack = set(), [root]
        while stack:
            i = stack.pop()
            if i in rows and i not in cone:
                cone.add(i)
                stack.extend(k for k, _ in rows[i][1])
    else:
        raise ValueError(f"unknown stimulus {stimulus}")
    return {"params": sum(1+len(rows[i][1]) for i in cone), "gates": len(cone)}


def check_walk(image, walk):
    """On every legal query, prove this cone is precisely the m=0 walk."""
    _, rows = physical(image)
    d = Decisions()
    state = [d.node(i, 0, 1) for i in range(64)]
    for x, y in itertools.product(range(8), repeat=2):
        tape = [int(i == t) for t, size in ((2, 4), (x, 9), (y, 9)) for i in range(size)] + state
        for b, edges in rows.values():
            tape.append(d.threshold(b, ((tape[k], w) for k, w in edges)))
        require(tape[walk] == d.threshold(-1, [(state[x*8], 1), (state[y], 1)]), "wrong middle-walk module")


def development(image):
    """Exercise the saved binary32 tape; check all feedback coordinates as well as readouts."""
    h, layers, width = unpack(image)
    base = 22
    def predict(_, events):
        oracle = MatrixWalk(8)
        tape = np.zeros(width, dtype=np.float32)
        outputs = []
        for event in events:
            tape[:base] = 0
            offset = 0
            for value, field in zip(event, h["fields"], strict=True):
                labels = field["labels"]
                tape[offset+(labels.index(value) if value in labels else len(labels))] = 1
                offset += len(labels)+1
            pos = base+64
            for l in layers:
                v = np.add.reduceat(tape[l.indices]*l.weights, l.starts) + l.biases
                tape[pos:pos+len(v)] = np.maximum(0, v)
                pos += len(v)
            outputs.append(tuple(map(int, tape[h["outputs"]])))
            tape[base:base+64] = tape[h["next"]]
            oracle.step(event)
            require(np.array_equal(tape[base:base+64], np.ravel(oracle.matrix)), "numeric feedback mismatch")
        return outputs

    report = scoring.score(datasets.dataset("development")["episodes"], 8, predict)
    require(report["pass"], "frozen development evaluation failed")
    return report["correct"]
