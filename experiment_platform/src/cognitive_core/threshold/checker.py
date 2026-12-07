"""Full-domain translation validator. No producer, compiler or search imports."""

import itertools
from functools import lru_cache
from math import isqrt
from pathlib import Path

from .. import canonical
from ..binding import oracles
from ..compiled import runtime
from ..errors import InvalidPayload


class Rejected(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Rejected(message)


class Decisions:
    """Canonical reduced, ordered binary decision diagrams (terminals 0,1).

    Compare signed sums by Shannon expansion; prune only by sound integer
    bounds. Shared state symbols remain the same variable everywhere.
    """

    def __init__(self):
        self.nodes = [(256, 0, 0), (256, 1, 1)]
        self.unique = {}
        self.ge = lru_cache(maxsize=131072)(self._ge)

    def node(self, var, low, high):
        if low == high:
            return low
        key = var, low, high
        if key not in self.unique:
            require(len(self.nodes) < 1_000_000, "unproved: decision budget")
            self.unique[key] = len(self.nodes)
            self.nodes.append(key)
        return self.unique[key]

    def threshold(self, bias, terms):
        weights = {}
        for wire, weight in terms:
            if wire == 1:
                bias += weight
            elif wire:
                weights[wire] = weights.get(wire, 0) + weight
        return self.ge(bias, tuple(sorted((i, w) for i, w in weights.items() if w)))

    def _ge(self, bias, terms):
        # Predicate: bias + dot(weights,bits) >= 1.
        if bias + sum(min(w, 0) for _, w in terms) >= 1:
            return 1
        if bias + sum(max(w, 0) for _, w in terms) < 1:
            return 0
        var = min(self.nodes[i][0] for i, _ in terms)
        return self.node(var, *(self.threshold(bias, (
            (self.nodes[i][branch] if self.nodes[i][0] == var else i, w) for i, w in terms
        )) for branch in (1, 2)))


def _image(ir, image, n):
    fields = [{"name": "operation", "type": "str", "labels": ["add", "remove", "query"]},
              *({"name": k, "type": "int", "labels": list(range(n))} for k in ("source", "target"))]
    require(set(ir) == {"schema", "domain", "fields", "state_bits", "stages", "next", "outputs"}
            and ir["schema"] == "signed-relu/1" and ir["domain"] == "binary-state/framed-one-hot/1",
            "schema or domain")
    require(canonical.encode(ir["fields"]) == canonical.encode(fields), "different framing/domain")
    try:
        header, layers, _ = runtime.unpack(image)
    except InvalidPayload as exc:
        raise Rejected("invalid image: " + str(exc)) from exc
    for k in ("fields", "state_bits", "next", "outputs"):
        require(canonical.encode(header[k]) == canonical.encode(ir[k]), "image interface " + k)
    require(len(ir["outputs"]) == 3 and type(ir["stages"]) is list
            and 1 <= len(ir["stages"]) == len(layers) <= 5, "shape or envelope")
    rows = wires = 0
    for stage, layer in zip(ir["stages"], layers, strict=True):
        require(type(stage) is list and len(stage) == len(layer.biases), "image row count")
        for row, start, end, bias in zip(stage, layer.starts, [*layer.starts[1:], len(layer.indices)],
                                         layer.biases, strict=True):
            require(type(row) is list and len(row) == 2, "row syntax")
            b, edges = row
            require(type(b) is int and b == float(bias) and type(edges) is list
                    and len(edges) == end-start, "image bias/fan-in")
            for term, i, w in zip(edges, layer.indices[start:end], layer.weights[start:end], strict=True):
                require(type(term) is list and len(term) == 2 and all(type(v) is int for v in term)
                        and term[0] == int(i) and term[1] == float(w), "image terms")
            require(abs(b) + sum(abs(w) for _, w in edges) <= 2**24, "binary32 partial sum bound")
            rows += 1
            wires += len(edges)
    return [rows+wires, rows, wires, len(layers)]


@lru_cache(maxsize=8)
def _check_l2(n):
    """Explore every branch actually read by the frozen MatrixWalk.step.

    For a query trace, all completions of unread bits share that trace. The
    monotone join's extrema set every unread bit to zero / one respectively.
    Query matrices are immutable, so an attempted state write cannot pass.
    """
    class Split(Exception):
        pass

    values = [-1] * (n*n)

    class Bit:
        def __init__(self, i):
            self.i = i

        def __bool__(self):
            v = values[self.i]
            if v < 0:
                raise Split(self.i)
            return bool(v)

    symbols = [[Bit(i*n+j) for j in range(n)] for i in range(n)]
    frozen = tuple(tuple(row) for row in symbols)
    oracle = oracles.MatrixWalk(n)
    leaves = 0
    for op, x, y in itertools.product(("add", "remove", "query", "?"), range(n+1), range(n+1)):
        valid = op != "?" and x < n and y < n
        event = op, x, y
        if valid and op == "query":
            oracle.matrix = frozen
            pairs = [(x*n+k, k*n+y) for k in range(n)]

            def explore():
                nonlocal leaves
                try:
                    result = oracle.step(event)
                except Split as exc:
                    bit, = exc.args
                else:
                    lower = any(values[a] == values[b] == 1 for a, b in pairs)
                    upper = any(values[a] != 0 and values[b] != 0 for a, b in pairs)
                    require(oracle.matrix is frozen and lower == upper and result == (1, 1, int(lower)),
                            "L2 query differs from relation spec")
                    leaves += 1
                    return
                for values[bit] in (0, 1):
                    explore()
                values[bit] = -1

            explore()
        else:
            oracle.matrix = [row.copy() for row in symbols]
            require(oracle.step(event) == (int(valid), 0, 0), "L2 dispatch differs from spec")
            for i, j in itertools.product(range(n), repeat=2):
                expected = (op == "add") if valid and (x, y) == (i, j) else symbols[i][j]
                require(oracle.matrix[i][j] is expected, "L2 write differs from spec")
            leaves += 1
    return leaves


def _boolean_endpoints(ir, inputs, d):
    tape = inputs.copy()
    for stage in ir["stages"]:
        rows = []
        for op, args in stage:
            bias, weight = {"ALL": (1-len(args), 1), "ANY": (0, 1), "COPY": (0, 1), "NOT": (1, -1)}[op]
            rows.append(d.threshold(bias, ((tape[a], weight) for a in args)))
        tape.extend(rows)
    return [tape[i] for i in ir["next"] + ir["outputs"]]


def certify(ir, image, *, root, reported=None):
    n = isqrt(ir["state_bits"])
    require(type(ir["state_bits"]) is int and 1 <= n <= 8 and n*n == ir["state_bits"], "state domain")
    objective = _image(ir, image, n)
    require(reported is None or type(reported) is int and reported == objective[0], "misreported parameter count")
    require(root["fields"] == ir["fields"] and root["state_bits"] == n*n, "root framing")
    root_id = canonical.digest(root)
    if n == 8:
        require(root_id == "56cc8eecbd1e44212fdb0697d7db44fb28c7b80fee52c2d762e5edff3897d26f",
                "wrong original root")
    d = Decisions()
    state = [d.node(i, 0, 1) for i in range(n*n)]
    events = 0
    for op, x, y in itertools.product(range(4), range(n+1), range(n+1)):
        token = op, x, y
        inputs = [int(i == t) for t, size in zip(token, (4, n+1, n+1)) for i in range(size)] + state
        tape = inputs.copy()
        for stage in ir["stages"]:
            for b, edges in stage:
                terms = [(tape[i], w) for i, w in edges]
                require(d.threshold(b-1, terms) == 0, f"nonbinary row {len(tape)} at {token}")
                tape.append(d.threshold(b, terms))
        valid = int(op < 3 and x < n and y < n)
        query = int(bool(valid and op == 2))
        next_bits = state.copy()
        if valid and op < 2:
            next_bits[x*n+y] = int(op == 0)
        answer = 0
        if query:
            answer = d.threshold(0, ((d.threshold(-1, [(state[x*n+k], 1), (state[k*n+y], 1)]), 1)
                                     for k in range(n)))
        expected = next_bits + [valid, query, answer]
        require([tape[i] for i in ir["next"] + ir["outputs"]] == expected, f"equivalence at {token}")
        require(_boolean_endpoints(root, inputs, d) == expected, f"root equivalence at {token}")
        events += 1
    return {"schema": "threshold.check/1", "ir": canonical.digest(ir), "image": canonical.sha256_hex(image),
            "root_ir": root_id, "checker": canonical.sha256_hex(Path(__file__).read_bytes()),
            "l2": canonical.sha256_hex(Path(oracles.__file__).read_bytes()),
            "decoder": canonical.sha256_hex(Path(runtime.__file__).read_bytes()),
            "objective": objective, "equivalent": True, "binary": True,
            "coverage": {"event_classes": events, "states_per_event": str(2**(n*n)),
                         "row_obligations": events*objective[1], "endpoint_obligations": events*(n*n+3),
                         "l2_trace_leaves": _check_l2(n)}}
