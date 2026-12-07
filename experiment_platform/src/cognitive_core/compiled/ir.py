"""Known-program binding construction. Never imported by the saved-image runner."""

from ..errors import InvalidPayload
from .schema import field_width


def binding_ir(n=8):
    """Construct a known program, not a primitive that can inspect a relation at runtime."""
    if type(n) is not int or not 1 <= n <= 8:
        raise InvalidPayload("binding capacity must be 1..8")
    fields = [{"name": "operation", "type": "str", "labels": ["add", "remove", "query"]},
              *({"name": k, "type": "int", "labels": list(range(n))} for k in ("source", "target"))]
    x = list(range(4, 4+n))
    y = list(range(5+n, 5+2*n))
    base = field_width(fields)
    r = [[base + i*n + j for j in range(n)] for i in range(n)]
    width = base + n*n
    depths = [0] * width
    stages = []

    def gate(op, *args):
        depth = 1 + max(depths[a] for a in args)
        if depth > len(stages):
            stages.append([])
        index = len(depths)
        stages[depth-1].append((index, op, args))
        depths.append(depth)
        return index

    # Field validity and operation dispatch are gates too; UNKNOWN is not a host-side short circuit.
    accepted = gate("NOT", gate("ANY", 3, x[-1]+1, y[-1]+1))
    query = gate("ALL", accepted, 2)
    state = []
    for i in range(n):
        for j in range(n):
            pair = gate("ALL", x[i], y[j])
            write = gate("ALL", pair, 0)
            keep = gate("NOT", gate("ALL", pair, 1))
            state.append(gate("ANY", write, gate("ALL", r[i][j], keep)))

    # Select a row and a column of R independently, then intersect them by middle entity.
    walks = []
    for m in range(n):
        left = gate("ANY", *(gate("ALL", x[i], r[i][m]) for i in range(n)))
        right = gate("ANY", *(gate("ALL", r[m][j], y[j]) for j in range(n)))
        walks.append(gate("ALL", left, right))
    answer = gate("ALL", query, gate("ANY", *walks))
    order = {k: k for k in range(width)}
    program = []
    for stage in stages:
        program.append([[op, [order[a] for a in args]] for _, op, args in stage])
        for index, _, _ in stage:
            order[index] = len(order)
    return {"schema": "boolean-stream/1", "fields": fields, "state_bits": n*n, "stages": program,
            "next": [order[i] for i in state], "outputs": [order[i] for i in (accepted, query, answer)]}
