"""Restricted relation grammar. All sharing is ordinary wire fan-out, not tied weights."""

from ..compiled.ir import binding_ir


MODES = ("direct", "op-x", "op-y", "select-x", "select-y")
SEED = ("direct", "direct", False, False)


def build(n, policy=SEED):
    add_mode, remove_mode, missing_left, missing_right = policy
    fields = binding_ir(n)["fields"]
    base = 6+2*n
    start = base+n*n
    nodes, shared = [], {}

    def row(b, *terms):
        key = b, tuple(sorted(terms))
        if key not in shared:
            shared[key] = start + len(nodes)
            nodes.append(key)
        return shared[key]

    def both(a, b):
        return row(-1, (a, 1), (b, 1))

    def select(pos, r, missing):
        return row(0, (pos, 1), (r, -1)) if missing else both(pos, r)

    def delta(op, mode, x, y, r):
        sign = -1 if op == 0 else 1
        if mode == "direct":
            return row(-2-op, (op, 1), (x, 1), (y, 1), (r, sign))
        if mode in ("op-y", "select-y"):
            x, y = y, x
        if mode.startswith("op-"):
            return row(-1-op, (both(op, x), 1), (y, 1), (r, sign))
        if mode.startswith("select-"):
            return both(select(x, r, op == 0), both(op, y))
        raise ValueError(f"unknown update mode {mode}")

    x = list(range(4, 4+n))
    y = list(range(5+n, 5+2*n))
    r = [[base+i*n+j for j in range(n)] for i in range(n)]
    state = []
    for i in range(n):
        for j in range(n):
            old = r[i][j]
            add = delta(0, add_mode, x[i], y[j], old)
            remove = delta(1, remove_mode, x[i], y[j], old)
            state.append(row(0, (old, 1), (add, 1), (remove, -1)))
    walks = []
    for m in range(n):
        left = [select(x[i], r[i][m], missing_left) for i in range(n)]
        right = [select(y[j], r[m][j], missing_right) for j in range(n)]
        # A known endpoint selects exactly one bit. Unknown endpoints can
        # change this internal predicate but can never enable a query readout.
        walks.append(row(-1+int(missing_left)+int(missing_right),
                         *((v, -1 if missing_left else 1) for v in left),
                         *((v, -1 if missing_right else 1) for v in right)))
    no_walk = row(1, *((w, -1) for w in walks))
    accepted = row(1, (3, -1), (4+n, -1), (5+2*n, -1))
    query = row(0, (2, 1), (4+n, -1), (5+2*n, -1))
    answer = row(0, (query, 1), (no_walk, -1))
    depths, stages = [0]*start, []
    for slot, (_, terms) in enumerate(nodes, start):
        depth = 1+max(depths[i] for i, _ in terms)
        if depth > len(stages):
            stages.append([])
        stages[depth-1].append(slot)
        depths.append(depth)
    order = [slot for stage in stages for slot in stage]
    index = dict(zip(order, range(start, start+len(order))))
    ir = {"schema": "signed-relu/1", "domain": "binary-state/framed-one-hot/1", "fields": fields,
          "state_bits": n*n, "stages": [
              [[nodes[k-start][0], [[index.get(i, i), w] for i, w in nodes[k-start][1]]] for k in stage]
              for stage in stages],
          "next": [index[k] for k in state], "outputs": [index[k] for k in (accepted, query, answer)]}
    return ir, index[walks[0]]
