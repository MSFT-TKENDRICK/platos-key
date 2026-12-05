"""Generic DAG rewrites and bounded known-program small-cell CEGIS.

Cost is the fixed compiler's stored affine rows plus edges, not unique constants.
All generated compositions still require independent complete proof and compilation.
"""

import copy
import itertools
from collections import Counter

from . import canonical
from .compiled.schema import field_width, validate
from .errors import GuardViolation

GRAMMAR = {"revision": "boolean-search/1", "gates": ["ALL", "ANY", "NOT", "COPY"],
           "cell_leaves": 3, "cell_internal_depth": 2, "cell_hypotheses": 128,
           "cells_per_proposal": 12, "sharing_steps": 64, "fanin": 128,
           "cost": "stored-affine-rows-plus-edges", "precision": "unchanged binary32",
           "objective": "min stored parameters, then affine rows, then edges; no deeper IR or numeric image"}


class Graph:
    def __init__(self, ir):
        validate(ir)
        self.ir = copy.deepcopy(ir)
        self.base = field_width(ir["fields"]) + ir["state_bits"]
        self.nodes = {}
        for stage in ir["stages"]:
            for op, args in stage:
                self.nodes[self.base + len(self.nodes)] = (op, tuple(args))
        self.next, self.outputs = list(ir["next"]), list(ir["outputs"])

    def add(self, op, args):
        key = (op, tuple(sorted(set(args))) if op in ("ALL", "ANY") else tuple(args))
        for node, value in self.nodes.items():
            if value == key:
                return node
        node = max(self.nodes, default=self.base-1)+1
        self.nodes[node] = key
        return node

    def replace(self, old, new):
        for node, (op, args) in list(self.nodes.items()):
            if node != new:
                self.nodes[node] = (op, tuple(new if a == old else a for a in args))
        self.next = [new if x == old else x for x in self.next]
        self.outputs = [new if x == old else x for x in self.outputs]

    def serialize(self):
        depths = {i: 0 for i in range(self.base)}
        visiting = set()

        def depth(node):
            if node not in depths:
                if node in visiting:
                    raise GuardViolation("rewrite produced a cycle")
                visiting.add(node)
                depths[node] = 1 + max(depth(a) for a in self.nodes[node][1])
                visiting.remove(node)
            return depths[node]

        for node in [*self.next, *self.outputs]:
            depth(node)
        stages, mapped = [], {i: i for i in range(self.base)}
        for d in range(1, max(depths.values())+1):
            nodes = sorted(n for n, dep in depths.items() if dep == d)
            stages.append([[self.nodes[n][0], [mapped[a] for a in self.nodes[n][1]]] for n in nodes])
            for n in nodes:
                mapped[n] = len(mapped)
        # The IR contract requires at least one stage, even for a pure wire projection.
        if not stages:
            stages = [[["COPY", [self.outputs[0]]]]]
        result = {**self.ir, "stages": stages, "next": [mapped[n] for n in self.next],
                  "outputs": [mapped[n] for n in self.outputs]}
        validate(result)
        return result


def estimate(ir):
    rows = edges = 0
    for stage in ir["stages"]:
        for op, args in stage:
            rows += 1 + int(op == "ANY")
            edges += len(args) + int(op == "ANY")
    layers = len(ir["stages"]) + sum(any(op == "ANY" for op, _ in s) for s in ir["stages"])
    return [rows+edges, rows, edges, layers]


def _fusion(g):
    changes = 0
    for node, (op, args) in list(g.nodes.items()):
        if op not in ("ALL", "ANY"):
            continue
        merged = []

        def flatten(a):
            if a in g.nodes and g.nodes[a][0] == op:
                for child in g.nodes[a][1]:
                    flatten(child)
            else:
                merged.append(a)
        for arg in args:
            flatten(arg)
        new = tuple(sorted(set(merged)))
        if len(new) <= GRAMMAR["fanin"] and new != args:
            g.nodes[node] = (op, new)
            changes += 1
    return changes


def _sharing(g):
    changes = 0
    for _ in range(GRAMMAR["sharing_steps"]):
        counts = Counter()
        for op, args in g.nodes.values():
            if op in ("ALL", "ANY") and len(args) >= 3:
                counts.update((op, pair) for pair in itertools.combinations(sorted(set(args)), 2))
        options = []
        for (op, pair), uses in counts.items():
            gain = uses - (3 if op == "ALL" else 5)
            if gain > 0:
                options.append((gain, op, pair))
        if not options:
            break
        _, op, pair = max(options)
        parents = [n for n, (kind, args) in g.nodes.items()
                   if kind == op and len(args) >= 3 and set(pair) <= set(args)]
        node = g.add(op, pair)
        for parent in parents:
            args = g.nodes[parent][1]
            g.nodes[parent] = (op, tuple(a for a in args if a not in pair) + (node,))
        changes += len(parents)
    return changes


def _cells(g):
    queries = hypotheses = changes = tested = 0
    # A cut's leaves are arbitrary binary wires, not binding entities or dataset labels.
    for root in sorted(g.nodes, reverse=True):
        if tested >= GRAMMAR["cells_per_proposal"]:
            break
        internal, leaves = set(), set()

        def cut(node, remaining):
            if remaining and node in g.nodes:
                internal.add(node)
                for a in g.nodes[node][1]:
                    cut(a, remaining-1)
            else:
                leaves.add(node)
        cut(root, GRAMMAR["cell_internal_depth"])
        if not 1 <= len(leaves) <= GRAMMAR["cell_leaves"] or len(internal) < 2:
            continue
        tested += 1
        ordered = sorted(leaves)

        def reference(row):
            values = dict(zip(ordered, row, strict=True))

            def run(n):
                if n in values:
                    return values[n]
                op, args = g.nodes[n]
                vals = [run(a) for a in args]
                return int(all(vals)) if op == "ALL" else int(any(vals)) if op == "ANY" else (
                    1-vals[0] if op == "NOT" else vals[0])
            return run(root)

        grammar = [("COPY", (x,)) for x in ordered] + [("NOT", (x,)) for x in ordered]
        grammar += [(op, args) for op in ("ALL", "ANY") for size in range(2, len(ordered)+1)
                    for args in itertools.combinations(ordered, size)]
        examples = {}
        for op, args in grammar[:GRAMMAR["cell_hypotheses"]]:
            hypotheses += 1

            def trial(row):
                vals = dict(zip(ordered, row, strict=True))
                inputs = [vals[a] for a in args]
                return int(all(inputs)) if op == "ALL" else int(any(inputs)) if op == "ANY" else (
                    1-inputs[0] if op == "NOT" else inputs[0])

            if any(trial(row) != expected for row, expected in examples.items()):
                continue
            mismatch = False
            for row in itertools.product((0, 1), repeat=len(ordered)):
                if row not in examples:
                    examples[row] = reference(row)
                    queries += 1
                if trial(row) != examples[row]:
                    mismatch = True
                    break
            if not mismatch:
                new = args[0] if op == "COPY" else g.add(op, args)
                if new != root:
                    g.replace(root, new)
                    changes += 1
                break
    return {"changes": changes, "reference_queries": queries, "hypotheses": hypotheses, "cells": tested}


def transform(ir, rule):
    graph = Graph(ir)
    if rule == "cells":
        report = _cells(graph)
    elif rule in ("fusion", "sharing"):
        report = {"changes": (_fusion if rule == "fusion" else _sharing)(graph),
                  "reference_queries": 0, "hypotheses": 0}
    else:
        raise GuardViolation("unavailable generation rule: " + rule)
    candidate = graph.serialize()
    return candidate, {**report, "rule": rule, "input_sha256": canonical.digest(ir),
                       "output_sha256": canonical.digest(candidate), "estimated_cost": estimate(candidate)}


def proposals(ir, factors):
    choices = []
    current = ir
    composition = []
    for rule in ("fusion", "sharing", "cells"):
        if factors.read(rule):
            candidate, origin = transform(ir, rule)
            choices.append({"ir": candidate, "origin": [origin]})
            current, origin = transform(current, rule)
            composition.append(origin)
    if len(composition) > 1:
        choices.append({"ir": current, "origin": composition})
    if not choices:
        choices.append({"ir": copy.deepcopy(ir), "origin": [{"rule": "identity-off", "reference_queries": 0}]})
    return choices


def greedy_baseline(ir):
    """Credible static fixed-point baseline, with no factor allocation or outcome cherry-picking."""
    history = []
    for _ in range(8):
        old = estimate(ir)
        proposed = ir
        for rule in ("fusion", "sharing"):
            proposed, origin = transform(proposed, rule)
            history.append(origin)
        if estimate(proposed)[:3] >= old[:3] or estimate(proposed)[3] > old[3]:
            break
        ir = proposed
    return ir, history
