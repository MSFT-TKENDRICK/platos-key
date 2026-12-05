"""Independent exhaustive Boolean step checker; no compiler, runner or rewriter imports.

Token-conditioned constant propagation only removes syntactically proven constants.
Each endpoint is checked on the UNION of both dependency supports. Unmentioned
state coordinates are universally quantified, not sampled or assumed zero.
"""

import itertools
import platform
from functools import lru_cache
from pathlib import Path

from . import canonical
from .artifacts import ArtifactRef, CANONICAL_JSON_MEDIA_TYPE
from .errors import GuardViolation

MAX_SUPPORT = 16


def _require(condition, message):
    if not condition:
        raise GuardViolation("complete equivalence: " + message)


def _parse(raw):
    ir = canonical.decode_canonical(raw)
    _require(type(ir) is dict and set(ir) == {"schema", "fields", "state_bits", "stages", "next", "outputs"}
             and ir["schema"] == "boolean-stream/1", "unsupported IR")
    _require(type(ir["state_bits"]) is int and 1 <= ir["state_bits"] <= 256, "state width")
    fields = ir["fields"]
    _require(type(fields) is list and 1 <= len(fields) <= 16, "fields")
    names, sizes = set(), []
    for field in fields:
        _require(type(field) is dict and set(field) == {"name", "type", "labels"}, "field schema")
        _require(type(field["name"]) is str and field["name"] and field["name"] not in names, "field name")
        names.add(field["name"])
        kind = {"str": str, "int": int}.get(field["type"]) if type(field["type"]) is str else None
        labels = field["labels"]
        _require(kind is not None and type(labels) is list and 1 <= len(labels) <= 128
                 and all(type(x) is kind for x in labels) and len(set(labels)) == len(labels), "token labels")
        sizes.append(len(labels) + 1)
    width = sum(sizes) + ir["state_bits"]
    _require(type(ir["stages"]) is list and 1 <= len(ir["stages"]) <= 64, "depth")

    def wires(args, limit):
        return type(args) is list and args and all(type(a) is int and 0 <= a < limit for a in args)

    for stage in ir["stages"]:
        _require(type(stage) is list and stage and width + len(stage) <= 16384, "stage width")
        for gate in stage:
            _require(type(gate) is list and len(gate) == 2 and type(gate[0]) is str
                     and gate[0] in ("ALL", "ANY", "COPY", "NOT"), "unsupported gate")
            op, args = gate
            _require(wires(args, width) and len(args) <= 128
                     and (op not in ("NOT", "COPY") or len(args) == 1), "non-causal/cyclic gate")
        width += len(stage)
    _require(wires(ir["next"], width) and len(ir["next"]) == ir["state_bits"], "state routing")
    _require(wires(ir["outputs"], width) and len(ir["outputs"]) <= 128, "output routing")
    return ir, sizes


def _expression(op, args):
    if op == "COPY":
        return args[0]
    if op == "NOT":
        return 1-args[0] if type(args[0]) is int else ("NOT", args[0])
    absorbing, identity = (0, 1) if op == "ALL" else (1, 0)
    if absorbing in args:
        return absorbing
    rest = tuple(a for a in args if a != identity)
    return identity if not rest else rest[0] if len(rest) == 1 else (op, *rest)


def _condition(ir, sizes, token):
    tape = [int(i == code) for size, code in zip(sizes, token, strict=True) for i in range(size)]
    tape += [("state", i) for i in range(ir["state_bits"])]
    for stage in ir["stages"]:
        values = [_expression(op, [tape[a] for a in args]) for op, args in stage]
        tape.extend(values)
    return [tape[i] for i in [*ir["next"], *ir["outputs"]]]


def _identity():
    return {"revision": "complete-step/1", "python": platform.python_version(),
            "dependencies": {name: canonical.sha256_hex(Path(path).read_bytes())
                             for name, path in (("checker", __file__), ("canonical", canonical.__file__),
                                                ("artifacts", __import__(ArtifactRef.__module__, fromlist=[""]).__file__),
                                                ("errors", __import__(GuardViolation.__module__, fromlist=[""]).__file__))}}


def _ref(raw):
    return ArtifactRef(canonical.sha256_hex(raw), len(raw), CANONICAL_JSON_MEDIA_TYPE, "numeric.coreir/1").to_dict()


def compare(reference: bytes, candidate: bytes, *, max_support=MAX_SUPPORT):
    _require(type(max_support) is int and 0 <= max_support <= MAX_SUPPORT, "unsupported support budget")
    ref, sizes = _parse(reference)
    cand, other_sizes = _parse(candidate)
    _require(ref["fields"] == cand["fields"] and sizes == other_sizes, "different token framing")
    _require(ref["state_bits"] == cand["state_bits"] and len(ref["outputs"]) == len(cand["outputs"]),
             "different state encoding/capacity or outputs")
    _require(__import__("math").prod(sizes) <= 4096, "token space exceeds checker budget")
    count, maximum, assignments = 0, 0, 0
    coverage = []
    failure = None

    @lru_cache(maxsize=65536)
    def support(expr):
        if type(expr) is int:
            return frozenset()
        if expr[0] == "state":
            return frozenset((expr[1],))
        return frozenset().union(*(support(a) for a in expr[1:]))

    @lru_cache(maxsize=256)
    def variable(size, index):
        block = 1 << index
        return (((1 << size) - 1) // ((1 << block) + 1)) << block

    for token in itertools.product(*(range(size) for size in sizes)):
        left, right = _condition(ref, sizes, token), _condition(cand, sizes, token)
        supports = []
        for endpoint, (a, b) in enumerate(zip(left, right, strict=True)):
            union = tuple(sorted(support(a) | support(b)))
            _require(len(union) <= max_support, f"unproved support {len(union)} exceeds {max_support}")
            size = 1 << len(union)
            mask = (1 << size) - 1
            positions = {state: index for index, state in enumerate(union)}

            @lru_cache(maxsize=None)
            def bits(expr):
                if type(expr) is int:
                    return mask if expr else 0
                if expr[0] == "state":
                    return variable(size, positions[expr[1]])
                if expr[0] == "NOT":
                    return mask ^ bits(expr[1])
                result = mask if expr[0] == "ALL" else 0
                for child in expr[1:]:
                    result = result & bits(child) if expr[0] == "ALL" else result | bits(child)
                return result

            av, bv = bits(a), bits(b)
            count += 1
            assignments += size
            maximum = max(maximum, len(union))
            supports.append(list(union))
            if av != bv and failure is None:
                difference = av ^ bv
                index = (difference & -difference).bit_length()-1
                state = [0] * ref["state_bits"]
                for i, coord in enumerate(union):
                    state[coord] = (index >> i) & 1
                failure = {"token_codes": list(token), "state": state,
                           "endpoint": ("next/" + str(endpoint) if endpoint < len(state)
                                        else "output/" + str(endpoint-len(state))),
                           "reference": (av >> index) & 1, "candidate": (bv >> index) & 1}
        coverage.append({"token_codes": list(token), "union_supports": supports})
    return {"schema": "campaign.equivalence/1", "reference": _ref(reference), "candidate": _ref(candidate),
            "checker": _identity(), "equivalent": failure is None, "counterexample": failure,
            "coverage": {"tokens": len(coverage), "obligations": count, "binary_assignments": assignments,
                         "max_support": maximum, "support_limit": max_support,
                         "full_states_per_token": str(2**ref["state_bits"]), "by_token": coverage},
            "state_encoding": "identical ordered binary coordinates; no re-encoding",
            "initial": [0] * ref["state_bits"],
            "claim": "complete step equality implies finite-stream equality by zero-start induction relative to reference; no new task claim"}


def verify_proof(reference, candidate, proof):
    actual = compare(reference, candidate)
    if actual != proof or not actual["equivalent"]:
        raise GuardViolation("proof is not the recomputed complete equivalence result")
    return actual
