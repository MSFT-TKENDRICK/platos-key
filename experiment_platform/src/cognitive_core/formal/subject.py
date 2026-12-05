"""The actual 1682-parameter L5/L6 subject, not a regenerated demonstration core."""

import hashlib
from dataclasses import dataclass
from importlib.resources import files

from .. import canonical
from ..compiled.certificate import certify
from ..compiled.schema import validate
from ..errors import InvalidPayload


class FormalFailure(ValueError):
    """No formal claim may be issued for this failed check."""


PINS = {
    "subject.ir": "dd08589294ca95af3002c661d4be53da553a324df2b74ab727b28ec3615b7b1f",
    "subject.bin": "e73c67ed24ca8bc86fd4c4ed5ec23308d1bdef60584fbca0eda5cd7cad1e14c7",
    "subject.certificate": "c1560f11dcf8f201becea9fd994d6af3c5284bcf229eadd9737e7ee0cf2f2521",
    "subject.package": "6913a8368147ef0f2a4417b105dbe0b7a965d6299443b42859cdb6c280fb12cb",
}


@dataclass(frozen=True)
class Subject:
    ir: dict
    weights: bytes
    report: dict


def load_subject(*, ir=None, weights=None):
    blobs = {name: files(__package__).joinpath(name).read_bytes() for name in PINS}
    if any(hashlib.sha256(data).hexdigest() != PINS[name] for name, data in blobs.items()):
        raise FormalFailure("subject artifact digest mismatch")
    ir = canonical.decode(blobs["subject.ir"]) if ir is None else ir
    weights = blobs["subject.bin"] if weights is None else weights
    if (canonical.digest(ir) != PINS["subject.ir"]
            or hashlib.sha256(weights).hexdigest() != PINS["subject.bin"]):
        raise FormalFailure("subject binding mismatch")
    try:
        report = certify(ir, weights)
    except InvalidPayload as exc:
        raise FormalFailure(f"subject certification failed: {exc}") from exc
    package = canonical.decode(blobs["subject.package"])
    for key, name in (("ir", "subject.ir"), ("weights", "subject.bin"), ("certificate", "subject.certificate")):
        if package[key]["digest"] != PINS[name]:
            raise FormalFailure("subject package mismatch")
    if report != canonical.decode(blobs["subject.certificate"]):
        raise FormalFailure("subject certificate mismatch")
    return Subject(ir, weights, report)


def emit_core(ir):
    """Transparent Boolean IR transcription; Verus compares it to independent relation equations."""
    validate(ir)
    expected_fields = [
        {"name": "operation", "type": "str", "labels": ["add", "remove", "query"]},
        *({"name": key, "type": "int", "labels": list(range(8))} for key in ("source", "target")),
    ]
    if ir["fields"] != expected_fields or ir["state_bits"] != 64 or len(ir["outputs"]) != 3:
        raise FormalFailure("formal subject supports exactly the n=8 framed interface")
    wires = ["op == 0", "op == 1", "op == 2", "op == 3"]
    wires += [f"x == {i}" for i in range(9)] + [f"y == {i}" for i in range(9)]
    wires += [f"s[{i}]" for i in range(64)]
    lines = ["use vstd::prelude::*;", "verus! {",
             "pub open spec fn core(s: Seq<bool>, op: int, x: int, y: int) -> (Seq<bool>, Seq<bool>) {"]
    lines += [f"    let w{i} = {value};" for i, value in enumerate(wires)]
    count = len(wires)
    for stage in ir["stages"]:
        for op, args in stage:
            operands = [f"w{i}" for i in args]
            expression = {"ALL": " && ".join(operands), "ANY": " || ".join(operands),
                          "NOT": f"!{operands[0]}", "COPY": operands[0]}[op]
            lines.append(f"    let w{count} = {expression};")
            count += 1
    next_state = ", ".join(f"w{i}" for i in ir["next"])
    outputs = ", ".join(f"w{i}" for i in ir["outputs"])
    lines += [f"    (seq![{next_state}], seq![{outputs}])", "}"]
    # Independent specification: update one selected edge, or leave it alone.
    state = ", ".join(
        f"if x == {i} && y == {j} && op == 0 {{ true }} else "
        f"if x == {i} && y == {j} && op == 1 {{ false }} else {{ s[{8*i+j}] }}"
        for i in range(8) for j in range(8))
    def disjunction(terms):
        if len(terms) == 1:
            return terms[0]
        middle = len(terms) // 2
        return f"({disjunction(terms[:middle])} || {disjunction(terms[middle:])})"

    paths = disjunction([
        f"(x == {i} && y == {j} && s[{8*i+m}] && s[{8*m+j}])"
        for i in range(8) for j in range(8) for m in range(8)])
    lines += [
        "pub open spec fn reference(s: Seq<bool>, op: int, x: int, y: int) -> (Seq<bool>, Seq<bool>) {",
        "    let accepted = op < 3 && x < 8 && y < 8;",
        f"    (seq![{state}], seq![accepted, accepted && op == 2, accepted && op == 2 && ({paths})])",
        "}",
        "pub proof fn step_contract(s: Seq<bool>, op: int, x: int, y: int)",
        "    requires s.len() == 64, 0 <= op <= 3, 0 <= x <= 8, 0 <= y <= 8,",
        "    ensures core(s, op, x, y) == reference(s, op, x, y), core(s, op, x, y).0.len() == 64,",
        "{",
        "    assert(core(s, op, x, y).0 =~= reference(s, op, x, y).0);",
        "    assert(core(s, op, x, y).1 =~= reference(s, op, x, y).1);",
        "}",
        "pub open spec fn valid(es: Seq<(int, int, int)>) -> bool {",
        "    forall|i: int| 0 <= i < es.len() ==> 0 <= (#[trigger] es[i]).0 <= 3 && 0 <= es[i].1 <= 8 && 0 <= es[i].2 <= 8",
        "}",
        "pub open spec fn run(s: Seq<bool>, es: Seq<(int, int, int)>, implementation: bool) -> (Seq<bool>, Seq<Seq<bool>>)",
        "    decreases es.len(),",
        "{",
        "    if es.len() == 0 { (s, seq![]) } else {",
        "        let e = es[0];",
        "        let step = if implementation { core(s, e.0, e.1, e.2) } else { reference(s, e.0, e.1, e.2) };",
        "        let tail = run(step.0, es.drop_first(), implementation);",
        "        (tail.0, seq![step.1] + tail.1)",
        "    }",
        "}",
        "pub proof fn stream_composition(s: Seq<bool>, es: Seq<(int, int, int)>)",
        "    requires s.len() == 64, valid(es),",
        "    ensures run(s, es, true) == run(s, es, false),",
        "    decreases es.len(),",
        "{",
        "    if es.len() > 0 {",
        "        let e = es[0];",
        "        step_contract(s, e.0, e.1, e.2);",
        "        assert(valid(es.drop_first()));",
        "        stream_composition(core(s, e.0, e.1, e.2).0, es.drop_first());",
        "    }",
        "}",
        "}", "fn main() {}", "",
    ]
    return "\n".join(lines)
