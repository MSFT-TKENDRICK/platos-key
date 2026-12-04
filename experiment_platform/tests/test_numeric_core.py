import copy

import pytest

from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.runtime import Episode
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import InvalidPayload


@pytest.mark.parametrize("engine", ["scalar", "vector"])
def test_streamed_witnesses_invalidity_delete_and_reset(engine):
    ir = binding_ir(4)
    weights = compile_ir(ir, CONFIG)
    machine = Episode(ir, weights, engine)
    events = [
        ("add", 0, 1), ("add", 1, 3), ("add", 0, 2), ("add", 2, 3),
        ("query", 0, 3), ("query", 3, 0), ("remove", 1, 3), ("query", 0, 3),
        ("remove", 1, 3), ("other", 2, 3), ("remove", 2, -1), ("query", 8, 3),
        ("query", 0, 3), ("remove", 2, 3), ("query", 0, 3),
    ]
    update, yes, no, invalid = (1, 0, 0), (1, 1, 1), (1, 1, 0), (0, 0, 0)
    assert [machine.step(e) for e in events] == [
        update, update, update, update, yes, no, update, yes, update, invalid,
        invalid, invalid, yes, update, no,
    ]
    assert Episode(ir, weights, engine).step(("query", 0, 3)) == no
    with pytest.raises(InvalidPayload):
        machine.step(("add", True, 1))


def test_same_engines_execute_an_unrelated_typed_latch():
    ir = {"schema": "boolean-stream/1", "fields": [{"name": "button", "type": "str", "labels": ["on", "off"]}],
          "state_bits": 1, "stages": [[["NOT", [1]]], [["ALL", [3, 4]]], [["ANY", [0, 5]]]],
          "next": [6], "outputs": [3, 6]}
    weights = compile_ir(ir, CONFIG)
    assert certify(ir, weights)["state_bits"] == 1
    for engine in ("scalar", "vector"):
        e = Episode(ir, weights, engine)
        assert [e.step([x]) for x in ("on", "unknown", "off")] == [(0, 1), (1, 1), (1, 0)]


def test_refuse_unsupported_lowering_or_forward_edge():
    ir = binding_ir(2)
    for key in CONFIG:
        with pytest.raises(InvalidPayload):
            compile_ir(ir, {**CONFIG, key: "unsupported"})
    for op, inputs in (("PYTHON", [0]), ("ALL", [99999]), ("NOT", [True]), ("ANY", [])):
        bad = copy.deepcopy(ir)
        bad["stages"][0][0] = [op, inputs]
        with pytest.raises(InvalidPayload):
            compile_ir(bad, CONFIG)
    with pytest.raises(InvalidPayload):
        binding_ir(9)


def test_no_uncertified_execution_even_when_tensor_shape_is_unchanged():
    ir = binding_ir(2)
    weights = bytearray(compile_ir(ir, CONFIG))
    weights[-1] ^= 1
    with pytest.raises(InvalidPayload, match="coefficients"):
        Episode(ir, bytes(weights))
