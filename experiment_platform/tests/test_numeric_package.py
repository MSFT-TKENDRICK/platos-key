import pytest

from cognitive_core import canonical
from cognitive_core.artifacts import ArtifactRef
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.adapter import predict
from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.package import EPOCH_DIGEST, binding_size_gate, build, measure, open_core
from cognitive_core.compiled.schema import CONFIG, field_width
from cognitive_core.errors import GuardViolation, InvalidPayload
from cognitive_core.store import ExperimentStore


def test_real_compile_and_evaluate_share_one_package_after_restart(tmp_path):
    root = tmp_path / "store"
    with ExperimentStore.init(root) as s:
        pkg = build(s, binding_ir(), CONFIG, key="nominee")
        assert pkg == build(s, binding_ir(), CONFIG, key="nominee")
        doc = s.artifacts.read_json(pkg)
        assert doc["epoch_sha256"] == EPOCH_DIGEST
        assert open_core(s, pkg).step(("add", 1, 1)) == (1, 0, 0)
    with ExperimentStore.open(root) as s:
        assert open_core(s, pkg).step(("query", 1, 1)) == (1, 1, 0)
        receipt = measure(s, pkg, partition="development", key="eval")
        r = s.artifacts.read_json(receipt)
        assert r["mode"] == "trusted-runner" and r["counts"] == {"correct": 416}
        assert r["bindings"]["package"] == pkg.to_dict() and r["bindings"]["epoch"]["digest"] == EPOCH_DIGEST
        identity = "binding/Package/" + canonical.digest(pkg.to_dict())
        compile_rel, = s.graph.find_relations("Derive", {"child": identity})
        assert compile_rel["attributes"]["operation"] == "Compile"
        rel, = s.graph.find_relations("Evaluate", {"package": identity})
        assert sorted(i["role"] for i in rel["incidences"]) == sorted([
            "attempt", "package", "evaluator", "evaluator_epoch", "dataset", "lever_snapshot", "environment", "output",
        ])
        assert measure(s, pkg, partition="development", key="eval") == receipt


def test_forged_refs_or_summary_cannot_authorize_execution(tmp_path):
    with ExperimentStore.init(tmp_path / "store") as s:
        pkg = build(s, binding_ir(), CONFIG, key="build")
        doc = s.artifacts.read_json(pkg)
        ref = ArtifactRef.from_dict(doc["weights"])
        data = bytearray(s.artifacts.read(ref))
        data[-1] ^= 1
        other = s.artifacts.put(bytes(data), ref.media_type, ref.schema)
        cert = s.artifacts.read_json(ArtifactRef.from_dict(doc["certificate"]))
        cert["tensor_sha256"] = other.digest
        forged = s.artifacts.put_json({**doc, "weights": other.to_dict(), "certificate": s.artifacts.put_json(
            cert, schema="numeric.certificate/1").to_dict()}, schema=pkg.schema)
        with pytest.raises((GuardViolation, InvalidPayload)):
            measure(s, forged, partition="development", key="forged")
        assert s.plane.runs() == []


def test_changed_program_cannot_inherit_known_program_origin(tmp_path):
    with ExperimentStore.init(tmp_path / "store") as s:
        ir = binding_ir()
        ir["outputs"][-1] = ir["outputs"][0]
        with pytest.raises(GuardViolation, match="origin"):
            build(s, ir, CONFIG, key="modified")


def test_identical_runner_bytes_scan_a_different_persisted_task(tmp_path):
    with ExperimentStore.init(tmp_path / "store") as s:
        binding = build(s, binding_ir(), CONFIG, key="binding")
        latch = {"schema": "boolean-stream/1", "fields": [{"name": "action", "type": "str", "labels": ["set", "clear"]}],
                 "state_bits": 1, "stages": [[["NOT", [1]]], [["ALL", [3, 4]]], [["ANY", [0, 5]]]],
                 "next": [6], "outputs": [3, 6]}
        other = build(s, latch, CONFIG, key="latch", task="generic-stream", regime="supplied-coreir")
        assert s.artifacts.read_json(other)["runner"] == s.artifacts.read_json(binding)["runner"]
        rows = predict(s, s.artifacts.read(other), [("set",), ("other",), ("clear",)])
        assert rows == [(0, 1), (1, 1), (1, 0)]
        assert predict(s, s.artifacts.read(binding), [("query", 1, 1)]) == [(1, 1, 0)]
        with pytest.raises(GuardViolation, match="binding task"):
            measure(s, other, partition="development", key="wrong-task")


@pytest.mark.parametrize("fault", ["transposed", "ignores-delete", "invalid-writes", "wrong-entity"])
def test_well_lowered_wrong_program_fails_independent_measurement(tmp_path, fault):
    ir = binding_ir(8)
    state = field_width(ir["fields"])
    first = state + ir["state_bits"]
    if fault in ("ignores-delete", "invalid-writes"):
        # A permanently false delete-enable or (add OR unknown) write-enable. Change only this behavior.
        for stage in ir["stages"]:
            for _, args in stage:
                args[:] = [i + int(i >= first) for i in args]
        for name in ("next", "outputs"):
            ir[name] = [i + int(i >= first) for i in ir[name]]
        ir["stages"].insert(0, [["ALL", [0, 1]]] if fault == "ignores-delete" else [["ANY", [0, 3]]])
    changed = 0
    for stage in ir["stages"]:
        for op, args in stage:
            if op != "ALL" or len(args) != 2:
                continue
            a, b = args
            if fault == "transposed" and 4 <= a < 12 and state <= b < state+64:
                row, col = divmod(b-state, 8)
                args[1] = state + col*8 + row
            elif fault in ("ignores-delete", "invalid-writes") and a > first and b == int(fault == "ignores-delete"):
                args[1] = first
            elif fault == "wrong-entity" and a == 4 and 13 <= b < 21:
                args[0] += 1
            else:
                continue
            changed += 1
    assert changed
    with ExperimentStore.init(tmp_path / "store") as s:
        pkg = build(s, ir, CONFIG, key="fault", regime="supplied-coreir")
        r = s.artifacts.read_json(measure(s, pkg, partition="development", key="measure"))
        assert not r["pass"] and r["scored"] == r["total"] == 416 and r["counts"]["incorrect"] > 0


def test_whole_state_decoder_alone_already_exceeds_size_gate():
    n = 3
    ir = binding_ir(n)
    state = field_width(ir["fields"])
    bits = ir["state_bits"]
    # One row per full relation. Even before computing its transition/output table this is too big.
    ir["stages"] = [[["NOT", [state+i]] for i in range(bits)],
                    [["ALL", [state+i if mask & (1 << i) else state+bits+i for i in range(bits)]]
                     for mask in range(1 << bits)]]
    ir["outputs"], ir["next"] = [state+bits*2], list(range(state, state+bits))
    report = certify(ir, compile_ir(ir, CONFIG))
    with pytest.raises(GuardViolation, match="quadratic"):
        binding_size_gate(n, report)
