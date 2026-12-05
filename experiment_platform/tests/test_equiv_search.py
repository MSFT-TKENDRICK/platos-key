import copy

import pytest

from cognitive_core import canonical
from cognitive_core.artifacts import ArtifactRef
from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build, measure
from cognitive_core.compiled.schema import CONFIG, field_width
from cognitive_core.equiv import compare, verify_proof
from cognitive_core.errors import GuardViolation
from cognitive_core.search import transform
from cognitive_core.store import ExperimentStore


def encoded(ir):
    return canonical.encode(ir)


def cost(ir):
    return certify(ir, compile_ir(ir, CONFIG))


def test_complete_step_proof_and_actual_composed_parameter_reduction():
    reference = binding_ir()
    fused, fusion = transform(reference, "fusion")
    shared, sharing = transform(fused, "sharing")
    assert fusion["changes"] > 0 and sharing["changes"] > 0
    before, after = cost(reference), cost(shared)
    assert after["stored_parameters"] < before["stored_parameters"]
    assert after["layers"] <= before["layers"]
    proof = compare(encoded(reference), encoded(shared))
    assert proof["equivalent"] is True
    assert proof["coverage"]["tokens"] == 324
    assert proof["coverage"]["obligations"] == 324 * 67
    assert proof["coverage"]["full_states_per_token"] == str(2**64)
    assert proof["coverage"]["max_support"] == 15
    verify_proof(encoded(reference), encoded(shared), proof)
    forged = copy.deepcopy(proof)
    forged["coverage"]["tokens"] -= 1
    with pytest.raises(GuardViolation, match="proof"):
        verify_proof(encoded(reference), encoded(shared), forged)


def test_generic_rules_and_bounded_cegis_are_not_binding_solvers():
    ir = {"schema": "boolean-stream/1", "fields": [{"name": "x", "type": "str", "labels": ["a", "b"]}],
          "state_bits": 1, "stages": [[["ALL", [0, 1]]], [["ALL", [4, 2]]]],
          "next": [3], "outputs": [5]}
    fused, _ = transform(ir, "fusion")
    assert compare(encoded(ir), encoded(fused))["equivalent"]
    assert cost(fused)["stored_parameters"] < cost(ir)["stored_parameters"]
    redundant = {**ir, "stages": [[["NOT", [3]]], [["NOT", [4]]]], "outputs": [5]}
    cell, report = transform(redundant, "cells")
    assert report["reference_queries"] > 0 and report["hypotheses"] > 0
    assert cost(cell)["stored_parameters"] < cost(redundant)["stored_parameters"]
    assert compare(encoded(redundant), encoded(cell))["equivalent"]


def test_development_passing_rare_mutant_is_not_equivalent(tmp_path):
    reference = binding_ir()
    mutant = copy.deepcopy(reference)
    first = field_width(reference["fields"])
    rare = sorted({first + j for j in range(8)} | {first + 8*i + 7 for i in range(8)})
    wire = first + 64 + sum(map(len, mutant["stages"]))
    mutant["stages"].extend([
        [["ALL", [2, 4, 20, *rare]]],
        [["NOT", [wire]]],
        [["ALL", [mutant["outputs"][-1], wire+1]]],
    ])
    mutant["outputs"][-1] = wire+2
    with ExperimentStore.init(tmp_path / "store") as store:
        pkg = build(store, mutant, CONFIG, key="rare-mutant", regime="supplied-coreir")
        receipt = measure(store, pkg, partition="development", key="rare-development")
        assert store.artifacts.read_json(receipt)["counts"] == {"correct": 416}
    result = compare(encoded(reference), encoded(mutant))
    assert result["equivalent"] is False
    assert result["counterexample"]["endpoint"] == "output/2"
    assert result["counterexample"]["token_codes"] == [2, 0, 7]
    assert result["counterexample"]["reference"] != result["counterexample"]["candidate"]


@pytest.mark.parametrize("fault", ["next", "state-permutation", "capacity", "framing", "cycle", "unsupported", "large-support"])
def test_rejects_cheating_broken_rewrites_and_unproved_cases(fault):
    reference = binding_ir()
    candidate = copy.deepcopy(reference)
    if fault == "next":
        candidate["next"][0] = 0
    elif fault == "state-permutation":
        candidate["next"][0], candidate["next"][1] = candidate["next"][1], candidate["next"][0]
    elif fault == "capacity":
        candidate["state_bits"] = 63
    elif fault == "framing":
        candidate["fields"][0]["labels"].reverse()
    elif fault == "cycle":
        candidate["stages"][0][0][1] = [10000]
    elif fault == "unsupported":
        candidate["stages"][0][0][0] = "XOR"
    else:
        start = field_width(candidate["fields"])
        last = start + 64 + sum(map(len, candidate["stages"]))
        candidate["stages"].append([["ALL", list(range(start, start+30))]])
        candidate["outputs"][-1] = last
    if fault in ("next", "state-permutation"):
        assert compare(encoded(reference), encoded(candidate))["equivalent"] is False
    else:
        with pytest.raises(GuardViolation):
            compare(encoded(reference), encoded(candidate))


def test_saved_weights_cannot_inherit_a_forged_complete_proof(tmp_path):
    from cognitive_core.compiled.package import open_core
    from cognitive_core.errors import InvalidPayload
    with ExperimentStore.init(tmp_path / "store") as store:
        pkg = build(store, binding_ir(), CONFIG, key="root")
        manifest = store.artifacts.read_json(pkg)
        weight = ArtifactRef.from_dict(manifest["weights"])
        raw = bytearray(store.artifacts.read(weight))
        raw[-1] ^= 1
        manifest["weights"] = store.artifacts.put(bytes(raw), weight.media_type, weight.schema).to_dict()
        forged = store.artifacts.put_json(manifest, schema=pkg.schema)
        with pytest.raises((InvalidPayload, GuardViolation)):
            open_core(store, forged)


def test_factor_delivery_changes_a_real_applicable_generation_rule():
    from cognitive_core.levers import resolve
    from cognitive_core.levers.worker import Factors
    from cognitive_core.search import proposals
    reference = binding_ir()
    costs = {}
    for enabled in (False, True):
        arm = {"id": str(enabled), "values": {"fusion": enabled, "sharing": False, "cells": False}}
        payload, digest = resolve(arm, campaign="treatment-control")
        worker = Factors(payload, digest)
        choices = proposals(reference, worker)
        costs[enabled] = min(cost(p["ir"])["stored_parameters"] for p in choices)
        assert worker.receipt()["unused"] == []
    assert costs[True] < costs[False]
