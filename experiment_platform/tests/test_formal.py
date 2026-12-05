import copy
import json
from fractions import Fraction

import pytest

from cognitive_core.formal.bounds import capacity, finite_error, examples
from cognitive_core.formal.evidence import FormalFailure, inspect_receipt, result, runtime_bridge
from cognitive_core.formal.subject import load_subject


def test_exact_dimension_and_horizon_frontiers():
    assert capacity(bits=2, width=3, message_bits=8, bypass_bits=0) == Fraction(1, 4)
    assert capacity(bits=2, width=3, message_bits=8, bypass_bits=2) == 1
    assert finite_error(Fraction(1, 2), Fraction(1, 10), 0, 3) == Fraction(7, 40)
    assert finite_error(1, Fraction(1, 10), 0, 3) == Fraction(3, 10)
    assert finite_error(2, Fraction(1, 10), 0, 3) == Fraction(7, 10)
    with pytest.raises(ValueError):
        capacity(bits=32, width=1, message_bits=2, bypass_bits=-1)
    with pytest.raises(ValueError):
        finite_error(1, 0.1, 0, 2)


def test_counterexamples_are_exact_and_count_hidden_memory():
    result = examples()
    assert result["pca"]["retained_energy"] == "1000000/1000001"
    assert result["pca"]["best_projected_accuracy"] == "1/2"
    assert result["dual"]["pairing"] == result["dual"]["correct_pairing"]
    assert result["dual"]["wrong_pairing"] != result["dual"]["pairing"]
    assert result["bypass"]["without_bypass"] == "1/4"
    assert result["bypass"]["with_bypass"] == "1"


def test_subject_binds_saved_root_and_independent_certificate():
    subject = load_subject()
    assert subject.report["stored_parameters"] == 1682
    assert subject.report["state_bits"] == 64
    tampered = bytearray(subject.weights)
    tampered[-1] ^= 1
    with pytest.raises(FormalFailure, match="subject"):
        load_subject(weights=bytes(tampered))
    wrong = copy.deepcopy(subject.ir)
    wrong["next"].reverse()
    with pytest.raises(FormalFailure, match="subject"):
        load_subject(ir=wrong)


def test_archived_success_is_not_live_authority(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"schema": "formal.receipt/1", "status": "PROVED"}))
    with pytest.raises(FormalFailure):
        inspect_receipt(tmp_path)


def test_runtime_evidence_is_durable_json():
    witness = runtime_bridge(load_subject())
    assert json.loads(json.dumps(witness))["records"]["vector"]["malformed_preserved_state"] == 3


@pytest.mark.parametrize("change", [
    {"timed_out": True}, {"stdout": ""}, {"exit_code": 1},
    {"stdout": '{"verification-results":{"success":true}}'},
])
def test_checker_failure_is_never_a_positive_proof(change):
    record = {"exit_code": 0, "timed_out": False, "stderr": "", "stdout": "", **change}
    with pytest.raises(FormalFailure):
        result(record, positive=True, expected_count=20)


def test_a_parse_error_is_not_a_negative_control():
    with pytest.raises(FormalFailure):
        result({"timed_out": False, "exit_code": 1, "stdout": "{}", "stderr": "syntax error"},
               positive=False)
