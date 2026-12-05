import copy
import json
from fractions import Fraction
import sys

import pytest

from cognitive_core.formal.bounds import capacity, finite_error, examples
from cognitive_core.formal.evidence import FormalFailure, check, inspect_receipt, invoke, result, runtime_bridge
from cognitive_core.formal.subject import emit_core, load_subject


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


def test_missing_verifier_records_unknown_not_a_skip(tmp_path):
    out = tmp_path / "failed"
    with pytest.raises(FormalFailure, match="missing"):
        check(tmp_path / "missing", tmp_path / "missing.zip", out)
    assert json.loads((out / "failure.json").read_text())["status"] == "UNKNOWN"
    assert not (out / "receipt.json").exists()


def test_unsupported_subject_interface_fails_before_proof():
    wrong = copy.deepcopy(load_subject().ir)
    wrong["fields"][0]["labels"][0] = "different"
    with pytest.raises(FormalFailure, match="interface"):
        emit_core(wrong)


def test_scope_counterexamples_use_the_correct_domain_and_transition():
    records = examples()
    assert records["finite_domain_rank"]["distinct_scalar_codes"] == 256
    assert records["jacobian_cancellation"]["second_moment"] == 1
    assert records["jacobian_cancellation"]["square_of_mean"] == 0
    assert records["wrong_transition_constant"]["incorrect_teacher_based_bound"] == "3"
    assert records["wrong_transition_constant"]["student_based_bound_and_actual_error"] == "7"


@pytest.mark.parametrize("change", [
    {"verified": 0}, {"verified": True}, {"errors": True}, {"success": "unknown"},
    {"encountered-vir-error": True}, {"is-verifying-entire-crate": False},
    {"encountered-error": True},
])
def test_unknown_partial_and_unsupported_checker_reports_fail_closed(change):
    summary = {"verified": 20, "errors": 0, "success": True, "encountered-error": False,
               "encountered-vir-error": False, "is-verifying-entire-crate": True, **change}
    record = {"exit_code": 0, "timed_out": False, "stderr": "",
              "stdout": json.dumps({"verification-results": summary,
                                    "verus": {"version": "0.2026.11.29.f823b28"}})}
    with pytest.raises(FormalFailure):
        result(record, positive=True, expected_count=20)


def test_actual_process_timeout_is_unknown(tmp_path):
    record = invoke([sys.executable, "-c", "import time; time.sleep(10)"], cwd=tmp_path, timeout=0.1)
    assert record["timed_out"] and record["exit_code"] != 0
    with pytest.raises(FormalFailure, match="timeout"):
        result(record, positive=True, expected_count=20)
