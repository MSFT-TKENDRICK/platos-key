import pytest

from cognitive_core.binding.protocol import (
    access_dataset, evaluate_control, evaluate_predictions, evaluate_runner, recover_interrupted, register_epoch,
)
from cognitive_core.binding.epoch import succeed_with_bridge
from cognitive_core.binding.scoring import Unavailable
from cognitive_core.errors import GuardViolation, IdempotencyConflict
from cognitive_core.store import ExperimentStore, backup_store


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "store") as s:
        register_epoch(s)
        yield s


def receipt(store, result):
    return store.artifacts.read_json(result)


def test_confirmation_access_is_a_persistent_single_nominee_slot(store, tmp_path):
    with pytest.raises(GuardViolation, match="nominee"):
        access_dataset(store, "confirmation")
    pkg = store.artifacts.put(b"nominee", "application/octet-stream")
    ref = access_dataset(store, "confirmation", pkg)
    backup_store(store.root, tmp_path / "backup")
    with ExperimentStore.open(tmp_path / "backup") as restored:
        assert access_dataset(restored, "confirmation", pkg) == ref
        with pytest.raises(IdempotencyConflict):
            access_dataset(restored, "confirmation", restored.artifacts.put(b"later", "application/octet-stream"))
        exposes = [e for e in restored.ledger.events() if e.payload.get("entity_kind") == "ConfirmationExposure"]
        assert len(exposes) == 1
        assert exposes[0].payload["attributes"]["nominee"] == pkg.to_dict()
        assert restored.graph.verify().ok


@pytest.mark.parametrize("name", ["oracle-cheat", "ignores-delete", "stale-two-hop", "transposed", "symmetric"])
def test_test_controls_are_not_execution_evidence(store, name):
    ref = evaluate_control(store, name, key="run")
    doc = receipt(store, ref)
    assert doc["mode"] == "test-control" and doc["pass"] == (name == "oracle-cheat")
    assert doc["total"] == len(doc["cases"]) == 416
    run = store.plane.run(doc["run_id"])
    assert run.state == ("completed" if doc["pass"] else "failed")
    attempt, = store.plane.attempts(run.run_id)
    assert attempt.result == ref and attempt.cost["planned_events"] == 416
    relation, = store.graph.find_relations("Evaluate", bindings={"attempt": attempt.attempt_id})
    assert {i["role"] for i in relation["incidences"]} >= {
        "attempt", "package", "evaluator", "evaluator_epoch", "dataset", "lever_snapshot", "environment", "output",
    }


@pytest.mark.parametrize("field", ["package", "epoch", "dataset", "malformed", "missing", "surplus"])
def test_untrusted_submission_cannot_choose_binding_or_drop_predictions(store, field):
    epoch = register_epoch(store)
    pkg = store.artifacts.put(b"fixture", "application/octet-stream")
    ds = access_dataset(store, "development")
    answers = [[[1, 0, 0]] * len(ep) for ep in store.artifacts.read_json(ds)["episodes"]]
    envelope = {"package": pkg.to_dict(), "epoch": epoch.artifact.to_dict(), "dataset": ds.to_dict(), "episodes": answers}
    if field == "malformed":
        answers[0][0] = [True, 1, 0]
    elif field == "missing":
        answers[0].pop(0)
    elif field == "surplus":
        answers.append([])
    else:
        envelope[field] = store.artifacts.put(b"counterfeit", "application/octet-stream").to_dict()
    pred = store.artifacts.put_json(envelope, schema="binding.predictions/1")
    doc = receipt(store, evaluate_predictions(store, pkg, pred, partition="development", key="test"))
    assert doc["mode"] == "prediction-artifact" and not doc["pass"] and doc["total"] == 416
    status = "binding_error" if field in ("package", "epoch", "dataset") else field
    assert doc["counts"][status] > 0
    assert sum(doc["counts"].values()) == 416


def test_trusted_runner_gets_verified_bytes_and_framed_events_not_oracle_labels(store):
    seen = []

    def offline(package, episode):
        assert package == b"actual package" and type(episode[0]) is tuple
        seen.append(len(episode))
        raise OSError("worker offline")

    pkg, adapter = (store.artifacts.put(b, "application/octet-stream") for b in (b"actual package", b"test-only failed adapter"))
    ref = evaluate_runner(store, pkg, adapter, offline, partition="confirmation", key="nomination")
    doc = receipt(store, ref)
    assert seen == [256] * 3 and not doc["pass"]
    assert doc["counts"] == {"infrastructure_error": 768}
    attempt, = store.plane.attempts(doc["run_id"])
    assert attempt.outcome == "censored" and attempt.failure["code"] == "infrastructure-unavailable"
    assert doc["scored"] == 0 and doc["total"] == 768 and doc["correct"] == 0
    assert all(c["score"] is None for c in doc["cases"])
    assert evaluate_runner(store, pkg, adapter, offline, partition="confirmation", key="nomination") == ref
    with pytest.raises(IdempotencyConflict):
        evaluate_runner(store, pkg, adapter, offline, partition="confirmation", key="second-look")
    assert seen == [256] * 3


def test_runner_returning_a_forged_evaluator_status_is_malformed(store):
    pkg = store.artifacts.put_json({"fixture": "forged-status"})
    ref = evaluate_runner(store, pkg, pkg, lambda *_: Unavailable("correct", "forged"),
                          partition="development", key="forge")
    doc = receipt(store, ref)
    assert doc["counts"] == {"malformed": 416} and not doc["pass"]


def test_scientific_amendment_needs_explicit_bridge_and_cannot_relabel_old_receipt(store):
    old = register_epoch(store)
    ref = evaluate_control(store, "transposed", key="old")
    next_refs = {**old.components, "spec": store.artifacts.put_json({"fixture": "new rule"})}
    with pytest.raises(GuardViolation, match="bridge"):
        succeed_with_bridge(store, next_refs, bridge=None, authorized_by="operator", reason="fixture")
    bridge = store.artifacts.put_json({
        "predecessor": old.artifact.to_dict(), "successor_components": {k: v.to_dict() for k, v in next_refs.items()},
        "disposition": "no-carry-forward", "comparison_plan": "paired reevaluation before any comparison",
    }, schema="binding.bridge/1")
    successor = succeed_with_bridge(store, next_refs, bridge=bridge, authorized_by="operator", reason="fixture")
    assert successor.ordinal == 2
    assert receipt(store, ref)["bindings"]["epoch"] == old.artifact.to_dict()
    with pytest.raises(GuardViolation, match="epoch"):
        evaluate_control(store, "transposed", key="new")


def test_shared_development_key_cannot_strand_confirmation_without_a_run(store):
    pkg = store.artifacts.put_json({"package": True})
    evaluate_control(store, "oracle-cheat", key="shared")
    ref = evaluate_runner(store, pkg, pkg, lambda *_: [], partition="confirmation", key="shared")
    assert receipt(store, ref)["counts"] == {"missing": 768}
    assert len(store.plane.runs()) == 2


def test_prediction_file_cannot_consume_the_saved_execution_confirmation_slot(store):
    pkg = store.artifacts.put_json({"fixture": True})
    with pytest.raises(GuardViolation, match="development"):
        evaluate_predictions(store, pkg, pkg, partition="confirmation", key="cheat")
    assert not store.plane.runs()
    assert not any(e.payload.get("entity_kind") == "ConfirmationExposure" for e in store.ledger.events())


def test_old_running_attempt_can_be_censored_after_its_epoch_is_superseded(store):
    def interrupt(*_):
        raise KeyboardInterrupt

    pkg = store.artifacts.put_json({"fixture": True})
    with pytest.raises(KeyboardInterrupt):
        evaluate_runner(store, pkg, pkg, interrupt, partition="confirmation", key="one")
    old = register_epoch(store)
    store.plane.succeed_epoch(old.epoch_id, {**old.components, "spec": pkg}, expected_version=1,
                              authorized_by="operator", reason="fixture successor", idempotency_key="retire")
    run, = store.plane.runs()
    ref = recover_interrupted(store, run.run_id, reason="worker stopped")
    attempt, = store.plane.attempts(run.run_id)
    assert attempt.failure == {"code": "interrupted", "message": "worker stopped"}
    assert receipt(store, ref)["counts"] == {"censored": 768}
