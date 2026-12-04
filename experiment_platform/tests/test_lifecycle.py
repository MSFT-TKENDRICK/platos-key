"""Run/attempt/epoch lifecycle through the ControlPlane: guarded transitions, CAS, retries, campaigns."""

import sqlite3

import pytest

from cognitive_core.artifacts import ArtifactRef
from cognitive_core.errors import (
    ArtifactNotFound,
    GuardViolation,
    IdempotencyConflict,
    IllegalTransition,
    InvalidPayload,
    LedgerError,
    SubjectNotFound,
    VersionConflict,
)
from cognitive_core.store import ExperimentStore
from cognitive_core.trust import TRUST_PROFILE

COMPONENTS = ("spec", "oracle", "evaluator", "generator", "decision_rule")


@pytest.fixture()
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "store") as opened:
        yield opened


def components(store, tag="v1"):
    return {name: store.artifacts.put_json({"component": name, "tag": tag}, schema=f"demo.{name}/1") for name in COMPONENTS}


def open_epoch(store, lineage="lineage-a", key="epoch-1", tag="v1"):
    return store.plane.open_epoch(lineage, components(store, tag), authorized_by="tester", idempotency_key=key)


def spec_ref(store, n=1):
    return store.artifacts.put_json({"candidate": n}, schema="demo.candidate/1")


def propose(store, epoch_id, key="run-key-1", n=1, **kwargs):
    return store.plane.propose_run(spec_ref(store, n), epoch_id, idempotency_key=key, **kwargs)


def advance_to_running(store, run_id, tag):
    plane = store.plane
    plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local-0"}, idempotency_key=f"{tag}-alloc")
    return plane.start_attempt(run_id, expected_version=2, idempotency_key=f"{tag}-start")


# --- store ----------------------------------------------------------------------------------


def test_store_records_the_trust_profile_and_reopens(tmp_path):
    root = tmp_path / "s"
    with ExperimentStore.init(root) as created:
        manifest = created.manifest
        assert manifest["trust_profile"] == TRUST_PROFILE
        assert manifest["trust_profile"]["containment"] == "none"
        store_id = manifest["store_id"]
        head = created.ledger.head()
    with pytest.raises(LedgerError, match="not empty"):
        ExperimentStore.init(root)
    with ExperimentStore.open(root) as reopened:
        assert reopened.manifest["store_id"] == store_id
        assert reopened.ledger.head() == head
        assert reopened.verify().ok
    with pytest.raises(LedgerError, match="no store"):
        ExperimentStore.open(tmp_path / "missing")


def test_manifest_that_disagrees_with_the_ledger_is_reported(tmp_path):
    root = tmp_path / "s"
    ExperimentStore.init(root).close()
    manifest = root / "store.json"
    manifest.write_bytes(manifest.read_bytes().replace(b'"store_id":"', b'"store_id":"x'))
    with pytest.raises(LedgerError, match="manifest"):
        ExperimentStore.open(root)


# --- epochs ---------------------------------------------------------------------------------


def test_epoch_is_an_immutable_artifact_bound_to_five_component_digests(store):
    result = open_epoch(store)
    epoch = store.plane.epoch("epoch/lineage-a/1")
    assert result.subject.subject_id == "epoch/lineage-a/1" and epoch.state == "active"
    assert set(epoch.components) == set(COMPONENTS)
    document = store.artifacts.read_json(epoch.artifact, schema="cognitive_core.epoch/1")
    assert document["lineage"] == "lineage-a" and document["ordinal"] == 1 and document["predecessor"] is None
    assert document["components"] == {k: v.to_dict() for k, v in epoch.components.items()}
    assert store.ledger.entity("epoch/lineage-a/1").entity_kind == "Epoch"
    assert open_epoch(store).replayed


def test_epoch_validation(store):
    comps = components(store)
    with pytest.raises(InvalidPayload, match="components"):
        store.plane.open_epoch("l", {k: v for k, v in comps.items() if k != "oracle"}, authorized_by="t", idempotency_key="k")
    missing = ArtifactRef(digest="a" * 64, length=3, media_type="text/plain")
    with pytest.raises(ArtifactNotFound):
        store.plane.open_epoch("l", dict(comps, oracle=missing), authorized_by="t", idempotency_key="k2")
    open_epoch(store)
    with pytest.raises(GuardViolation, match="already exists"):
        open_epoch(store, key="epoch-again", tag="v2")
    with pytest.raises(IdempotencyConflict):
        open_epoch(store, tag="changed")


# --- run proposal ---------------------------------------------------------------------------


def test_run_binds_spec_epoch_digests_and_trust_profile(store):
    epoch = open_epoch(store).subject
    spec = spec_ref(store)
    result = store.plane.propose_run(spec, epoch.subject_id, idempotency_key="rk", campaign_id="camp", iteration=0)
    run = store.plane.run(result.run_id)
    assert (run.state, run.version, run.attempts) == ("proposed", 1, 0)
    assert run.spec == spec
    assert run.epoch_id == epoch.subject_id
    assert run.epoch_digest == store.plane.epoch(epoch.subject_id).artifact.digest
    assert run.trust_profile == TRUST_PROFILE
    assert (run.campaign_id, run.iteration) == ("camp", 0)
    assert store.ledger.entity(f"run/{run.run_id}").entity_kind == "Run"
    assert result.event.payload["trust_profile"] == TRUST_PROFILE


def test_run_proposal_rejects_bad_bindings(store):
    epoch_id = open_epoch(store).subject.subject_id
    with pytest.raises(SubjectNotFound):
        propose(store, "epoch/none/1")
    with pytest.raises(ArtifactNotFound):
        store.plane.propose_run(ArtifactRef(digest="b" * 64, length=1, media_type="text/plain"), epoch_id, idempotency_key="k")
    with pytest.raises(InvalidPayload, match="iteration"):
        propose(store, epoch_id, key="k2", campaign_id="camp")
    with pytest.raises(InvalidPayload, match="iteration"):
        propose(store, epoch_id, key="k3", campaign_id="camp", iteration=-1)
    with pytest.raises(InvalidPayload, match="campaign_id"):
        propose(store, epoch_id, key="k4", iteration=2)
    with pytest.raises(GuardViolation, match="epoch_digest"):
        store.ledger.append(
            "RunProposed",
            {"run_id": "r1", "spec": spec_ref(store).to_dict(), "epoch_id": epoch_id, "epoch_digest": "c" * 64,
             "trust_profile": dict(TRUST_PROFILE), "campaign_id": None, "iteration": None},
            command_key="direct-1",
        )
    with pytest.raises(LedgerError, match="trust profile"):
        store.ledger.append(
            "RunProposed",
            {"run_id": "r1", "spec": spec_ref(store).to_dict(), "epoch_id": epoch_id,
             "epoch_digest": store.plane.epoch(epoch_id).artifact.digest,
             "trust_profile": dict(TRUST_PROFILE, containment="sandbox"), "campaign_id": None, "iteration": None},
        )
    assert store.plane.runs() == []


def test_duplicate_specs_produce_independent_run_occurrences(store):
    epoch_id = open_epoch(store).subject.subject_id
    first = propose(store, epoch_id, key="a")
    second = propose(store, epoch_id, key="b")
    assert first.run_id != second.run_id
    assert store.plane.run(first.run_id).spec == store.plane.run(second.run_id).spec
    advance_to_running(store, first.run_id, "a")
    assert store.plane.run(first.run_id).state == "running"
    assert (store.plane.run(second.run_id).state, store.plane.run(second.run_id).version) == ("proposed", 1)
    replay = propose(store, epoch_id, key="a")
    assert replay.replayed and replay.run_id == first.run_id
    assert len(store.plane.runs()) == 2


# --- legal lifecycle, CAS and illegal transitions ----------------------------------------------


def test_full_lifecycle_with_versions_costs_and_terminal_state(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    assert plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local-0"}, idempotency_key="1").subject.version == 2
    started = plane.start_attempt(run_id, expected_version=2, idempotency_key="2")
    assert started.subject.state == "running" and started.subject.data["live_attempt"] == f"attempt/{run_id}/1"
    result = store.artifacts.put_json({"score": "0.75"}, schema="demo.result/1")
    finished = plane.finish_attempt(
        run_id, expected_version=3, attempt_number=1, outcome="completed", cost={"wall_ms": 1200, "tokens": 40},
        result=result, idempotency_key="3",
    )
    assert finished.subject.state == "attempt_finished"
    done = plane.finish_run(run_id, expected_version=4, idempotency_key="4")
    run = plane.run(run_id)
    assert (done.subject.state, run.state, run.version, run.attempts) == ("completed", "completed", 5, 1)
    assert run.total_cost == {"wall_ms": 1200, "tokens": 40}
    (attempt,) = plane.attempts(run_id)
    assert (attempt.number, attempt.outcome, attempt.cost, attempt.result) == (1, "completed", {"wall_ms": 1200, "tokens": 40}, result)
    assert [e.kind for e in store.ledger.stream_events(f"run/{run_id}")] == [
        "RunProposed", "RunAllocated", "AttemptStarted", "AttemptFinished", "RunFinished"]
    assert store.verify().ok


@pytest.mark.parametrize(
    "step, error",
    [
        (lambda p, r: p.start_attempt(r, expected_version=1, idempotency_key="x"), IllegalTransition),
        (lambda p, r: p.finish_run(r, expected_version=1, idempotency_key="x"), IllegalTransition),
        (lambda p, r: p.finish_attempt(r, expected_version=1, attempt_number=1, outcome="completed", cost={}, idempotency_key="x"), IllegalTransition),
        (lambda p, r: p.invalidate_run(r, expected_version=1, reason="r", authority="a", idempotency_key="x"), IllegalTransition),
        (lambda p, r: p.allocate_run(r, expected_version=9, allocation={}, idempotency_key="x"), VersionConflict),
        (lambda p, r: p.allocate_run("ghost", expected_version=1, allocation={}, idempotency_key="x"), SubjectNotFound),
    ],
    ids=["start-before-allocate", "finish-before-attempt", "attempt-finish-before-start", "invalidate-live-run", "stale-cas", "unknown-run"],
)
def test_illegal_transitions_from_proposed_are_rejected_and_leave_no_trace(store, step, error):
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    head = store.ledger.head()
    with pytest.raises(error):
        step(store.plane, run_id)
    assert store.ledger.head() == head


def test_transitions_after_the_run_has_moved_on(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    with pytest.raises(IllegalTransition):
        plane.allocate_run(run_id, expected_version=3, allocation={}, idempotency_key="again")
    with pytest.raises(IllegalTransition):
        plane.cancel_run(run_id, expected_version=3, reason="late", idempotency_key="cancel")
    with pytest.raises(IllegalTransition):
        plane.finish_run(run_id, expected_version=3, idempotency_key="fin")
    with pytest.raises(IllegalTransition):
        plane.start_attempt(run_id, expected_version=3, idempotency_key="dup-start")
    with pytest.raises(GuardViolation, match="live attempt"):
        plane.finish_attempt(run_id, expected_version=3, attempt_number=2, outcome="failed", cost={},
                             failure={"code": "x", "message": "m"}, idempotency_key="wrong-attempt")
    with pytest.raises(VersionConflict):
        plane.finish_attempt(run_id, expected_version=2, attempt_number=1, outcome="completed", cost={}, idempotency_key="stale")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"outcome": "completed", "failure": {"code": "x", "message": "m"}}, "failure"),
        ({"outcome": "failed"}, "failure"),
        ({"outcome": "exploded", "failure": {"code": "x", "message": "m"}}, "outcome"),
        ({"outcome": "completed", "cost": {"wall_ms": -1}}, "cost"),
        ({"outcome": "completed", "cost": {"wall_ms": 1.5}}, "cost"),
        ({"outcome": "completed", "cost": {"Bad Key": 1}}, "cost"),
        ({"outcome": "failed", "failure": {"code": "x", "message": "m"}, "result": "nope"}, "result"),
    ],
)
def test_attempt_outcome_payload_validation(store, kwargs, message):
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    args = {"cost": {}, "failure": None, "result": None, **kwargs}
    with pytest.raises((InvalidPayload, GuardViolation), match=message):
        store.plane.finish_attempt(run_id, expected_version=3, attempt_number=1, idempotency_key="bad", **args)
    assert store.plane.run(run_id).state == "running"


def test_cancelled_runs_are_terminal(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    plane.cancel_run(run_id, expected_version=1, reason="no longer needed", idempotency_key="c")
    assert plane.run(run_id).state == "cancelled"
    with pytest.raises(IllegalTransition):
        plane.allocate_run(run_id, expected_version=2, allocation={}, idempotency_key="a")


# --- failures, censoring and retries are preserved ----------------------------------------------


def test_retries_preserve_every_failed_attempt_and_its_cost(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    plane.finish_attempt(run_id, expected_version=3, attempt_number=1, outcome="timed_out", cost={"wall_ms": 5000},
                         failure={"code": "timeout", "message": "exceeded 5s"}, idempotency_key="f1")
    with pytest.raises(InvalidPayload, match="retry_reason"):
        plane.start_attempt(run_id, expected_version=4, idempotency_key="s2-no-reason")
    plane.start_attempt(run_id, expected_version=4, retry_reason="timeout is transient", idempotency_key="s2")
    plane.finish_attempt(run_id, expected_version=5, attempt_number=2, outcome="censored", cost={"wall_ms": 90},
                         failure={"code": "orphaned", "message": "worker vanished"}, idempotency_key="f2")
    plane.start_attempt(run_id, expected_version=6, retry_reason="rerun after orphan", idempotency_key="s3")
    plane.finish_attempt(run_id, expected_version=7, attempt_number=3, outcome="completed", cost={"wall_ms": 700},
                         idempotency_key="f3")
    plane.finish_run(run_id, expected_version=8, idempotency_key="fin")
    run = plane.run(run_id)
    assert (run.state, run.attempts, run.total_cost) == ("completed", 3, {"wall_ms": 5790})
    attempts = plane.attempts(run_id)
    assert [(a.number, a.outcome) for a in attempts] == [(1, "timed_out"), (2, "censored"), (3, "completed")]
    assert attempts[0].failure == {"code": "timeout", "message": "exceeded 5s"}
    assert attempts[1].retry_reason == "timeout is transient" and attempts[2].retry_reason == "rerun after orphan"
    assert store.verify().ok


def test_a_completed_attempt_cannot_be_retried_and_failed_runs_stay_failed(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    plane.finish_attempt(run_id, expected_version=3, attempt_number=1, outcome="completed", cost={}, idempotency_key="f")
    with pytest.raises(IllegalTransition, match="completed"):
        plane.start_attempt(run_id, expected_version=4, retry_reason="again", idempotency_key="s2")
    other = propose(store, "epoch/lineage-a/1", key="second").run_id
    advance_to_running(store, other, "o")
    plane.finish_attempt(other, expected_version=3, attempt_number=1, outcome="failed", cost={"wall_ms": 3},
                         failure={"code": "crash", "message": "segfault"}, idempotency_key="of")
    assert plane.finish_run(other, expected_version=4, idempotency_key="ofin").subject.state == "failed"


def test_invalidation_supersedes_the_finish_event_and_keeps_history(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    plane.finish_attempt(run_id, expected_version=3, attempt_number=1, outcome="completed", cost={"wall_ms": 9}, idempotency_key="f")
    finish = plane.finish_run(run_id, expected_version=4, idempotency_key="fin")
    inval = plane.invalidate_run(run_id, expected_version=5, reason="evaluator bug found", authority="reviewer", idempotency_key="inv")
    run = plane.run(run_id)
    assert run.state == "invalidated" and run.previous_state == "completed"
    assert run.invalidation == {"reason": "evaluator bug found", "authority": "reviewer"}
    assert inval.event.supersedes == (finish.event.event_id,) and inval.event.caused_by == (finish.event.event_id,)
    assert store.ledger.superseded_by(finish.event.event_id) == inval.event.seq
    assert plane.attempts(run_id)[0].outcome == "completed"
    with pytest.raises(IllegalTransition):
        plane.invalidate_run(run_id, expected_version=6, reason="x", authority="y", idempotency_key="inv2")
    other = propose(store, "epoch/lineage-a/1", key="second").run_id
    advance_to_running(store, other, "o")
    plane.finish_attempt(other, expected_version=3, attempt_number=1, outcome="completed", cost={}, idempotency_key="of")
    plane.finish_run(other, expected_version=4, idempotency_key="ofin")
    bare = {"run_id": other, "expected_version": 5, "reason": "r", "authority": "a"}
    with pytest.raises(GuardViolation, match="supersede"):
        store.ledger.append("RunInvalidated", bare)
    proposal = next(store.ledger.stream_events(f"run/{other}"))
    with pytest.raises(GuardViolation, match="finish event"):
        store.ledger.append("RunInvalidated", bare, supersedes=[proposal.event_id])
    assert plane.run(other).state == "completed"
    assert store.verify().ok


# --- multi-iteration campaign, restart and recovery ---------------------------------------------------


def run_iteration(store, epoch_id, iteration, *, fail_first):
    plane = store.plane
    tag = f"it{iteration}"
    run_id = plane.propose_run(
        spec_ref(store, iteration), epoch_id, idempotency_key=f"{tag}-propose", campaign_id="camp-1", iteration=iteration
    ).run_id
    version = 1
    plane.allocate_run(run_id, expected_version=version, allocation={"slot": "local-0"}, idempotency_key=f"{tag}-alloc")
    version += 1
    plane.start_attempt(run_id, expected_version=version, idempotency_key=f"{tag}-s1")
    version += 1
    if fail_first:
        plane.finish_attempt(run_id, expected_version=version, attempt_number=1, outcome="failed", cost={"wall_ms": 100},
                             failure={"code": "flaky", "message": "evaluator crashed"}, idempotency_key=f"{tag}-f1")
        plane.start_attempt(run_id, expected_version=version + 1, retry_reason="flaky evaluator", idempotency_key=f"{tag}-s2")
        version += 2
        number = 2
    else:
        number = 1
    score = store.artifacts.put_json({"iteration": iteration, "score": str(iteration * 10)}, schema="demo.result/1")
    plane.finish_attempt(run_id, expected_version=version, attempt_number=number, outcome="completed", cost={"wall_ms": 200},
                         result=score, idempotency_key=f"{tag}-f{number}")
    plane.finish_run(run_id, expected_version=version + 1, idempotency_key=f"{tag}-fin")
    return run_id


def test_campaign_iterations_persist_across_restarts_with_failures_and_costs(tmp_path):
    root = tmp_path / "s"
    with ExperimentStore.init(root) as first:
        epoch_id = open_epoch(first).subject.subject_id
        run_iteration(first, epoch_id, 0, fail_first=True)
    with ExperimentStore.open(root) as second:
        summary = second.plane.campaign("camp-1")
        assert summary["next_iteration"] == 1
        run_iteration(second, epoch_id, summary["next_iteration"], fail_first=False)
    with ExperimentStore.open(root) as third:
        run_iteration(third, epoch_id, third.plane.campaign("camp-1")["next_iteration"], fail_first=True)
    with ExperimentStore.open(root) as final:
        summary = final.plane.campaign("camp-1")
        assert summary["next_iteration"] == 3
        assert [r["iteration"] for r in summary["runs"]] == [0, 1, 2]
        assert [r["state"] for r in summary["runs"]] == ["completed"] * 3
        assert [r["attempts"] for r in summary["runs"]] == [2, 1, 2]
        assert summary["total_cost"] == {"wall_ms": 300 + 200 + 300}
        assert summary["failed_attempts"] == 2
        assert len({r["run_id"] for r in summary["runs"]}) == 3
        assert len({r["spec_digest"] for r in summary["runs"]}) == 3
        report = final.verify()
        assert report.ok, report


def test_orphaned_live_attempt_can_be_censored_after_a_restart(tmp_path):
    root = tmp_path / "s"
    with ExperimentStore.init(root) as first:
        run_id = propose(first, open_epoch(first).subject.subject_id).run_id
        advance_to_running(first, run_id, "r")
    with ExperimentStore.open(root) as second:
        run = second.plane.run(run_id)
        assert (run.state, run.live_attempt) == ("running", f"attempt/{run_id}/1")
        second.plane.finish_attempt(run_id, expected_version=run.version, attempt_number=1, outcome="censored", cost={},
                                    failure={"code": "orphaned", "message": "process exited before reporting"}, idempotency_key="recover")
        assert second.plane.run(run_id).state == "attempt_finished"
        assert second.plane.finish_run(run_id, expected_version=4, idempotency_key="fin").subject.state == "censored"


# --- store-level verification ---------------------------------------------------------------------


def test_store_verify_replays_lifecycle_and_detects_forged_state(store):
    plane = store.plane
    run_id = propose(store, open_epoch(store).subject.subject_id).run_id
    advance_to_running(store, run_id, "r")
    assert store.verify().ok
    conn = sqlite3.connect(store.ledger.path, isolation_level=None)
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')
    conn.execute("UPDATE subject_state SET state='completed' WHERE subject_id=?", (f"run/{run_id}",))
    report = store.verify()
    assert not report.ok and "state_divergence" in {p.code for p in report.ledger.problems}


def test_store_verify_reports_missing_and_corrupt_artifacts(store):
    epoch = open_epoch(store).subject
    run_id = propose(store, epoch.subject_id).run_id
    spec = store.plane.run(run_id).spec
    assert store.verify().ok
    store.artifacts.path_for(spec.digest).write_bytes(b"tampered")
    report = store.verify()
    assert not report.ok
    assert any(p.code == "artifact" and spec.digest in p.detail for p in report.artifact_problems)
    store.artifacts.path_for(spec.digest).unlink()
    assert any("not found" in p.detail.lower() for p in store.verify().artifact_problems)
