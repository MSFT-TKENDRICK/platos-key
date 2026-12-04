"""Backup and restore: a verified, self-consistent copy of a store that can resume work."""

from __future__ import annotations

import sqlite3

import pytest

from cognitive_core.errors import IdempotencyConflict, LedgerError, LedgerIntegrityError
from cognitive_core.graph_schema import GraphSchema, RelationSpec, RoleSpec
from cognitive_core.store import ExperimentStore, backup_store
from world import advance_to_running, build_world, propose


@pytest.fixture
def populated(tmp_path):
    """A store with an epoch, a finished run that failed once and was retried, and a graph relation."""
    with ExperimentStore.init(tmp_path / "source") as store:
        world = build_world(store)
        run = propose(store, world.epoch_id, key="hill-0", campaign_id="camp", iteration=0)
        run_id = run.run_id
        advance_to_running(store, run_id, "hill-0")
        failed = store.plane.finish_attempt(
            run_id, expected_version=3, attempt_number=1, outcome="failed", cost={"wall_ms": 40},
            failure={"code": "oom", "message": "out of memory"}, idempotency_key="hill-0-fail",
        )
        retried = store.plane.start_attempt(run_id, expected_version=failed.subject.version, retry_reason="oom", idempotency_key="hill-0-retry")
        done = store.plane.finish_attempt(
            run_id, expected_version=retried.subject.version, attempt_number=2, outcome="completed", cost={"wall_ms": 55},
            result=store.artifacts.put_json({"score": 3}, schema="demo.result/1"), idempotency_key="hill-0-done",
        )
        store.plane.finish_run(run_id, expected_version=done.subject.version, idempotency_key="hill-0-finish")
        store.graph.assert_relation("eval/1", "Evaluate", world.evaluate(), idempotency_key="eval-1")
        store.graph.sync()
        yield store, world, run_id


def test_a_restored_store_verifies_and_has_the_same_head_identity_and_history(populated, tmp_path):
    store, _, run_id = populated
    report = backup_store(store.root, tmp_path / "restored")
    assert report["verified"] is True and report["head"]["seq"] == store.ledger.head().seq
    assert report["head"]["event_hash"] == store.ledger.head().event_hash
    with ExperimentStore.open(tmp_path / "restored") as restored:
        assert restored.verify().ok
        assert restored.ledger.meta()["store_id"] == store.ledger.meta()["store_id"]
        assert restored.ledger.meta()["trust_profile"] == store.ledger.meta()["trust_profile"]
        assert restored.ledger.head() == store.ledger.head()
        assert [a.to_dict() for a in restored.plane.attempts(run_id)] == [a.to_dict() for a in store.plane.attempts(run_id)]
        assert restored.plane.campaign("camp") == store.plane.campaign("camp")
        # the projection is derived: it is rebuilt from the restored ledger and equals the source's
        assert restored.graph.snapshot().digest == store.graph.snapshot().digest


def test_a_restored_store_resumes_work_and_remembers_what_was_already_decided(populated, tmp_path):
    store, world, _ = populated
    backup_store(store.root, tmp_path / "restored")
    with ExperimentStore.open(tmp_path / "restored") as restored:
        spec = lambda n: restored.artifacts.put_json({"candidate": n}, schema="demo.candidate/1")  # noqa: E731
        replay = restored.plane.propose_run(spec(1), world.epoch_id, idempotency_key="hill-0", campaign_id="camp", iteration=0)
        assert replay.replayed and restored.ledger.head() == store.ledger.head()
        with pytest.raises(IdempotencyConflict):
            restored.plane.propose_run(spec(2), world.epoch_id, idempotency_key="hill-0", campaign_id="camp", iteration=0)
        second = restored.plane.propose_run(spec(3), world.epoch_id, idempotency_key="hill-1", campaign_id="camp", iteration=1)
        assert not second.replayed and restored.plane.campaign("camp")["next_iteration"] == 2
        assert restored.verify().ok
    # the copy is independent: its new run never reached the source
    assert store.verify().ok and store.plane.campaign("camp")["next_iteration"] == 1


def test_backup_refuses_a_destination_that_already_holds_something(populated, tmp_path):
    store, _, _ = populated
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("precious")
    with pytest.raises(LedgerError, match="not empty"):
        backup_store(store.root, occupied)
    assert (occupied / "keep.txt").read_text() == "precious"
    with pytest.raises(LedgerError, match="itself|inside"):
        backup_store(store.root, store.root / "inside")


def test_backup_into_an_existing_empty_directory_is_allowed(populated, tmp_path):
    store, _, _ = populated
    (tmp_path / "empty").mkdir()
    assert backup_store(store.root, tmp_path / "empty")["verified"] is True


def test_backup_of_a_store_with_a_corrupt_artifact_fails_and_leaves_nothing_behind(populated, tmp_path):
    store, world, _ = populated
    victim = store.artifacts.path_for(world.components["oracle"].digest)
    victim.write_bytes(victim.read_bytes()[:-1])
    with pytest.raises(LedgerIntegrityError, match="verification"):
        backup_store(store.root, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
    assert [p.name for p in tmp_path.iterdir() if "restored" in p.name] == []


def test_backup_of_a_tampered_ledger_fails_and_leaves_nothing_behind(populated, tmp_path):
    store, _, _ = populated
    path = store.ledger.path
    store.close()
    conn = sqlite3.connect(path)
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')
    conn.execute("UPDATE events SET recorded_at='2031-01-01T00:00:00.000000Z' WHERE seq=2")
    conn.commit()
    conn.close()
    with pytest.raises(LedgerIntegrityError):
        backup_store(path.parent, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
    assert [p.name for p in tmp_path.iterdir() if "restored" in p.name] == []


def test_backup_copies_unreferenced_artifacts_too_and_none_of_the_staging_area(populated, tmp_path):
    store, _, _ = populated
    stray = store.artifacts.put(b"scratch result nobody has committed yet", "application/octet-stream")
    (store.root / "artifacts" / "staging" / "half-written.tmp").write_bytes(b"partial")
    backup_store(store.root, tmp_path / "restored")
    with ExperimentStore.open(tmp_path / "restored") as restored:
        assert restored.artifacts.exists(stray)
        assert list(restored.artifacts.staging_files()) == []


def test_a_store_with_an_extended_relation_schema_backs_up_and_restores_when_given_that_schema(tmp_path):
    promote = RelationSpec(
        "Promote",
        (RoleSpec("candidate", "in", ("Package",)), RoleSpec("incumbent", "in", ("Package",), min=0), RoleSpec("result", "out", ("Package",))),
    )
    extended = GraphSchema.default().with_relation(promote)
    with ExperimentStore.init(tmp_path / "source", schema=extended) as store:
        for name in ("a", "b"):
            store.graph.declare_entity(f"pkg/{name}", "Package", idempotency_key=name)
        store.graph.assert_relation("promote/1", "Promote", [("in", "candidate", "pkg/a"), ("out", "result", "pkg/b")], idempotency_key="p")
        head = store.ledger.head()
    with pytest.raises(LedgerIntegrityError, match="Promote"):  # the default schema cannot replay it, and says why
        backup_store(tmp_path / "source", tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()
    report = backup_store(tmp_path / "source", tmp_path / "restored", schema=extended)
    assert report["verified"] is True and report["head"]["event_hash"] == head.event_hash
    with ExperimentStore.open(tmp_path / "restored", schema=extended) as restored:
        assert restored.verify().ok
        assert [r["relation_id"] for r in restored.graph.snapshot().relations if r["relation_kind"] == "Promote"] == ["promote/1"]


def test_a_missing_source_is_a_domain_error_not_a_traceback(tmp_path):
    with pytest.raises(LedgerError, match="no store"):
        backup_store(tmp_path / "nowhere", tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
