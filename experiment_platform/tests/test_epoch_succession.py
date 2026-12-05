"""Epoch succession: scientific change is a new immutable epoch, never an edit of the old one."""

from __future__ import annotations

import pytest

from cognitive_core.errors import (
    GuardViolation,
    IdempotencyConflict,
    IllegalTransition,
    InvalidPayload,
    SubjectNotFound,
    VersionConflict,
)
from cognitive_core.store import ExperimentStore
from world import advance_to_running, build_world, components, open_epoch, propose


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "s") as opened:
        yield opened


def changed(store, name="evaluator", tag="v2", base_tag="v1"):
    comps = components(store, base_tag)
    comps[name] = store.artifacts.put_json({"component": name, "tag": tag}, schema=f"demo.{name}/1")
    return comps


def succeed(store, epoch_id="epoch/lineage-a/1", comps=None, *, expected_version=1, key="succeed-1", **overrides):
    arguments = {"authorized_by": "tester", "reason": "The oracle tolerance was found to be wrong"}
    arguments.update(overrides)
    return store.plane.succeed_epoch(
        epoch_id, comps if comps is not None else changed(store), expected_version=expected_version, idempotency_key=key, **arguments
    )


def test_succession_opens_the_next_ordinal_and_supersedes_its_predecessor_in_one_event(store):
    old = open_epoch(store).subject.subject_id
    old_digest = store.plane.epoch(old).artifact.digest
    result = succeed(store)
    new, previous = store.plane.epoch("epoch/lineage-a/2"), store.plane.epoch(old)
    assert result.subject.subject_id == new.epoch_id
    assert (new.state, new.ordinal, new.version, new.lineage) == ("active", 2, 1, "lineage-a")
    assert new.predecessor == {"epoch_id": old, "digest": old_digest}
    assert (previous.state, previous.version, previous.artifact.digest) == ("superseded", 2, old_digest)
    assert previous.superseded_by == new.epoch_id and new.superseded_by is None
    document = store.artifacts.read_json(new.artifact)
    assert document["predecessor"] == {"epoch_id": old, "digest": old_digest} and document["ordinal"] == 2
    assert [e.epoch_id for e in store.plane.epochs() if e.state == "active"] == [new.epoch_id]
    assert store.verify().ok


def test_the_successor_changes_the_frozen_component_and_the_old_epoch_keeps_its_own(store):
    old = open_epoch(store).subject.subject_id
    before = store.plane.epoch(old).components
    succeed(store)
    new = store.plane.epoch("epoch/lineage-a/2")
    assert store.plane.epoch(old).components == before
    assert new.components["evaluator"].digest != before["evaluator"].digest
    assert {n: r.digest for n, r in new.components.items() if n != "evaluator"} == {
        n: r.digest for n, r in before.items() if n != "evaluator"
    }
    assert new.artifact.digest != store.plane.epoch(old).artifact.digest


@pytest.mark.parametrize("name", ["spec", "oracle", "evaluator", "generator", "decision_rule"])
def test_a_change_to_any_one_scientific_component_is_enough(store, name):
    open_epoch(store)
    assert succeed(store, comps=changed(store, name)).subject.state == "active"


def test_a_successor_must_actually_change_something(store):
    open_epoch(store)
    head = store.ledger.head()
    with pytest.raises(GuardViolation, match="at least one component"):
        succeed(store, comps=components(store, "v1"))
    assert store.ledger.head() == head
    assert store.plane.epoch("epoch/lineage-a/1").state == "active"


@pytest.mark.parametrize(
    "overrides",
    [{"reason": ""}, {"authorized_by": ""}],
)
def test_succession_records_who_authorized_it_and_why(store, overrides):
    open_epoch(store)
    head = store.ledger.head()
    with pytest.raises(InvalidPayload):
        succeed(store, **overrides)
    assert store.ledger.head() == head


def test_succession_is_compare_and_set_on_the_predecessor(store):
    open_epoch(store)
    head = store.ledger.head()
    with pytest.raises(VersionConflict):
        succeed(store, expected_version=7)
    with pytest.raises(SubjectNotFound):
        succeed(store, "epoch/lineage-z/1")
    assert store.ledger.head() == head
    succeed(store)
    with pytest.raises(IllegalTransition):
        succeed(store, comps=changed(store, tag="v3"), expected_version=2, key="again")
    with pytest.raises(VersionConflict):
        succeed(store, comps=changed(store, tag="v3"), expected_version=1, key="stale")
    assert [e.ordinal for e in store.plane.epochs()] == [1, 2]


def test_a_lineage_chain_has_exactly_one_active_epoch_and_other_lineages_are_independent(store):
    open_epoch(store)
    open_epoch(store, lineage="lineage-b", key="epoch-b")
    succeed(store)
    succeed(store, "epoch/lineage-a/2", changed(store, "oracle", "v3"), expected_version=1, key="succeed-2")
    states = {e.epoch_id: e.state for e in store.plane.epochs()}
    assert states == {
        "epoch/lineage-a/1": "superseded", "epoch/lineage-a/2": "superseded", "epoch/lineage-a/3": "active",
        "epoch/lineage-b/1": "active",
    }
    assert store.plane.epoch("epoch/lineage-a/3").predecessor["epoch_id"] == "epoch/lineage-a/2"
    with pytest.raises(GuardViolation, match="already"):
        open_epoch(store, key="restart-a")
    assert store.verify().ok


def test_succession_commands_are_idempotent(store):
    open_epoch(store)
    comps = changed(store)
    first = succeed(store, comps=comps)
    again = succeed(store, comps=comps)
    assert again.replayed and again.event.event_id == first.event.event_id
    assert len(store.plane.epochs()) == 2
    with pytest.raises(IdempotencyConflict):
        succeed(store, comps=comps, reason="A different story")


def test_a_superseded_epoch_takes_no_new_runs_but_old_runs_keep_their_digest_and_finish(store):
    old = open_epoch(store).subject.subject_id
    old_digest = store.plane.epoch(old).artifact.digest
    in_flight = propose(store, old, key="before", n=1).run_id
    advance_to_running(store, in_flight, "before")
    succeed(store)
    head = store.ledger.head()
    with pytest.raises(IllegalTransition):
        propose(store, old, key="late", n=2)
    assert store.ledger.head() == head
    fresh = propose(store, "epoch/lineage-a/2", key="after", n=1).run_id
    assert store.plane.run(fresh).epoch_digest == store.plane.epoch("epoch/lineage-a/2").artifact.digest
    finished = store.plane.finish_attempt(
        in_flight, expected_version=3, attempt_number=1, outcome="completed", cost={"wall_ms": 5}, idempotency_key="before-done"
    )
    store.plane.finish_run(in_flight, expected_version=finished.subject.version, idempotency_key="before-finish")
    run = store.plane.run(in_flight)
    assert (run.epoch_id, run.epoch_digest, run.state) == (old, old_digest, "completed")
    assert store.plane.run(fresh).epoch_digest != old_digest
    assert store.verify().ok


def test_results_stay_bound_to_the_epoch_and_evaluator_they_were_produced_under(store):
    world = build_world(store)
    g = store.graph
    g.assert_relation("eval/1", "Evaluate", world.evaluate(), idempotency_key="eval-1")
    new_components = changed(store)
    succeed(store, comps=new_components)
    new_epoch = "epoch/lineage-a/2"
    with pytest.raises(GuardViolation, match="frozen"):
        g.assert_relation("eval/stale", "Evaluate", world.evaluate(evaluator_epoch=new_epoch), idempotency_key="eval-stale")
    g.declare_entity("evaluator/2", "Evaluator", artifact=new_components["evaluator"], idempotency_key="ev2")
    g.declare_entity("out/2", "Output", idempotency_key="out2")
    g.assert_relation("eval/2", "Evaluate", world.evaluate(evaluator="evaluator/2", evaluator_epoch=new_epoch, output="out/2"), idempotency_key="eval-2")
    old = {r["relation_id"] for r in g.find_relations("Evaluate", bindings={"evaluator_epoch": world.epoch_id})}
    new = {r["relation_id"] for r in g.find_relations("Evaluate", bindings={"evaluator_epoch": new_epoch})}
    assert (old, new) == ({"eval/1"}, {"eval/2"})
    assert g.entity("evaluator/1")["artifact"]["digest"] != g.entity("evaluator/2")["artifact"]["digest"]


def test_the_graph_records_succession_as_a_relation_visible_as_of_its_event(store):
    open_epoch(store)
    before = store.ledger.head().seq
    result = succeed(store)
    g = store.graph
    bound = {"predecessor": "epoch/lineage-a/1", "successor": "epoch/lineage-a/2"}
    assert [r["relation_id"] for r in g.find_relations("Succession", bindings=bound)] == ["lifecycle/succession/epoch/lineage-a/2"]
    assert g.find_relations("Succession", bindings=bound, as_of=before) == []
    assert g.find_relations("Succession", bindings=bound, as_of=result.event.seq) != []
    assert "epoch/lineage-a/1" in g.provenance("epoch/lineage-a/2", direction="up").entities
    assert "epoch/lineage-a/2" in g.provenance("epoch/lineage-a/1", direction="down").entities
    run = propose(store, "epoch/lineage-a/2").run_id
    assert {"epoch/lineage-a/2", "epoch/lineage-a/1"} <= set(g.provenance(f"run/{run}", direction="up").entities)


def test_dropping_and_replaying_the_projection_reproduces_succession_exactly(store):
    open_epoch(store)
    succeed(store)
    succeed(store, "epoch/lineage-a/2", changed(store, "oracle", "v3"), expected_version=1, key="succeed-2")
    g = store.graph
    first = g.snapshot()
    status = g.status()
    g.drop()
    g.rebuild()
    assert g.status() == status
    assert g.snapshot().digest == first.digest and g.snapshot().to_dict() == first.to_dict()


def _forged(store, **changes):
    """A syntactically valid successor of epoch 2 that skips the control plane's own checks."""
    open_epoch(store)
    two = succeed(store).subject
    other = store.artifacts.put_json({"component": "spec", "tag": "forged"}, schema="demo.spec/1")
    view = store.plane.epoch(two.subject_id)
    forged = {
        "epoch_id": "epoch/lineage-a/3", "lineage": "lineage-a", "ordinal": 3, "artifact": view.artifact.to_dict(),
        "components": {**{n: r.to_dict() for n, r in view.components.items()}, "spec": other.to_dict()},
        "predecessor": {"epoch_id": view.epoch_id, "digest": view.artifact.digest},
        "expected_version": view.version, "authorized_by": "forger", "reason": "forged",
    }
    forged.update(changes)
    return forged


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"predecessor": {"epoch_id": "epoch/lineage-a/2", "digest": "0" * 64}}, "digest"),
        ({"predecessor": {"epoch_id": "epoch/lineage-a/1", "digest": "0" * 64}}, "predecessor"),
        ({"ordinal": 4, "epoch_id": "epoch/lineage-a/4"}, "ordinal"),
        ({"epoch_id": "epoch/lineage-a/9"}, "epoch_id"),
        ({"lineage": "lineage-b", "epoch_id": "epoch/lineage-b/3"}, "lineage"),
    ],
)
def test_the_ledger_guard_rejects_a_forged_successor_whatever_the_caller_claims(store, changes, expected):
    forged = _forged(store, **changes)
    head = store.ledger.head()
    with pytest.raises(GuardViolation, match=expected):
        store.ledger.append("EpochSucceeded", forged, command_key="forged")
    assert store.ledger.head() == head
    assert store.plane.epoch("epoch/lineage-a/2").state == "active"


@pytest.mark.parametrize("key", ["components", "predecessor", "artifact"])
def test_a_successor_payload_cannot_drop_what_it_must_bind(store, key):
    forged = _forged(store)
    del forged[key]
    with pytest.raises(InvalidPayload, match="exactly the keys"):
        store.ledger.append("EpochSucceeded", forged, command_key="forged")


def test_a_successor_whose_document_disagrees_with_the_ledger_fails_the_store_audit(store):
    forged = _forged(store)
    store.ledger.append("EpochSucceeded", forged, command_key="forged")
    report = store.verify()
    assert not report.ok and "epoch_document" in {p.code for p in report.artifact_problems}
