"""The graph projection: a rebuildable, watermarked view of a committed ledger prefix."""

from __future__ import annotations

import shutil
import sqlite3

import pytest

from cognitive_core.errors import InvalidQuery, ProjectionDivergence
from cognitive_core.projection import artifact_entity_id
from cognitive_core.store import ExperimentStore
from world import advance_to_running, build_world, open_epoch, propose, spec_ref


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "s") as opened:
        yield opened


def evaluate(store, world, relation_id="eval/1", **overrides):
    return store.graph.assert_relation(relation_id, "Evaluate", world.evaluate(**overrides), idempotency_key=f"key-{relation_id}")


def ids(rows, key):
    return sorted(row[key] for row in rows)


def derive(store, relation_id, parents, children):
    incidences = [("in", "parent", p) for p in parents] + [("out", "child", c) for c in children]
    return store.graph.assert_relation(relation_id, "Derive", incidences, idempotency_key=f"key-{relation_id}")


def declare_datasets(store, *names):
    for name in names:
        store.graph.declare_entity(f"d/{name}", "Dataset", idempotency_key=f"ds-{name}")


# --- the ledger, not the projection, is authoritative ----------------------------------------------


def test_commands_read_authoritative_state_even_when_the_projection_is_stale_or_dropped(store):
    world = build_world(store)
    g = store.graph
    g.snapshot()
    g.declare_entity("dataset/late", "Dataset", artifact=store.artifacts.put_json({"late": 1}, schema="demo.dataset/1"), idempotency_key="late")
    status = g.status()
    assert status.lag == 1 and status.head_seq == status.watermark_seq + 1
    stale = g.snapshot(sync=False)
    assert "dataset/late" not in ids(stale.entities, "entity_id") and stale.as_of == status.watermark_seq
    g.drop()
    assert (g.status().watermark_seq, g.status().lag) == (0, store.ledger.head().seq)
    evaluate(store, world, dataset="dataset/late")
    g.rebuild()
    assert [r["relation_id"] for r in g.find_relations("Evaluate", bindings={"dataset": "dataset/late"})] == ["eval/1"]


def test_dropping_and_replaying_the_projection_reproduces_the_identical_snapshot(store):
    world = build_world(store)
    g = store.graph
    declare_datasets(store, "a", "b")
    first = derive(store, "derive/1", ["d/a"], ["d/b"])
    evaluate(store, world)
    g.retract(first.event.event_id, reason="wrong parent", authority="reviewer", idempotency_key="r")
    propose(store, world.epoch_id)
    views = (
        lambda: g.snapshot(),
        lambda: g.snapshot(view="corrected", include_superseded=True),
        lambda: g.snapshot(as_of=first.event.seq),
    )
    before = [view() for view in views]
    status = g.status()
    g.drop()
    g.rebuild()
    assert g.status() == status
    for view, snap in zip(views, before):
        again = view()
        assert again.digest == snap.digest and again.to_dict() == snap.to_dict()


def test_incremental_catch_up_equals_a_full_rebuild(store):
    world = build_world(store)
    g = store.graph
    g.snapshot()
    declare_datasets(store, "a", "b")
    derive(store, "derive/1", ["d/a"], ["d/b"])
    evaluate(store, world)
    run = propose(store, world.epoch_id).run_id
    advance_to_running(store, run, "r")
    incremental = g.snapshot()
    g.rebuild()
    assert g.snapshot().digest == incremental.digest
    assert g.verify().ok


def test_the_projection_file_is_disposable_across_sessions(tmp_path):
    root = tmp_path / "s"
    with ExperimentStore.init(root) as store:
        world = build_world(store)
        evaluate(store, world)
        digest = store.graph.snapshot().digest
    (root / "graph.sqlite3").unlink()
    with ExperimentStore.open(root) as reopened:
        assert reopened.graph.snapshot().digest == digest
        assert reopened.verify().ok


@pytest.mark.parametrize("same_store_id", [False, True])
def test_a_projection_built_from_a_different_history_is_refused_until_rebuilt(tmp_path, same_store_id):
    with ExperimentStore.init(tmp_path / "a", store_id="store-a") as a:
        build_world(a)
        a.graph.snapshot()
    with ExperimentStore.init(tmp_path / "b", store_id="store-a" if same_store_id else "store-b") as b:
        build_world(b, tag="other")
        b.graph.snapshot()
    shutil.copyfile(tmp_path / "b" / "graph.sqlite3", tmp_path / "a" / "graph.sqlite3")
    with ExperimentStore.open(tmp_path / "a") as a:
        with pytest.raises(ProjectionDivergence):
            a.graph.snapshot()
        a.graph.rebuild()
        assert a.graph.verify().ok


def test_graph_verify_detects_a_tampered_projection_row(store):
    world = build_world(store)
    evaluate(store, world)
    g = store.graph
    assert g.verify().ok
    connection = sqlite3.connect(g.path)
    with connection:
        connection.execute("UPDATE g_entity SET entity_kind = 'Tampered' WHERE entity_id = ?", (world.dataset,))
    connection.close()
    report = g.verify()
    assert not report.ok and report.problems
    g.rebuild()
    assert g.verify().ok


def test_status_reports_the_projector_version_and_watermark_explicitly(store):
    build_world(store)
    g = store.graph
    assert g.status().watermark_seq == 0
    snap = g.snapshot()
    status = g.status()
    head = store.ledger.head()
    assert (status.watermark_seq, status.watermark_hash, status.lag) == (head.seq, head.event_hash, 0)
    assert status.projector_version.startswith("graph-projector/") and snap.projector_version == status.projector_version
    assert snap.watermark_seq == head.seq == snap.as_of


# --- as-of and supersession --------------------------------------------------------------------------


def test_as_of_distinguishes_what_was_believed_then_from_what_is_known_now(store):
    g = store.graph
    declare_datasets(store, "raw", "mid", "alt")
    first = derive(store, "derive/1", ["d/raw"], ["d/mid"])
    retraction = g.retract(first.event.event_id, reason="wrong parent", authority="reviewer", idempotency_key="x1")
    second = g.assert_relation(
        "derive/2", "Derive", [("in", "parent", "d/alt"), ("out", "child", "d/mid")], caused_by=[retraction.event.event_id], idempotency_key="r2"
    )
    s1, s2, s3 = first.event.seq, retraction.event.seq, second.event.seq
    assert second.event.caused_by == (retraction.event.event_id,)
    relations = lambda snap: ids(snap.relations, "relation_id")  # noqa: E731
    assert relations(g.snapshot(as_of=s1)) == ["derive/1"]
    assert relations(g.snapshot(as_of=s1, view="corrected")) == []
    corrected = g.snapshot(as_of=s1, view="corrected", include_superseded=True)
    assert relations(corrected) == ["derive/1"]
    assert corrected.superseded == (
        {"target_event_id": first.event.event_id, "by_seq": s2, "by_event_id": retraction.event.event_id,
         "reason": "wrong parent", "authority": "reviewer"},
    )
    assert g.snapshot(as_of=s1).superseded == ()
    assert relations(g.snapshot(as_of=s2)) == []
    assert relations(g.snapshot(as_of=s3)) == ["derive/2"] and g.snapshot().as_of == s3
    assert relations(g.snapshot(include_superseded=True)) == ["derive/1", "derive/2"]
    assert len({g.snapshot(as_of=s1).digest, g.snapshot(as_of=s1, view="corrected").digest, g.snapshot().digest}) == 3
    with pytest.raises(InvalidQuery, match="as_of"):
        g.snapshot(as_of=s3 + 1)
    with pytest.raises(InvalidQuery, match="view"):
        g.snapshot(view="whenever")


# --- provenance and role-based joins -----------------------------------------------------------------


def test_provenance_walks_derivations_up_and_down_and_terminates_on_cycles(store):
    g = store.graph
    declare_datasets(store, "a", "b", "c")
    derive(store, "derive/1", ["d/a"], ["d/b"])
    mid = derive(store, "derive/2", ["d/b"], ["d/c"])
    up = g.provenance("d/c", direction="up")
    assert (up.root, up.direction, up.entities, up.relations) == ("d/c", "up", {"d/b": 1, "d/a": 2}, ("derive/1", "derive/2"))
    assert g.provenance("d/a", direction="down").entities == {"d/b": 1, "d/c": 2}
    assert g.provenance("d/c", direction="up", as_of=mid.event.seq - 1).entities == {}
    derive(store, "derive/3", ["d/c"], ["d/a"])
    assert g.provenance("d/a", direction="down").entities == {"d/b": 1, "d/c": 2}
    assert g.provenance("d/a", direction="up").entities == {"d/c": 1, "d/b": 2}
    g.retract(mid.event.event_id, reason="bad link", authority="reviewer", idempotency_key="x")
    assert g.provenance("d/c", direction="up").entities == {}
    assert g.provenance("d/c", direction="up", include_superseded=True).entities == {"d/b": 1, "d/a": 2}
    with pytest.raises(InvalidQuery, match="direction"):
        g.provenance("d/c", direction="sideways")


def test_provenance_of_an_evaluated_output_reaches_every_bound_input(store):
    world = build_world(store)
    evaluate(store, world)
    up = store.graph.provenance(world.output, direction="up")
    assert up.entities == {
        world.package: 1, world.evaluator: 1, world.epoch_id: 1, world.dataset: 1, world.lever_snapshot: 1, world.environment: 1,
    }
    assert up.relations == ("eval/1",)
    assert store.graph.provenance(world.dataset, direction="down").entities == {world.output: 1}


def test_every_incidence_in_a_snapshot_names_an_entity_in_that_snapshot(store):
    world = build_world(store)
    declare_datasets(store, "a", "b")
    evaluate(store, world)
    derive(store, "derive/1", ["d/a", "d/a"], ["d/b"])
    store.graph.make_assertion("assert/1", "eval/1", "disputed", value={"why": "demo"}, idempotency_key="a1")

    def dangling():
        snapshot = store.graph.snapshot()
        known = {e["entity_id"] for e in snapshot.entities}
        return sorted({i["entity_id"] for r in snapshot.relations for i in r["incidences"]} - known)

    assert dangling() == []
    store.graph.drop()
    store.graph.rebuild()
    assert dangling() == []


def test_specs_with_the_same_bytes_but_a_different_schema_are_distinct_artifact_identities(store):
    epoch_id = open_epoch(store).subject.subject_id
    one = store.artifacts.put_json({"candidate": 1}, schema="demo.candidate/1")
    two = store.artifacts.put_json({"candidate": 1}, schema="demo.candidate/2")
    assert one.digest == two.digest and one != two
    runs = {
        "one": store.plane.propose_run(one, epoch_id, idempotency_key="p1").run_id,
        "two": store.plane.propose_run(two, epoch_id, idempotency_key="p2").run_id,
    }
    g = store.graph

    def bound_spec(run_id):
        (relation,) = g.find_relations("Instantiate", bindings={"run": f"run/{run_id}"})
        (spec_entity,) = [i["entity_id"] for i in relation["incidences"] if i["role"] == "spec"]
        return g.entity(spec_entity)

    first, second = bound_spec(runs["one"]), bound_spec(runs["two"])
    assert first["entity_id"] != second["entity_id"]
    assert first["artifact"] == one.to_dict() and second["artifact"] == two.to_dict()
    before = g.snapshot().digest
    g.drop()
    g.rebuild()
    assert g.snapshot().digest == before and bound_spec(runs["two"])["artifact"] == two.to_dict()


# --- lifecycle events project runs, attempts, costs and duplicate specs ---------------------------------


def test_lifecycle_events_project_runs_attempts_costs_and_independent_duplicate_spec_runs(tmp_path):
    root = tmp_path / "s"
    with ExperimentStore.init(root) as store:
        plane, g = store.plane, store.graph
        epoch_id = open_epoch(store).subject.subject_id
        spec = spec_ref(store, 1)
        first = plane.propose_run(spec, epoch_id, idempotency_key="p1", campaign_id="c", iteration=0).run_id
        second = plane.propose_run(spec, epoch_id, idempotency_key="p2", campaign_id="c", iteration=1).run_id
        assert first != second
        advance_to_running(store, first, "a")
        plane.finish_attempt(first, expected_version=3, attempt_number=1, outcome="failed", cost={"wall_ms": 100},
                             failure={"code": "flaky", "message": "evaluator crashed"}, idempotency_key="a-f1")
        plane.start_attempt(first, expected_version=4, retry_reason="flaky evaluator", idempotency_key="a-s2")
        result = store.artifacts.put_json({"score": "10"}, schema="demo.result/1")
        plane.finish_attempt(first, expected_version=5, attempt_number=2, outcome="completed", cost={"wall_ms": 200},
                             result=result, idempotency_key="a-f2")
        finished = plane.finish_run(first, expected_version=6, idempotency_key="a-fin")
        plane.cancel_run(second, expected_version=1, reason="superseded by a later iteration", idempotency_key="b-cancel")

        entities = {e["entity_id"]: e for e in g.snapshot().entities}
        spec_entity = artifact_entity_id(spec)
        assert entities[spec_entity]["entity_kind"] == "Artifact"
        assert entities[f"run/{first}"]["attributes"]["campaign_id"] == "c" and entities[f"run/{second}"]["attributes"]["iteration"] == 1
        assert entities[f"attempt/{first}/2"]["attributes"] == {"run_id": first, "epoch_id": epoch_id, "number": 2}
        instantiations = g.find_relations("Instantiate", bindings={"spec": spec_entity})
        assert ids(instantiations, "relation_id") == sorted([f"lifecycle/instantiate/{first}", f"lifecycle/instantiate/{second}"])
        for relation in instantiations:
            roles = {(i["direction"], i["role"]): i["entity_id"] for i in relation["incidences"]}
            assert roles[("in", "epoch")] == epoch_id and roles[("in", "spec")] == spec_entity
        attempted = g.find_relations("Attempted", bindings={"run": f"run/{first}"})
        assert sorted(i["entity_id"] for r in attempted for i in r["incidences"] if i["role"] == "attempt") == [
            f"attempt/{first}/1", f"attempt/{first}/2",
        ]
        outcomes = {a["subject_id"]: a for a in g.assertions(predicate="outcome")}
        one, two = outcomes[f"attempt/{first}/1"], outcomes[f"attempt/{first}/2"]
        assert one["status"] == "observed" and one["evidence"] is None
        assert one["value"] == {"attempt_number": 1, "outcome": "failed", "cost": {"wall_ms": 100},
                                "failure": {"code": "flaky", "message": "evaluator crashed"}}
        assert two["evidence"] == result.to_dict() and two["value"]["cost"] == {"wall_ms": 200} and two["value"]["failure"] is None
        assert [a["value"] for a in g.assertions(subject_id=f"run/{first}", predicate="final_state")] == [
            {"state": "completed", "attempts": 2}
        ]
        assert [a["value"] for a in g.assertions(subject_id=f"run/{second}", predicate="cancelled")] == [
            {"reason": "superseded by a later iteration"}
        ]
        assert g.provenance(f"run/{first}", direction="up").entities == {epoch_id: 1, spec_entity: 1}
        assert g.provenance(spec_entity, direction="down").entities == {f"run/{first}": 1, f"run/{second}": 1}

        invalidation = plane.invalidate_run(first, expected_version=7, reason="evaluator bug", authority="reviewer", idempotency_key="a-inv")
        final = lambda **q: g.assertions(subject_id=f"run/{first}", predicate="final_state", **q)  # noqa: E731
        invalid = lambda **q: g.assertions(subject_id=f"run/{first}", predicate="invalidated", **q)  # noqa: E731
        assert final() == [] and [a["value"] for a in invalid()] == [{"reason": "evaluator bug", "authority": "reviewer"}]
        assert len(final(include_superseded=True)) == 1
        assert len(final(as_of=finished.event.seq)) == 1 and invalid(as_of=finished.event.seq) == []
        assert final(as_of=finished.event.seq, view="corrected") == []
        assert len(final(as_of=finished.event.seq, view="corrected", include_superseded=True)) == 1
        assert [a["event_seq"] for a in invalid()] == [invalidation.event.seq]
        digest = g.snapshot().digest
    with ExperimentStore.open(root) as reopened:
        assert reopened.graph.snapshot().digest == digest
        assert reopened.graph.verify().ok and reopened.verify().ok
