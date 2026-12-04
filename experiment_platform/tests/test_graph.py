"""Graph commands: typed entities, role-validated relations and assertions, checked against ledger state."""

from __future__ import annotations

import pytest

from cognitive_core import canonical
from cognitive_core.artifacts import ArtifactNotFound, ArtifactRef
from cognitive_core.errors import GuardViolation, IdempotencyConflict, InvalidPayload, LedgerError, SchemaViolation
from cognitive_core.graph_schema import GraphSchema, RelationSpec, RoleSpec
from cognitive_core.store import ExperimentStore
from world import advance_to_running, build_world, open_epoch, propose


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "s") as opened:
        yield opened


def evaluate(store, world, relation_id="eval/1", *, drop=(), extra=(), **overrides):
    incidences = [i for i in world.evaluate(**overrides) if i[1] not in drop] + list(extra)
    return store.graph.assert_relation(relation_id, "Evaluate", incidences, idempotency_key=f"key-{relation_id}")


def shape(relation):
    return [(i["direction"], i["role"], i["ordinal"], i["entity_id"]) for i in relation["incidences"]]


# --- entities -------------------------------------------------------------------------------------


def test_entities_are_immutable_and_artifact_backed_ones_must_exist(store):
    g = store.graph
    ref = store.artifacts.put_json({"x": 1}, schema="demo.thing/1")
    first = g.declare_entity("thing/1", "Thing", artifact=ref, attributes={"label": "a"}, idempotency_key="k1")
    assert (first.event.kind, first.event.stream_id) == ("EntityDeclared", "entity/thing/1")
    with pytest.raises(GuardViolation, match="already"):
        g.declare_entity("thing/1", "Thing", artifact=ref, attributes={"label": "b"}, idempotency_key="k2")
    absent = ArtifactRef(digest="0" * 64, length=3, media_type="application/json", schema=None)
    head = store.ledger.head()
    with pytest.raises(ArtifactNotFound):
        g.declare_entity("thing/2", "Thing", artifact=absent, idempotency_key="k3")
    assert store.ledger.head() == head
    assert g.entity("thing/1")["artifact"] == ref.to_dict() and g.entity("thing/1")["attributes"] == {"label": "a"}


def test_entity_commands_are_idempotent_and_reject_changed_content_under_the_same_key(store):
    g = store.graph
    first = g.declare_entity("thing/1", "Thing", attributes={"n": 1}, idempotency_key="same")
    again = g.declare_entity("thing/1", "Thing", attributes={"n": 1}, idempotency_key="same")
    assert again.replayed and again.event.event_id == first.event.event_id
    with pytest.raises(IdempotencyConflict):
        g.declare_entity("thing/1", "Thing", attributes={"n": 2}, idempotency_key="same")


@pytest.mark.parametrize("reserved", ["lifecycle/x", "artifact/abc"])
def test_ids_in_the_projector_namespaces_are_reserved(store, reserved):
    with pytest.raises(SchemaViolation, match="reserved"):
        store.graph.declare_entity(reserved, "Thing", idempotency_key="k")
    with pytest.raises(SchemaViolation, match="reserved"):
        store.graph.assert_relation(reserved, "Derive", [("in", "parent", "a"), ("out", "child", "b")], idempotency_key="k2")


def test_the_null_lever_snapshot_is_a_real_digested_artifact_and_idempotent(store):
    g = store.graph
    entity_id, ref = g.ensure_null_lever_snapshot()
    document = {"schema": "cognitive_core.lever_snapshot", "version": 1, "kind": "null", "levers": {}}
    assert entity_id == "lever_snapshot/null"
    assert store.artifacts.read_json(ref, schema="cognitive_core.lever_snapshot/1") == document
    encoded = canonical.encode(document)
    assert (ref.digest, ref.length) == (canonical.sha256_hex(encoded), len(encoded))
    head = store.ledger.head()
    assert g.ensure_null_lever_snapshot() == (entity_id, ref)
    assert store.ledger.head() == head
    assert (g.entity(entity_id)["entity_kind"], g.entity(entity_id)["artifact"]) == ("LeverSnapshot", ref.to_dict())


# --- Evaluate binds everything the evaluator epoch needs ---------------------------------------------


def test_evaluate_binds_package_evaluator_epoch_dataset_lever_snapshot_environment_and_outputs(store):
    world = build_world(store)
    result = evaluate(store, world)
    assert (result.event.kind, result.event.stream_id) == ("RelationAsserted", "relation/eval/1")
    relation = store.graph.relation("eval/1")
    assert relation["relation_kind"] == "Evaluate"
    assert shape(relation) == [(d, r, 0, e) for d, r, e in world.evaluate()]
    assert {r for _, r, *_ in shape(relation)} == {
        "package", "evaluator", "evaluator_epoch", "dataset", "lever_snapshot", "environment", "output",
    }
    found = store.graph.find_relations("Evaluate", bindings={"evaluator_epoch": world.epoch_id, "lever_snapshot": "lever_snapshot/null"})
    assert [r["relation_id"] for r in found] == ["eval/1"]
    assert store.graph.find_relations("Evaluate", bindings={"package": world.epoch_id}) == []


@pytest.mark.parametrize(
    "role", ["package", "evaluator", "evaluator_epoch", "dataset", "lever_snapshot", "environment", "output"]
)
def test_evaluate_rejects_a_missing_required_binding(store, role):
    world = build_world(store)
    head = store.ledger.head()
    with pytest.raises(SchemaViolation, match=role):
        evaluate(store, world, drop=(role,))
    assert store.ledger.head() == head


def test_evaluate_rejects_unknown_roles_wrong_directions_cardinality_kinds_and_unknown_entities(store):
    world = build_world(store)
    g = store.graph
    g.declare_entity("dataset/2", "Dataset", artifact=store.artifacts.put_json({"d": 2}, schema="demo.dataset/1"), idempotency_key="d2")
    head = store.ledger.head()
    with pytest.raises(SchemaViolation, match="bonus"):
        evaluate(store, world, extra=[("in", "bonus", world.package)])
    with pytest.raises(SchemaViolation, match="package"):
        evaluate(store, world, drop=("package",), extra=[("out", "package", world.package)])
    with pytest.raises(SchemaViolation, match="dataset"):
        evaluate(store, world, extra=[("in", "dataset", "dataset/2")])
    with pytest.raises(SchemaViolation, match="Evaluator"):
        evaluate(store, world, evaluator=world.dataset)
    with pytest.raises(SchemaViolation, match="not declared"):
        evaluate(store, world, dataset="dataset/never-declared")
    with pytest.raises(SchemaViolation, match="direction"):
        g.assert_relation("eval/x", "Evaluate", world.evaluate()[:-1] + [("sideways", "output", world.output)], idempotency_key="x")
    with pytest.raises(SchemaViolation, match="relation kind"):
        g.assert_relation("eval/y", "Teleport", world.evaluate(), idempotency_key="y")
    assert store.ledger.head() == head


def test_evaluate_requires_artifact_backed_bindings_and_an_evaluator_matching_the_epoch(store):
    world = build_world(store)
    g = store.graph
    g.declare_entity("lever_snapshot/bare", "LeverSnapshot", idempotency_key="bare")
    with pytest.raises(SchemaViolation, match="artifact"):
        evaluate(store, world, lever_snapshot="lever_snapshot/bare")
    other = store.artifacts.put_json({"component": "evaluator", "tag": "rewritten"}, schema="demo.evaluator/1")
    g.declare_entity("evaluator/other", "Evaluator", artifact=other, idempotency_key="other")
    with pytest.raises(GuardViolation, match="evaluator"):
        evaluate(store, world, evaluator="evaluator/other")
    assert store.graph.relation("eval/1") is None


def test_evaluate_requires_the_epochs_full_evaluator_reference_not_just_its_bytes(store):
    world = build_world(store)
    frozen = world.components["evaluator"]
    # Same bytes, different declared schema: a different artifact identity under the length/media/schema contract.
    relabelled = store.artifacts.put_json({"component": "evaluator", "tag": "v1"}, schema="demo.evaluator/2")
    assert relabelled.digest == frozen.digest and relabelled != frozen
    store.graph.declare_entity("evaluator/relabelled", "Evaluator", artifact=relabelled, idempotency_key="relabelled")
    with pytest.raises(GuardViolation, match="evaluator"):
        evaluate(store, world, evaluator="evaluator/relabelled")
    assert store.graph.relation("eval/1") is None
    evaluate(store, world)


def test_relation_ids_are_unique_and_identical_evaluations_are_kept_as_distinct_relations(store):
    world = build_world(store)
    g = store.graph
    g.declare_entity("out/2", "Output", idempotency_key="o2")
    evaluate(store, world, "eval/1")
    with pytest.raises(GuardViolation, match="already"):
        g.assert_relation("eval/1", "Evaluate", world.evaluate(), idempotency_key="other-key")
    evaluate(store, world, "eval/2", output="out/2")
    found = g.find_relations("Evaluate", bindings={"dataset": world.dataset, "evaluator_epoch": world.epoch_id})
    assert sorted(r["relation_id"] for r in found) == ["eval/1", "eval/2"]


def test_evaluate_may_bind_an_attempt_of_the_same_epoch_only(store):
    world = build_world(store)
    other_epoch = open_epoch(store, lineage="lineage-b", key="epoch-b").subject.subject_id
    mine = propose(store, world.epoch_id, key="run-mine").run_id
    advance_to_running(store, mine, "mine")
    theirs = propose(store, other_epoch, key="run-theirs").run_id
    advance_to_running(store, theirs, "theirs")
    evaluate(store, world, "eval/ok", extra=[("in", "attempt", f"attempt/{mine}/1")])
    assert ("in", "attempt", 0, f"attempt/{mine}/1") in shape(store.graph.relation("eval/ok"))
    with pytest.raises(GuardViolation, match="epoch"):
        evaluate(store, world, "eval/bad", extra=[("in", "attempt", f"attempt/{theirs}/1")])
    with pytest.raises(SchemaViolation, match="Attempt"):
        evaluate(store, world, "eval/wrong", extra=[("in", "attempt", world.package)])


# --- duplicate roles and shared artifacts keep their multiplicity -------------------------------------


def test_a_relation_may_bind_the_same_entity_twice_in_one_role_and_both_incidences_survive(store):
    g = store.graph
    for name in ("a", "c"):
        g.declare_entity(f"d/{name}", "Dataset", idempotency_key=name)
    g.assert_relation(
        "derive/1", "Derive", [("in", "parent", "d/a"), ("in", "parent", "d/a"), ("out", "child", "d/c")], idempotency_key="r"
    )
    assert shape(g.relation("derive/1")) == [("in", "parent", 0, "d/a"), ("in", "parent", 1, "d/a"), ("out", "child", 0, "d/c")]
    with pytest.raises(SchemaViolation, match="parent"):
        g.assert_relation("derive/2", "Derive", [("out", "child", "d/c")], idempotency_key="r2")


@pytest.mark.parametrize("record", ["relation", "assertion"])
def test_relations_and_assertions_are_not_entities_and_cannot_be_bound_as_incidences(store, record):
    world = build_world(store)
    g = store.graph
    for name in ("a", "c"):
        g.declare_entity(f"d/{name}", "Dataset", idempotency_key=name)
    evaluate(store, world)
    g.make_assertion("assert/1", world.package, "reviewed_by", value={"who": "tester"}, idempotency_key="a1")
    target = {"relation": "eval/1", "assertion": "assert/1"}[record]
    head = store.ledger.head()
    with pytest.raises(SchemaViolation, match="cannot be bound"):
        g.assert_relation("derive/1", "Derive", [("in", "parent", target), ("out", "child", "d/c")], idempotency_key="r1")
    with pytest.raises(SchemaViolation, match="cannot be bound"):
        g.assert_relation("derive/2", "Derive", [("in", "parent", "d/a"), ("out", "child", target)], idempotency_key="r2")
    assert store.ledger.head() == head
    # An assertion may still be *about* a relation: it is annotation, held by id, not an incidence.
    g.make_assertion("assert/2", target, "disputed", value={"why": "demo"}, idempotency_key="a2")
    assert [a["subject_id"] for a in g.assertions(predicate="disputed")] == [target]


def test_two_entities_may_share_one_artifact_digest_without_being_merged(store):
    g = store.graph
    ref = store.artifacts.put_json({"same": "bytes"}, schema="demo.thing/1")
    g.declare_entity("thing/a", "Thing", artifact=ref, idempotency_key="a")
    g.declare_entity("thing/b", "Thing", artifact=ref, idempotency_key="b")
    sharing = [e["entity_id"] for e in g.snapshot().entities if (e["artifact"] or {}).get("digest") == ref.digest]
    assert sorted(sharing) == ["thing/a", "thing/b"]


# --- assertions and the extension point --------------------------------------------------------------


def test_assertions_carry_a_status_and_exactly_one_of_object_entity_or_value(store):
    world = build_world(store)
    g = store.graph
    evidence = store.artifacts.put_json({"note": 1}, schema="demo.evidence/1")
    g.make_assertion("assert/1", world.package, "reviewed_by", value={"who": "tester"}, evidence=evidence, status="observed", idempotency_key="a1")
    g.make_assertion("assert/2", world.package, "relates_to", object_entity=world.dataset, status="hypothesis", idempotency_key="a2")
    with pytest.raises(InvalidPayload):
        g.make_assertion("assert/3", world.package, "p", value=1, object_entity=world.dataset, idempotency_key="a3")
    with pytest.raises(InvalidPayload):
        g.make_assertion("assert/4", world.package, "p", idempotency_key="a4")
    with pytest.raises(InvalidPayload):
        g.make_assertion("assert/5", world.package, "p", value=1, status="certain", idempotency_key="a5")
    with pytest.raises(SchemaViolation, match="not declared"):
        g.make_assertion("assert/6", "nothing/here", "p", value=1, idempotency_key="a6")
    with pytest.raises(SchemaViolation, match="not declared"):
        g.make_assertion("assert/7", world.package, "p", object_entity="nothing/here", idempotency_key="a7")
    got = g.assertions(subject_id=world.package)
    assert [(a["assertion_id"], a["status"]) for a in got] == [("assert/1", "observed"), ("assert/2", "hypothesis")]
    assert got[0]["evidence"] == evidence.to_dict() and got[0]["value"] == {"who": "tester"}
    assert got[1]["object_entity"] == world.dataset and got[1]["value"] is None


def test_the_relation_schema_is_extensible_and_its_digest_follows_its_content(tmp_path):
    promote = RelationSpec(
        "Promote",
        (RoleSpec("candidate", "in", ("Package",)), RoleSpec("incumbent", "in", ("Package",), min=0), RoleSpec("result", "out", ("Package",))),
    )
    extended = GraphSchema.default().with_relation(promote)
    assert extended.digest != GraphSchema.default().digest
    with pytest.raises(SchemaViolation, match="already"):
        extended.with_relation(promote)
    with ExperimentStore.init(tmp_path / "s", schema=extended) as store:
        for name in ("a", "b"):
            store.graph.declare_entity(f"pkg/{name}", "Package", idempotency_key=name)
        store.graph.assert_relation("promote/1", "Promote", [("in", "candidate", "pkg/a"), ("out", "result", "pkg/b")], idempotency_key="p")
        with pytest.raises(SchemaViolation, match="candidate"):
            store.graph.assert_relation("promote/2", "Promote", [("out", "result", "pkg/b")], idempotency_key="p2")
        digest = store.graph.snapshot().digest
    with ExperimentStore.open(tmp_path / "s", schema=extended) as reopened:
        assert reopened.graph.snapshot().digest == digest
        assert reopened.verify().ok


def test_retraction_is_ledger_enforced_to_target_only_relation_or_assertion_events(store):
    world = build_world(store)
    g = store.graph
    entity_event = g.declare_entity("thing/1", "Thing", idempotency_key="t")
    relation_event = evaluate(store, world)
    for bad in (entity_event.event.event_id,):
        with pytest.raises(GuardViolation, match="retract"):
            g.retract(bad, reason="no", authority="tester", idempotency_key="bad")
        with pytest.raises(GuardViolation, match="retract"):
            store.ledger.append("Retraction", {"reason": "no", "authority": "tester"}, supersedes=[bad])
    with pytest.raises(InvalidPayload):
        g.retract(relation_event.event.event_id, reason="", authority="tester", idempotency_key="empty")
    with pytest.raises(LedgerError):
        g.retract("00000000-0000-4000-8000-000000000999", reason="x", authority="y", idempotency_key="ghost")
    done = g.retract(relation_event.event.event_id, reason="wrong environment", authority="reviewer", idempotency_key="ok")
    with pytest.raises(GuardViolation, match="superseded"):
        g.retract(relation_event.event.event_id, reason="again", authority="reviewer", idempotency_key="twice")
    with pytest.raises(GuardViolation, match="retract"):
        g.retract(done.event.event_id, reason="undo", authority="reviewer", idempotency_key="undo")
    assert store.verify().ok
