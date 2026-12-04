"""ChartFit and AtlasHypothesis are typed hypotheses with support metadata, never established manifold claims."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cognitive_core import canonical
from cognitive_core.artifacts import ArtifactNotFound, ArtifactRef
from cognitive_core.atlas import AtlasEdge, AtlasHypothesis, ChartFit
from cognitive_core.errors import GuardViolation, LedgerIntegrityError, SchemaViolation
from cognitive_core.store import ExperimentStore, backup_store


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "s") as opened:
        yield opened


def chart(store, **overrides):
    put = lambda name: store.artifacts.put_json({"artifact": name}, schema="demo.chart_input/1")  # noqa: E731
    fields = dict(
        model_weights=put("weights"), layer=12, residual_stream="resid_post", tokenization="tok-v1", site_alignment="final-token",
        task_phase="prompt", consumer="unembed", state_interface="residual", fit_dataset=put("fit"),
        anchors=("anchor-a", "anchor-b"), split="train", preprocessing="center", seed=7,
        jacobian_variables=("resid",), perturbation_units="unit-norm", tangent_convention="forward-diff", metric="euclidean",
        algorithm="pca-affine", algorithm_version="1", rank_threshold=8, regularization="0.001",
        identifiable_support="anchors-only", transformation=put("transform"), uncertainty_procedure="bootstrap-100",
        validation_evidence=(put("validation"),), off_support_behavior="undefined",
    )
    fields.update(overrides)
    return ChartFit(**fields)


def test_a_chart_fit_round_trips_as_a_canonical_hypothesis_document(store):
    original = chart(store)
    document = original.to_dict()
    assert document["claim_status"] == "hypothesis" and document["anchors"] == ["anchor-a", "anchor-b"]
    assert canonical.decode_canonical(canonical.encode(document)) == document
    assert ChartFit.from_dict(document) == original and ChartFit.from_dict(document).to_dict() == document


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"anchors": ()}, "anchors"),
        ({"seed": 1.5}, "seed"),
        ({"regularization": 0.001}, "regularization"),
        ({"regularization": "1e-3"}, "regularization"),
        ({"layer": -1}, "layer"),
        ({"rank_threshold": 0}, "rank_threshold"),
        ({"metric": ""}, "metric"),
        ({"validation_evidence": ("not-a-ref",)}, "validation_evidence"),
        ({"model_weights": {"digest": "x"}}, "model_weights"),
    ],
)
def test_a_chart_fit_rejects_ambiguous_or_unsupported_fields(store, overrides, match):
    with pytest.raises(SchemaViolation, match=match):
        chart(store, **overrides)


def test_chart_fit_documents_cannot_claim_more_than_a_hypothesis(store):
    document = chart(store).to_dict()
    for tampered in ({**document, "claim_status": "established"}, {**document, "extra": 1}, {k: v for k, v in document.items() if k != "metric"}):
        with pytest.raises(SchemaViolation):
            ChartFit.from_dict(tampered)


def test_declaring_a_chart_fit_stores_a_schema_tagged_artifact_and_a_hypothesis_entity(store):
    g = store.graph
    fit = chart(store)
    result = g.declare_chart_fit("chart/1", fit, idempotency_key="c1")
    entity = g.entity("chart/1")
    assert entity["entity_kind"] == "ChartFit" and entity["attributes"]["claim_status"] == "hypothesis"
    assert entity["artifact"]["schema"] == "cognitive_core.chart_fit/1"
    assert result.event.kind == "EntityDeclared"
    stored = ChartFit.from_dict(store.artifacts.read_json(ArtifactRef.from_dict(entity["artifact"]), schema="cognitive_core.chart_fit/1"))
    assert stored == fit
    assert g.declare_chart_fit("chart/1", fit, idempotency_key="c1").replayed
    with pytest.raises(GuardViolation, match="already"):
        g.declare_chart_fit("chart/1", replace(fit, layer=13), idempotency_key="c2")
    assert store.verify().ok


def test_chart_fit_inputs_must_exist_in_the_artifact_store(store):
    ghost = ArtifactRef(digest="1" * 64, length=2, media_type="application/json", schema=None)
    with pytest.raises(ArtifactNotFound):
        store.graph.declare_chart_fit("chart/ghost", chart(store, model_weights=ghost), idempotency_key="ghost")
    assert store.graph.entity("chart/ghost") is None


def edge_inputs(store):
    put = lambda name: store.artifacts.put_json({"edge": name}, schema="demo.edge/1")  # noqa: E731
    return {"mapping": put("mapping"), "overlap": put("overlap"), "intervention": put("intervention")}


def test_atlas_claim_levels_require_progressively_stronger_evidence(store):
    g = store.graph
    for name in ("a", "b", "c"):
        g.declare_chart_fit(f"chart/{name}", chart(store, anchors=(name,)), idempotency_key=name)
    e = edge_inputs(store)
    estimated = AtlasEdge("chart/a", "chart/b", "estimated_alignment", mapping=e["mapping"])
    overlap = AtlasEdge("chart/b", "chart/c", "validated_overlap_map", mapping=e["mapping"], overlap_validation=e["overlap"])
    causal = AtlasEdge("chart/a", "chart/c", "causal_interface_equivalence", mapping=e["mapping"], overlap_validation=e["overlap"],
                       intervention_evidence=e["intervention"])
    atlas = AtlasHypothesis(charts=("chart/a", "chart/b", "chart/c"), edges=(estimated, overlap, causal))
    assert atlas.to_dict()["claim_status"] == "hypothesis"
    assert AtlasHypothesis.from_dict(atlas.to_dict()) == atlas
    with pytest.raises(SchemaViolation, match="mapping"):
        AtlasEdge("chart/a", "chart/b", "estimated_alignment")
    with pytest.raises(SchemaViolation, match="overlap_validation"):
        AtlasEdge("chart/a", "chart/b", "validated_overlap_map", mapping=e["mapping"])
    with pytest.raises(SchemaViolation, match="intervention_evidence"):
        AtlasEdge("chart/a", "chart/b", "causal_interface_equivalence", mapping=e["mapping"], overlap_validation=e["overlap"])
    with pytest.raises(SchemaViolation, match="claim_level"):
        AtlasEdge("chart/a", "chart/b", "global_manifold", mapping=e["mapping"])
    with pytest.raises(SchemaViolation, match="distinct"):
        AtlasEdge("chart/a", "chart/a", "estimated_alignment", mapping=e["mapping"])
    with pytest.raises(SchemaViolation, match="charts"):
        AtlasHypothesis(charts=("chart/a", "chart/a"), edges=())
    with pytest.raises(SchemaViolation, match="not one of the atlas charts"):
        AtlasHypothesis(charts=("chart/a", "chart/b"), edges=(overlap,))
    result = g.declare_atlas("atlas/1", atlas, idempotency_key="atlas")
    entity = g.entity("atlas/1")
    assert result.event.kind == "EntityDeclared" and entity["entity_kind"] == "AtlasHypothesis"
    assert entity["attributes"] == {"claim_status": "hypothesis", "charts": 3, "edges": 3}
    assert store.verify().ok


def test_an_atlas_may_only_reference_declared_chart_fit_entities(store):
    g = store.graph
    g.declare_chart_fit("chart/a", chart(store), idempotency_key="a")
    g.declare_entity("thing/b", "Dataset", idempotency_key="b")
    mapping = edge_inputs(store)["mapping"]
    with pytest.raises(SchemaViolation, match="not declared"):
        g.declare_atlas("atlas/x", AtlasHypothesis(charts=("chart/a", "chart/missing"), edges=()), idempotency_key="x")
    with pytest.raises(SchemaViolation, match="ChartFit"):
        g.declare_atlas("atlas/y", AtlasHypothesis(charts=("chart/a", "thing/b"), edges=(AtlasEdge("chart/a", "thing/b", "estimated_alignment", mapping=mapping),)), idempotency_key="y")
    assert g.entity("atlas/x") is None and g.entity("atlas/y") is None


# --- artifacts named inside a hypothesis document are part of what the store vouches for ------------------


def damage(store, ref, mode):
    path = store.artifacts.path_for(ref.digest)
    if mode == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-1])


def assert_unverifiable(store, tmp_path, ref):
    report = store.verify()
    assert not report.ok and any(ref.digest in p.detail for p in report.artifact_problems)
    with pytest.raises(LedgerIntegrityError):
        backup_store(store.root, tmp_path / "backup")
    assert not (tmp_path / "backup").exists()


@pytest.mark.parametrize("mode", ["missing", "truncated"])
@pytest.mark.parametrize("name", ["model_weights", "fit_dataset", "transformation", "validation_evidence"])
def test_verify_and_backup_reach_the_artifacts_a_chart_fit_document_names(store, tmp_path, name, mode):
    fit = chart(store)
    store.graph.declare_chart_fit("chart/1", fit, idempotency_key="c")
    assert store.verify().ok
    victim = getattr(fit, name)
    victim = victim[0] if isinstance(victim, tuple) else victim
    damage(store, victim, mode)
    assert_unverifiable(store, tmp_path, victim)


@pytest.mark.parametrize("mode", ["missing", "truncated"])
@pytest.mark.parametrize("name", ["mapping", "overlap_validation", "intervention_evidence"])
def test_verify_and_backup_reach_the_artifacts_an_atlas_edge_names(store, tmp_path, name, mode):
    g = store.graph
    for chart_name in ("a", "b"):
        g.declare_chart_fit(f"chart/{chart_name}", chart(store, anchors=(chart_name,)), idempotency_key=chart_name)
    e = edge_inputs(store)
    edge = AtlasEdge(
        "chart/a", "chart/b", "causal_interface_equivalence", mapping=e["mapping"], overlap_validation=e["overlap"],
        intervention_evidence=e["intervention"],
    )
    g.declare_atlas("atlas/1", AtlasHypothesis(charts=("chart/a", "chart/b"), edges=(edge,)), idempotency_key="atlas")
    assert store.verify().ok
    victim = getattr(edge, name)
    damage(store, victim, mode)
    assert_unverifiable(store, tmp_path, victim)


def test_a_document_that_does_not_hold_what_its_schema_tag_promises_fails_verification(store):
    junk = store.artifacts.put_json({"not": "a chart fit"}, schema="cognitive_core.chart_fit/1")
    store.graph.declare_entity("chart/junk", "ChartFit", artifact=junk, idempotency_key="junk")
    report = store.verify()
    assert not report.ok and any(p.code == "artifact_document" and junk.digest in p.detail for p in report.artifact_problems)
