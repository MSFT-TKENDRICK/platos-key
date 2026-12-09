import hashlib
import json
import re
import shutil
from collections import Counter

import pytest

from cognitive_core.knowledge import corpus as C
from cognitive_core.knowledge import export as X
from cognitive_core.knowledge import graph_build as G
from cognitive_core.knowledge import retrieve as R
from cognitive_core.knowledge.cli import load_all, main
from cognitive_core.store import ExperimentStore


@pytest.fixture(scope="module")
def ctx():
    return load_all()


@pytest.fixture(scope="module")
def graph(ctx):
    return ctx["graph"]


def test_ids_are_escaped_injectively_and_capped():
    texts = ["¬a", "=ac=a", "a~b@48", "a=7e=b@48", "x" * 300]
    ids = [G.safe(t) for t in texts]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"[A-Za-z0-9._:/@=+-]+", i) for i in ids)
    long = G.capped("measure/" + "y" * 400)
    assert len(long) <= 200 and long != G.capped("measure/" + "y" * 399)


def test_redeclaring_a_node_differently_is_rejected():
    g = G.KnowledgeGraph()
    g.add_node(G.Node("rule/R", "Rule", {"status": "proved"}))
    g.add_node(G.Node("rule/R", "Rule", {"status": "proved"}))
    with pytest.raises(ValueError):
        g.add_node(G.Node("rule/R", "Rule", {"status": "informal"}))
    with pytest.raises(ValueError):
        g.add_edge(G.Edge("e", "Entails", ((G.IN, "premise", "lit/pos/missing"), (G.OUT, "conclusion", "rule/R"))))


def test_store_ingest_is_verified_idempotent_and_round_trips(graph, tmp_path):
    root = tmp_path / "store"
    with ExperimentStore.init(root, schema=G.knowledge_schema()) as store:
        assert G.ingest(graph, store) == {"entities": len(graph.nodes), "relations": len(graph.edges)}
        before = store.graph.snapshot()
        G.ingest(graph, store)
        after = store.graph.snapshot()
        assert (after.watermark_seq, after.digest) == (before.watermark_seq, before.digest)
        assert store.verify().ok
        assert G.graph_from_store(store).digest() == graph.digest()
        judged = store.graph.find_relations("Judges", {"hypothesis": "hyp/H.msp_dimension_fill"})
        assert {i["entity_id"] for i in judged[0]["incidences"] if i["role"] == "rule"} == {"rule/R.Tdim_lip"}


def test_audit_timing_does_not_change_the_graph_digest(ctx):
    lean = dict(C.load_lean_evidence(C.default_evidence_dir() / "lean-axioms.json"))
    document, _ = C.read_corpus_json(None)

    def digest(seconds):
        return G.build_graph(ctx["corpus"], ctx["verdicts"], ctx["measurements"], lean_evidence={**lean, "seconds": seconds},
                             corpus_document=document, dispositions=ctx["dispositions"]).digest()

    assert digest(1.0) == digest(999.0)


def test_line_endings_do_not_change_the_corpus_hash():
    document, raw = C.read_corpus_json(None)
    lf = raw.replace(b"\r\n", b"\n")
    assert C.build(document, lf, None).source_sha256 == C.build(document, lf.replace(b"\n", b"\r\n"), None).source_sha256


def test_kills_link_to_audited_lean_theorems(graph):
    (proved,) = graph.incident("rule/R.Tdim_lip", "ProvedBy")
    theorems = [graph.nodes[t].attributes for t in proved.nodes("theorem")]
    assert {t["name"] for t in theorems} >= {"CognitiveCore.writer_misses_dense_of_locallyLipschitz"}
    assert all(t["status"] == "proved" and t["file"] for t in theorems)
    assert proved.nodes("audit") and graph.nodes[proved.nodes("audit")[0]].attributes["ok"] is True


def test_forecasts_carry_their_error_band_rule(graph):
    forecasts = graph.of_kind("Forecast")
    assert forecasts
    for f in forecasts:
        rules = {r for e in graph.incident(f.id, "Forecasts") for r in e.nodes("rule")}
        assert f.attributes["bounded"] is False and f.attributes["certified"] is False
        if f.attributes["conditional_bound"]:
            assert rules == {"rule/R.T3b_minimax", "rule/R.T3b_upper", "rule/R.T3b_exact"}
            # the exact minimax has lower = upper; the displayed values are rounded outward
            assert float(f.attributes["lower_log_error"]) <= float(f.attributes["upper_log_error"])
        else:
            assert rules == {"rule/R.T3b_upper", "rule/R.T3b_none"} and "lower_log_error" not in f.attributes
            (edge,) = graph.incident(f.id, "Forecasts")
            assert edge.attributes["premise"].startswith("none established")


def test_forecast_records_inherit_open_threats_from_their_band_rules(graph):
    records = [r for r in X.registry(graph) if r["type"] == "forecast"]
    assert records and all(r["open_threats"] for r in records)
    assert all("(via R.T3b_" in t for r in records for t in r["open_threats"])


def test_measurement_scopes_attach_to_families_and_cells(graph):
    subjects = {}
    for e in graph.edges.values():
        if e.kind == "Concerns":
            literal = graph.nodes[e.nodes("measurement")[0]].attributes["literal"]
            subjects[literal] = set(e.nodes("subject"))
    assert subjects["cross_procrustes_exceeds_seed_floor@deep~shallow@48"] == {"cell/deep/48", "cell/shallow/48"}
    assert subjects["¬seed_dispersion.shrinks_with_width@deep"] == {"family/deep"}
    assert all(s in graph.nodes for v in subjects.values() for s in v)


def test_hif_export_matches_the_standard_shape(graph):
    hif = X.to_hif(graph)
    assert set(hif) == {"network-type", "metadata", "nodes", "edges", "incidences"} and hif["network-type"] == "directed"
    nodes, edges = {n["node"] for n in hif["nodes"]}, {e["edge"] for e in hif["edges"]}
    assert all(set(i) <= {"edge", "node", "weight", "direction", "attrs"} for i in hif["incidences"])
    assert all(i["node"] in nodes and i["edge"] in edges and i["direction"] in ("head", "tail") for i in hif["incidences"])
    assert len(hif["incidences"]) == sum(len(e.incidences) for e in graph.edges.values())


def test_ntriples_lines_are_well_formed(graph):
    term = r'<[^<>"\s]+>'
    literal = r'"(?:[^"\\\n\r]|\\.)*"(?:\^\^' + term + ")?"
    line = re.compile(rf"^{term} {term} (?:{term}|{literal}) \.$")
    text = X.to_ntriples(graph)
    bad = [l for l in text.splitlines() if not line.match(l)]
    assert not bad, bad[:3]


def test_registry_cites_rules_lean_and_evidence(graph, ctx):
    records = {r["id"]: r for r in X.registry(graph)}
    fill = records["H.msp_dimension_fill"]
    assert fill["status"] == "DEAD" and fill["strength"] == "formal" and fill["rules"] == ["R.Tdim_lip"]
    assert "CognitiveCore.writer_misses_dense_of_locallyLipschitz" in fill["lean"]
    assert any(r["change"] == "negate writer.locally_lipschitz" for r in fill["revival"])
    seed = records["H.seed_convergence"]
    assert seed["status"] == "REFUTED" and all("#/" in e for e in seed["evidence"])
    assert all(r["lean"] for r in records.values() if r["type"] == "rule" and r["status"] == "proved")
    assert {r["id"] for r in records.values() if r["type"] == "hypothesis"} == {h.id for h in ctx["corpus"].hypotheses}


def test_retrieval_returns_the_kill_with_its_proof_citations(graph):
    pack = R.retrieve(graph, "fill a much larger model's dimension from a small donor")
    assert pack["seeds"][0]["id"] == "hyp/H.msp_dimension_fill"
    assert "CognitiveCore.writer_misses_dense_of_locallyLipschitz" in pack["citations"]["lean"]
    assert "R.Tdim_lip" in pack["citations"]["rules"]
    first = pack["items"][0]
    assert first["status"] == "DEAD" and "obstruction lifted by" in first["text"]
    assert R.retrieve(graph, "fill a much larger model's dimension from a small donor") == pack


def test_retrieval_marks_unbounded_forecasts(graph):
    pack = R.retrieve(graph, "forecast gated treatment drift width 16384", kinds=["Forecast"], hops=0)
    gated = [i for i in pack["items"] if i["id"] == "forecast/treatment_drift/gated/16384"]
    assert gated and gated[0]["status"] in ("not_estimated", "zero_curvature") and "no error bar was established" in gated[0]["text"]
    assert "only if the admissible curves have unbounded curvature" in gated[0]["text"]
    assert "every quadratic bump" in gated[0]["text"]  # unbounded curvature is necessary, not sufficient (sin(nx)/n)
    assert gated[0]["status"] == graph.nodes[gated[0]["id"]].attributes["envelope"]
    assert not any(f.attributes["bounded"] for f in graph.of_kind("Forecast"))
    bounded = [f for f in graph.of_kind("Forecast") if f.attributes["conditional_bound"]]
    assert bounded and all(f.attributes["certified"] is False and f.attributes["M_source"] for f in bounded)
    item = R.describe(graph, bounded[0].id, 0)
    assert item.text.count("NOT CERTIFIED") == 1 and "estimated" in item.text
    assert item.status == "conditional_bound"


def test_hypothesis_context_includes_threats_on_its_rules(graph):
    rule_threats = {graph.nodes[o].attributes["objection"] for e in graph.incident("rule/R.T4", "Objects")
                    for o in e.nodes("objection") if graph.nodes[o].attributes["open"]}
    assert rule_threats
    threats = R.open_threats(graph, "hyp/H.drift_power_law")
    assert all(any(t.startswith(o) for t in threats) for o in rule_threats)
    record = next(r for r in X.registry(graph) if r["id"] == "H.drift_power_law")
    assert record["open_threats"] == threats


def test_retrieval_recall_matches_the_recorded_benchmark(graph):
    bench = json.loads((C.default_evidence_dir() / "retrieval-benchmark.json").read_text(encoding="utf-8"))
    assert all(c["expect"] in graph.nodes for c in bench["cases"])
    for recorded in bench["measured"]:
        assert R.recall_at_k(graph, bench["cases"], kinds=recorded["kinds"]) == recorded


def test_panel_dispositions_are_complete_and_resolve_into_the_graph(ctx, graph):
    docs = ctx["dispositions"]
    assert [(d.get("entry_count", d["agreed_count"]), d["agreed_count"]) for d in docs] == [(112, 112), (48, 33)]
    all_ids = [e["id"] for d in docs for e in d["entries"]]
    assert len(all_ids) == len(set(all_ids)) == 160
    root = C.default_evidence_dir().parent.parent
    for doc in docs:
        entries = doc["entries"]
        assert len(entries) == doc.get("entry_count", doc["agreed_count"])
        agreed = [e["id"] for e in entries if e.get("agreement", "AGREED") == "AGREED"]
        assert len(agreed) == doc["agreed_count"]
        assert doc["agreed_ids_sha256"] == hashlib.sha256("\n".join(sorted(agreed)).encode()).hexdigest()
        assert {e["bucket"] for e in entries} <= set(doc["buckets"])
        assert doc["counts"] == {b: 0 for b in doc["buckets"]} | dict(Counter(e["bucket"] for e in entries))
        for e in entries:
            assert e["reason"] and (e["refs"] or e["bucket"] == "acknowledged"), e["id"]
            assert e.get("agreement", "AGREED") == "AGREED" or e["models"] == 1, e["id"]
            linked = {t for edge in graph.incident(f"objection/{G.safe(e['id'])}", "Objects") for t in edge.nodes("target")}
            for ref in e["refs"]:
                if ref.startswith(("R.", "W.", "H.", "lean:")):
                    assert G._objection_target(graph, ctx["corpus"], ref) in linked, (e["id"], ref)
                else:
                    assert (root / ref).is_file(), (e["id"], ref)


def test_supported_forecast_retrieves_with_its_open_panel_threats(graph):
    pack = R.retrieve(graph, "drift forecast held-out widths", k=3)
    hyp = next(i for i in pack["items"] if i["id"] == "hyp/H.drift_forecast_mechanistic")
    assert hyp["status"] == "SUPPORTED" and "open panel threats:" in hyp["text"]
    threats = set(hyp["text"].split("open panel threats: ")[1].split(", "))
    assert {"K8-Adam", "K9-criteria", "K9-form", "P2-comparator", "P2-few-seeds", "P2-gating-estimator"} <= threats
    records = [r for r in X.registry(graph) if r["type"] == "objection"]
    assert len(records) == 160 and sum(r["open"] for r in records) == sum(
        graph.nodes[f"objection/{G.safe(r['id'])}"].attributes["bucket"] in G.OPEN_BUCKETS for r in records)


def test_engine_wide_threats_are_tagged_and_kept_apart(graph):
    engine = R.engine_wide_threats(graph)
    assert "P2-retrieval-adequacy" in engine and "K16-truth-maintenance" in engine
    assert all(graph.nodes[f"objection/{G.safe(o)}"].attributes["scope"] == "global" for o in engine)
    local = R.open_threats(graph, "hyp/H.drift_forecast_mechanistic")
    assert "K9-batch-var" in local and not any(t.endswith("(engine-wide)") for t in local)
    wide = R.open_threats(graph, "hyp/H.drift_forecast_mechanistic", include_global=True)
    assert set(local) < set(wide) and "P2-retrieval-adequacy (engine-wide)" in wide


def test_scoped_deciders_carry_their_scope(graph):
    scoped = {e.attributes.get("scope") for e in graph.of_kind_edges("Decides")} if hasattr(graph, "of_kind_edges") else {
        e.attributes.get("scope") for e in graph.edges.values() if e.kind == "Decides"}
    assert "shallow" in scoped and "deep~shallow@48" in scoped


def test_cli_verify_detects_a_store_built_from_other_evidence(tmp_path, capsys):
    evidence = tmp_path / "evidence"
    shutil.copytree(C.default_evidence_dir(), evidence)
    store = tmp_path / "store"
    assert main(["--evidence", str(evidence), "build", "--store", str(store)]) == 0
    assert main(["--evidence", str(evidence), "verify", "--store", str(store)]) == 0
    (evidence / "extra.measurements.json").write_text(json.dumps({"literals": [
        {"literal": "gram_gap_positive", "scope": "toy:other", "evidence": "/x", "detail": "test"}]}), encoding="utf-8")
    capsys.readouterr()
    assert main(["--evidence", str(evidence), "verify", "--store", str(store)]) == 1
    assert json.loads(capsys.readouterr().out)["matches_current"] is False


def test_sealed_measurements_are_admitted_only_with_matching_seal_and_results(tmp_path):
    evidence = tmp_path / "evidence"
    shutil.copytree(C.default_evidence_dir(), evidence)
    assert any(m["source"] == "sealed-forecast.measurements.json" for m in C.load_measurements(evidence))
    results = evidence / "sealed-forecast.results.json"
    pristine = results.read_text(encoding="utf-8")
    results.write_text(pristine.replace('"P2": true', '"P2": false', 1), encoding="utf-8")
    with pytest.raises(C.CorpusError, match="no longer matches results_sha256"):
        C.load_measurements(evidence)
    results.write_text(pristine, encoding="utf-8")
    seal = evidence / "sealed-forecast.json"
    seal.write_text(seal.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(C.CorpusError, match="no longer matches seal_sha256"):
        C.load_measurements(evidence)


@pytest.mark.parametrize("tamper, message", [
    (lambda d: d.pop("scoring"), "needs a scoring block"),
    (lambda d: d["literals"][0].update(scope="toy:other"), "differs from the seal's scope"),
    (lambda d: d["literals"][0].update(evidence="/x"), "evidence must be /scoring"),
    (lambda d: d["literals"][0].update(literal="¬" + d["literals"][0]["literal"]), "score"),
])
def test_sealed_rows_must_match_the_seal_rule_scope_and_pointer(tmp_path, tamper, message):
    evidence = tmp_path / "evidence"
    shutil.copytree(C.default_evidence_dir(), evidence)
    rows = evidence / "sealed-forecast.measurements.json"
    document = json.loads(rows.read_text(encoding="utf-8"))
    tamper(document)
    rows.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(C.CorpusError, match=message):
        C.load_measurements(evidence)


def test_a_sealed_atom_cannot_be_smuggled_in_without_a_seal(tmp_path):
    evidence = tmp_path / "evidence"
    shutil.copytree(C.default_evidence_dir(), evidence)
    (evidence / "extra.measurements.json").write_text(json.dumps({"literals": [
        {"literal": "¬sealed_forecast_within_tolerance", "scope": "toy:drift-001", "evidence": "/x", "detail": "test"}]}),
        encoding="utf-8")
    with pytest.raises(C.CorpusError, match="needs a scoring block"):
        C.load_measurements(evidence)


def test_cli_check_and_unknown_atom(capsys):
    assert main(["check", "--assume", "writer.donor_only", "writer.locally_lipschitz", "dim.donor_lt_recipient",
                 "--claim", "written_states_fill_open_set"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "DEAD"
    assert main(["check", "--assume", "no.such_atom", "--claim", "written_states_dense"]) == 2
