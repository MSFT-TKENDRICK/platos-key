"""Exports of the knowledge hypergraph for kgRAG / GraphRAG pipelines and MSP planners.

* HIF (Hypergraph Interchange Format) JSON: directed; an ``in`` incidence is a ``tail``, an ``out`` incidence a ``head``,
  and the incidence's role is kept in ``attrs.role`` so no information is lost.
* N-Triples: each hyperedge is reified as a resource with one triple per incidence (predicate = role), so any RDF store
  can load the graph; scalar attributes become literals. IRIs are ``urn:cognitive-core:kg:<id>``.
* Registry JSONL: one self-contained, citation-carrying record per hypothesis, rule, witness and forecast. This is the
  file an MSP training or writing pipeline reads to refuse dead designs before spending compute.
"""

from __future__ import annotations

import json
from typing import Any, Iterable
from urllib.parse import quote

from .graph_build import IN, KnowledgeGraph
from .retrieve import open_threats

BASE = "urn:cognitive-core:kg:"
VOCAB = "urn:cognitive-core:vocab:"
RDF_TYPE = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"


def to_hif(graph: KnowledgeGraph) -> dict[str, Any]:
    nodes = [{"node": n.id, "attrs": {"kind": n.kind, **n.attributes}} for n in (graph.nodes[k] for k in sorted(graph.nodes))]
    edges, incidences = [], []
    for e in (graph.edges[k] for k in sorted(graph.edges)):
        edges.append({"edge": e.id, "attrs": {"kind": e.kind, **e.attributes}})
        for ordinal, (direction, role, node) in enumerate(e.incidences):
            incidences.append({"edge": e.id, "node": node, "direction": "tail" if direction == IN else "head",
                               "attrs": {"role": role, "ordinal": ordinal}})
    return {"network-type": "directed", "metadata": {"schema": "knowledge.hif/1", **graph.meta}, "nodes": nodes, "edges": edges,
            "incidences": incidences}


def iri(node_id: str) -> str:
    return "<" + BASE + quote(node_id, safe="/:@+-._=") + ">"


def _term(name: str) -> str:
    return "<" + VOCAB + quote(name, safe="") + ">"


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return f'"{str(value).lower()}"^^<http://www.w3.org/2001/XMLSchema#boolean>'
    if isinstance(value, int):
        return f'"{value}"^^<http://www.w3.org/2001/XMLSchema#integer>'
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"'


def to_ntriples(graph: KnowledgeGraph) -> str:
    lines: list[str] = []
    for n in (graph.nodes[k] for k in sorted(graph.nodes)):
        lines.append(f"{iri(n.id)} {RDF_TYPE} {_term(n.kind)} .")
        for key in sorted(n.attributes):
            lines.append(f"{iri(n.id)} {_term(key)} {_literal(n.attributes[key])} .")
    for e in (graph.edges[k] for k in sorted(graph.edges)):
        lines.append(f"{iri(e.id)} {RDF_TYPE} {_term(e.kind)} .")
        for direction, role, node in e.incidences:
            lines.append(f"{iri(e.id)} {_term(role)} {iri(node)} .")
        for key in sorted(e.attributes):
            lines.append(f"{iri(e.id)} {_term(key)} {_literal(e.attributes[key])} .")
    return "\n".join(lines) + "\n"


def _lean_names(graph: KnowledgeGraph, proved_id: str) -> list[str]:
    edge = graph.edges.get(f"proved/{proved_id.split('/', 1)[1]}")
    if edge is None:
        return []
    return [graph.nodes[t].attributes["name"] for t in edge.nodes("theorem")]


def registry(graph: KnowledgeGraph) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for h in sorted(graph.of_kind("Hypothesis"), key=lambda n: n.id):
        a = h.attributes
        verdict = graph.nodes.get(f"verdict/{h.id.split('/', 1)[1]}")
        judges = graph.incident(h.id, "Judges")
        rules = [n for e in judges for n in e.nodes("rule")]
        witnesses = [n for e in judges for n in e.nodes("witness")]
        measurements = [graph.nodes[n].attributes for e in judges for n in e.nodes("measurement")]
        doc = verdict.document if verdict else {}
        record = {
            "type": "hypothesis", "id": a["hypothesis"], "text": a["text"], "form": a["form"], "origin": a["origin"],
            "claim": a["claim"], "assumes": a["assumes"], "status": doc.get("status"), "strength": doc.get("strength"),
            "pruning": doc.get("pruning"), "reason": doc.get("reason"), "argues": doc.get("argues"),
            "rules": [graph.nodes[r].attributes["rule"] for r in rules],
            "lean": sorted({name for r in [*rules, *witnesses] for name in _lean_names(graph, r)}),
            "witnesses": [graph.nodes[w].attributes["witness"] for w in witnesses],
            "evidence": [f"{m['source']}#{m['evidence']}" for m in measurements],
            "revival": [{"change": e.attributes["change"], "status": e.attributes["status"], **({"requires": e.attributes["requires"]}
                         if "requires" in e.attributes else {})} for e in graph.incident(h.id.replace("hyp/", "verdict/", 1), "Revives")],
            "killable_by": doc.get("killable_by", []), "supportable_by": doc.get("supportable_by", []),
            "argued_killable_by": doc.get("argued_killable_by", []), "open_threats": open_threats(graph, h.id),
            "per_scope": {s: {k: v[k] for k in ("result", "killable_by", "supportable_by", "argued_killable_by") if v.get(k)}
                          for s, v in doc.get("per_scope", {}).items()},
        }
        records.append({k: v for k, v in record.items() if v not in (None, [], {})})
    for r in sorted(graph.of_kind("Rule"), key=lambda n: n.id):
        a = r.attributes
        records.append({k: v for k, v in {
            "type": "rule", "id": a["rule"], "status": a["status"], "premises": a["premises"], "conclusion": a["conclusion"],
            "statement": a["statement"], "informal": a.get("informal"), "lean": _lean_names(graph, r.id),
        }.items() if v not in (None, [])})
    for w in sorted(graph.of_kind("Witness"), key=lambda n: n.id):
        a = w.attributes
        records.append({k: v for k, v in {
            "type": "witness", "id": a["witness"], "status": a["status"], "holds": a["holds"], "statement": a["statement"],
            "note": a.get("note"), "lean": _lean_names(graph, w.id),
        }.items() if v not in (None, [])})
    for f in sorted(graph.of_kind("Forecast"), key=lambda n: n.id):
        a = f.attributes
        edges = graph.incident(f.id, "Forecasts")
        rules = [graph.nodes[r].attributes["rule"] for e in edges for r in e.nodes("rule")]
        premise = next((e.attributes["premise"] for e in edges if "premise" in e.attributes), None)
        records.append({"type": "forecast", "id": f.id, **a, "rules": rules, "premise": premise,
                        "open_threats": open_threats(graph, f.id, via="Forecasts"),
                        "evidence": f"geometry-snapshot.json#{a['evidence']}"})
    for o in sorted(graph.of_kind("Objection"), key=lambda n: n.id):
        a = o.attributes
        targets = [graph.nodes[t].id for e in graph.incident(o.id, "Objects") for t in e.nodes("target")]
        records.append({"type": "objection", "id": a["objection"], "panel": a.get("panel"), "agreement": a.get("agreement", "AGREED"),
                        "claim": a["claim"], "models": a["models"], "bucket": a["bucket"],
                        "open": a["open"], "scope": a.get("scope", "targeted"), "mechanism": a["mechanism"], "reason": a["reason"],
                        "refs": a["refs"], "targets": targets})
    return records


def to_jsonl(records: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


__all__ = ["BASE", "iri", "registry", "to_hif", "to_jsonl", "to_ntriples"]
