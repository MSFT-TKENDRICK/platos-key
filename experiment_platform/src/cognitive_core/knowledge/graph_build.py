"""One typed, directed hypergraph joining the logic layer and the measured manifold, with ExperimentStore ingest.

Logic layer: ``Literal`` nodes (one per polarity of an atom), ``Rule`` hyperedges are reified as ``Rule`` nodes joined
to their premises and conclusion by an ``Entails`` hyperedge; ``ProvedBy`` binds Lean theorems to the rules and witnesses
they justify; ``Poses`` ties a hypothesis to its assumptions and claim; ``Judges`` ties it to the rules, witnesses and
measurements its verdict used; ``Revives`` records each way a dead hypothesis could come back; ``Decides`` records what
would settle an open one.

Manifold layer: ``Checkpoint`` nodes carry their intrinsic-dimension estimates and MDS chart coordinates, grouped into
``Cell`` (family x width) and ``Family`` nodes; ``Trajectory`` orders a family's cells by width; ``Near`` holds each
checkpoint's nearest shape neighbours (a discrete chart of the representation manifold); ``Forecasts`` ties a family's
width extrapolation to the T3b rules that bound its error, so a planner retrieves the band, not just the point.
``Concerns`` links a measurement to the families and cells its scope names, which is where the two layers meet.

Every node id matches the store's entity-id grammar; anything else is escaped injectively (``=xx=`` hex).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .. import canonical
from ..graph_schema import GraphSchema, RelationSpec, RoleSpec
from .corpus import Corpus, Literal, lit
from .logic import Verdict

SCHEMA = "knowledge.graph/1"
IN, OUT = "in", "out"
_SAFE = re.compile(r"[A-Za-z0-9._:/@+-]")
NEAREST = 3


def safe(text: str) -> str:
    return "".join(c if _SAFE.fullmatch(c) else "=" + format(ord(c), "x") + "=" for c in text)


def capped(node_id: str, limit: int = 200) -> str:
    """Ids longer than the store allows keep a readable prefix and a hash of the whole id (still injective)."""
    if len(node_id) <= limit:
        return node_id
    return node_id[: limit - 17] + "+" + hashlib.sha256(node_id.encode()).hexdigest()[:16]


def decimalize(value: Any) -> Any:
    """Canonical JSON has no floats: write them as their shortest round-tripping decimal string."""
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return {k: decimalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [decimalize(v) for v in value]
    return value


def lit_id(literal: Literal | str) -> str:
    literal = lit(literal).unscoped()
    return capped(f"lit/{'pos' if literal.positive else 'neg'}/{safe(literal.atom)}")


def measurement_id(row: Mapping[str, Any]) -> str:
    return capped(f"measure/{safe(row['scope'])}/{safe(row['source'])}/{safe(row['literal'])}")


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    attributes: dict[str, Any] = field(default_factory=dict)
    document: Any = None  # stored as the entity's artifact on ingest
    document_schema: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"id": self.id, "kind": self.kind, "attributes": self.attributes}
        if self.document is not None:
            out["document"], out["document_schema"] = self.document, self.document_schema
        return out


@dataclass(frozen=True)
class Edge:
    id: str
    kind: str
    incidences: tuple[tuple[str, str, str], ...]  # (direction, role, node id), ordered
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "incidences": [list(i) for i in self.incidences], "attributes": self.attributes}

    def nodes(self, role: str | None = None, direction: str | None = None) -> list[str]:
        return [n for d, r, n in self.incidences if (role is None or r == role) and (direction is None or d == direction)]


class KnowledgeGraph:
    def __init__(self, meta: Mapping[str, Any] | None = None) -> None:
        self.meta: dict[str, Any] = dict(meta or {})
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self._incident: dict[str, list[str]] = {}

    def add_node(self, node: Node) -> Node:
        attributes = {k: v for k, v in decimalize(node.attributes).items() if v is not None}
        node = Node(node.id, node.kind, attributes, decimalize(node.document), node.document_schema)
        if node.id in self.nodes:
            if self.nodes[node.id] != node:
                raise ValueError(f"node {node.id!r} declared twice with different content")
            return node
        canonical.encode(node.to_dict())
        self.nodes[node.id] = node
        return node

    def add_edge(self, edge: Edge) -> Edge:
        order = _ROLE_ORDER.get(edge.kind, {})
        incidences = sorted((tuple(i) for i in edge.incidences), key=lambda i: order.get(i[1], len(order)))  # stable
        edge = Edge(edge.id, edge.kind, tuple(incidences), decimalize(edge.attributes))
        if edge.id in self.edges:
            if self.edges[edge.id] != edge:
                raise ValueError(f"edge {edge.id!r} declared twice with different content")
            return edge
        for _, _, node in edge.incidences:
            if node not in self.nodes:
                raise ValueError(f"edge {edge.id!r} refers to unknown node {node!r}")
        canonical.encode(edge.to_dict())
        self.edges[edge.id] = edge
        for _, _, node in edge.incidences:
            self._incident.setdefault(node, []).append(edge.id)
        return edge

    def incident(self, node_id: str, kind: str | None = None) -> list[Edge]:
        edges = (self.edges[e] for e in self._incident.get(node_id, ()))
        return [e for e in edges if kind is None or e.kind == kind]

    def of_kind(self, kind: str) -> list[Node]:
        return [n for n in self.nodes.values() if n.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "meta": self.meta,
            "nodes": [self.nodes[k].to_dict() for k in sorted(self.nodes)],
            "edges": [self.edges[k].to_dict() for k in sorted(self.edges)],
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "KnowledgeGraph":
        if document.get("schema") != SCHEMA:
            raise ValueError(f"unexpected graph schema {document.get('schema')!r}")
        graph = cls(document.get("meta"))
        for n in document["nodes"]:
            graph.add_node(Node(n["id"], n["kind"], n["attributes"], n.get("document"), n.get("document_schema")))
        for e in document["edges"]:
            graph.add_edge(Edge(e["id"], e["kind"], tuple(tuple(i) for i in e["incidences"]), e["attributes"]))
        return graph

    def digest(self) -> str:
        return canonical.digest(self.to_dict())


# -- schema ----------------------------------------------------------------------------------------------------


def _role(name, direction, kinds, lo=1, hi=1, artifact=False):
    return RoleSpec(name, direction, None if kinds is None else tuple(kinds), min=lo, max=hi, artifact=artifact)


RELATIONS: tuple[RelationSpec, ...] = (
    RelationSpec("Entails", (_role("premise", IN, ["Literal"], 1, None), _role("rule", IN, ["Rule"]), _role("conclusion", OUT, ["Literal"]))),
    RelationSpec("ProvedBy", (_role("theorem", IN, ["LeanTheorem"], 1, None), _role("audit", IN, ["LeanAudit"], 0, 1, True),
                              _role("proved", OUT, ["Rule", "Witness"]))),
    RelationSpec("Witnesses", (_role("witness", IN, ["Witness"]), _role("holds", OUT, ["Literal"], 1, None))),
    RelationSpec("Contradicts", (_role("positive", IN, ["Literal"]), _role("negative", IN, ["Literal"]))),
    RelationSpec("Poses", (_role("hypothesis", IN, ["Hypothesis"]), _role("assumes", IN, ["Literal"], 0, None), _role("claim", OUT, ["Literal"]))),
    RelationSpec("Judges", (_role("hypothesis", IN, ["Hypothesis"]), _role("corpus", IN, ["Corpus"], 1, 1, True),
                            _role("rule", IN, ["Rule"], 0, None), _role("witness", IN, ["Witness"], 0, None),
                            _role("measurement", IN, ["Measurement"], 0, None), _role("verdict", OUT, ["Verdict"], 1, 1, True))),
    RelationSpec("Revives", (_role("verdict", IN, ["Verdict"]), _role("change", IN, ["Literal"], 1, None),
                             _role("rule", IN, ["Rule"], 0, None), _role("witness", IN, ["Witness"], 0, None),
                             _role("claim", OUT, ["Literal"]))),
    RelationSpec("Decides", (_role("condition", IN, ["Literal"], 1, None), _role("hypothesis", OUT, ["Hypothesis"]))),
    RelationSpec("Measures", (_role("snapshot", IN, ["Snapshot", "Evidence"], 1, 1, True), _role("measurement", OUT, ["Measurement"]))),
    RelationSpec("Asserts", (_role("measurement", IN, ["Measurement"]), _role("literal", OUT, ["Literal"]))),
    RelationSpec("Concerns", (_role("measurement", IN, ["Measurement"]), _role("subject", OUT, ["Family", "Cell"], 1, None))),
    RelationSpec("InCell", (_role("checkpoint", IN, ["Checkpoint"], 1, None), _role("cell", OUT, ["Cell"]))),
    RelationSpec("OfFamily", (_role("cell", IN, ["Cell"]), _role("family", OUT, ["Family"]))),
    RelationSpec("Trajectory", (_role("cell", IN, ["Cell"], 1, None), _role("family", OUT, ["Family"]))),
    RelationSpec("Near", (_role("a", IN, ["Checkpoint"]), _role("b", IN, ["Checkpoint"]))),
    RelationSpec("Charted", (_role("snapshot", IN, ["Snapshot"], 1, 1, True), _role("checkpoint", OUT, ["Checkpoint"], 1, None))),
    RelationSpec("Forecasts", (_role("snapshot", IN, ["Snapshot"], 1, 1, True), _role("family", IN, ["Family"]),
                               _role("rule", IN, ["Rule"], 0, None), _role("forecast", OUT, ["Forecast"]))),
    RelationSpec("Objects", (_role("objection", IN, ["Objection"]),
                             _role("target", OUT, ["Rule", "Witness", "Hypothesis", "LeanTheorem", "File"], 1, None))),
)
_ROLE_ORDER = {spec.kind: {r.name: i for i, r in enumerate(spec.roles)} for spec in RELATIONS}
KINDS = frozenset({
    "Literal", "Rule", "Witness", "LeanTheorem", "LeanAudit", "Hypothesis", "Verdict", "Measurement", "Evidence", "Corpus",
    "Snapshot", "Checkpoint", "Cell", "Family", "Forecast", "Objection", "File",
})
# Panel dispositions that leave the objection standing: retrieval surfaces these as open threats.
OPEN_BUCKETS = frozenset({"partial", "deferred", "acknowledged"})


def knowledge_schema(base: GraphSchema | None = None) -> GraphSchema:
    schema = base or GraphSchema.default()
    for spec in RELATIONS:
        schema = schema.with_relation(spec)
    return schema


# -- building ----------------------------------------------------------------------------------------------------


def _literal_nodes(graph: KnowledgeGraph, corpus: Corpus) -> None:
    for atom in sorted(corpus.atoms.values(), key=lambda a: a.name):
        for positive in (True, False):
            literal = Literal(atom.name, positive)
            graph.add_node(Node(lit_id(literal), "Literal", {
                "literal": str(literal), "atom": atom.name, "polarity": "pos" if positive else "neg", "atom_kind": atom.kind,
                "text": atom.text if positive else f"not: {atom.text}",
            }))
        graph.add_edge(Edge(f"contradicts/{safe(atom.name)}", "Contradicts", (
            (IN, "positive", lit_id(Literal(atom.name))), (IN, "negative", lit_id(Literal(atom.name, False))))))


def _lean_nodes(graph: KnowledgeGraph, corpus: Corpus, lean_evidence: Mapping[str, Any] | None) -> str | None:
    audit = None
    if lean_evidence:
        # wall-clock timing differs between identical audits; keep it in the evidence file, out of the graph digest
        stable = {k: v for k, v in lean_evidence.items() if k != "seconds"}
        audit = "lean-audit/" + str(stable.get("audit_sha256") or canonical.digest(decimalize(stable)))[:16]
        graph.add_node(Node(audit, "LeanAudit", {
            "ok": bool(stable.get("ok")), "fixtures_all_rejected": bool(stable.get("fixtures_all_rejected")),
            "theorems": len(stable.get("theorems", {})),
        }, stable, "knowledge.lean-axioms/1"))
    owner = {}
    for file, info in (lean_evidence or {}).get("sources", {}).items():
        for name in info["theorems"]:
            owner[name] = (file, info["sha256"])

    def theorem(name: str, status: str) -> str:
        qualified = f"{corpus.namespace}.{name}" if corpus.namespace else name
        file, sha = owner.get(qualified, (None, None))
        node_id = f"lean/{safe(qualified)}"
        graph.add_node(Node(node_id, "LeanTheorem", {"name": qualified, "status": status, "file": file, "source_sha256": sha}))
        return node_id

    for rule in corpus.rules:
        if rule.lean:
            ids = [theorem(n, rule.lean_status.get(n, "no_evidence")) for n in rule.lean]
            inc = [(IN, "theorem", t) for t in ids] + ([(IN, "audit", audit)] if audit else []) + [(OUT, "proved", f"rule/{safe(rule.id)}")]
            graph.add_edge(Edge(f"proved/{safe(rule.id)}", "ProvedBy", tuple(inc), {"status": rule.status}))
    for w in corpus.witnesses:
        ids = [theorem(n, "proved" if w.status == "proved" else "unproved") for n in w.lean]
        inc = [(IN, "theorem", t) for t in ids] + ([(IN, "audit", audit)] if audit else []) + [(OUT, "proved", f"witness/{safe(w.id)}")]
        graph.add_edge(Edge(f"proved/{safe(w.id)}", "ProvedBy", tuple(inc), {"status": w.status}))
    return audit


def _measured_key(row: Mapping[str, Any]) -> str:
    return json.dumps([row["source"], row.get("scope"), row["literal"], row.get("evidence")], ensure_ascii=False)


def _verdict_edges(graph: KnowledgeGraph, corpus: Corpus, v: Verdict, corpus_id: str, measured: Mapping[str, str]) -> None:
    h = corpus.hypothesis(v.hypothesis)
    hid, vid = f"hyp/{safe(h.id)}", f"verdict/{safe(h.id)}"
    document = v.to_dict(corpus)
    graph.add_node(Node(vid, "Verdict", {
        "hypothesis": h.id, "status": v.status, "strength": v.strength, "pruning": v.pruning, "reason": v.reason,
    }, document, "knowledge.verdict/1"))
    rules = list(dict.fromkeys(_refs(document, "rule")))
    witnesses = [v.witness] if v.witness else []
    witnesses += list(_refs(document, "witness"))
    keys = [_measured_key(m) for m in v.measurements]
    used = [measured[k] for k in keys if k in measured]
    inc = [(IN, "hypothesis", hid), (IN, "corpus", corpus_id)]
    inc += [(IN, "rule", f"rule/{safe(r)}") for r in rules]
    inc += [(IN, "witness", f"witness/{safe(w)}") for w in dict.fromkeys(witnesses)]
    inc += [(IN, "measurement", m) for m in dict.fromkeys(used)]
    inc += [(OUT, "verdict", vid)]
    graph.add_edge(Edge(f"judges/{safe(h.id)}", "Judges", tuple(inc), {"status": v.status}))

    claim = lit_id(h.claim)
    for i, route in enumerate(v.revival):
        change = route.get("negate") or route.get("assume")
        changed = lit(change).negate() if "negate" in route else lit(change)
        r_rules = list(dict.fromkeys([*_refs(route.get("proof", {}), "rule"), *route.get("by", ())]))
        r_inc = [(IN, "verdict", vid), (IN, "change", lit_id(changed))]
        r_inc += [(IN, "rule", f"rule/{safe(r)}") for r in r_rules]
        r_witnesses = [route[k] for k in ("witness", "excludes_witness") if route.get(k)]
        r_inc += [(IN, "witness", f"witness/{safe(w)}") for w in dict.fromkeys(r_witnesses)]
        r_inc.append((OUT, "claim", claim))
        attrs = {"status": route["status"], "change": f"{'negate' if 'negate' in route else 'assume'} {change}"}
        if route.get("requires"):
            attrs["requires"] = route["requires"]
        graph.add_edge(Edge(f"revives/{safe(h.id)}/{i}", "Revives", tuple(r_inc), attrs))

    keys = (("kill", "killable_by"), ("support", "supportable_by"), ("argued_kill", "argued_killable_by"))
    if v.per_scope:
        # the top-level lists aggregate the scopes; emitting them too would drop which scope a route decides
        routes = [(effect, label, r) for label, entry in sorted(v.per_scope.items()) for effect, key in keys for r in entry.get(key, [])]
    else:
        routes = [(effect, None, r) for effect, key in keys for r in getattr(v, key)]
    seen = set()
    for effect, scope, route in routes:
        key = (effect, scope, tuple(route))
        if key in seen:
            continue
        seen.add(key)
        inc = tuple((IN, "condition", lit_id(c)) for c in route) + ((OUT, "hypothesis", hid),)
        digest = hashlib.sha256(json.dumps([effect, scope, route], ensure_ascii=False).encode()).hexdigest()[:12]
        attrs = {"effect": effect, "conditions": list(route), **({"scope": scope} if scope is not None else {})}
        graph.add_edge(Edge(f"decides/{safe(h.id)}/{effect}/{digest}", "Decides", inc, attrs))


def _refs(document: Any, via: str) -> Iterable[str]:
    """Rule or witness ids a verdict document's proof trees (top level and per scope) rest on."""
    if isinstance(document, dict):
        if document.get("via") == via:
            yield document["ref"]
        for p in document.get("premises", ()):
            yield from _refs(p, via)
        if "proof" in document:
            yield from _refs(document["proof"], via)
        for entry in document.get("per_scope", {}).values():
            yield from _refs(entry.get("proof", {}), via)


def _scope_subjects(scope: str, families: set[str]) -> list[str]:
    """``deep`` -> family; ``deep~shallow`` -> both families; ``deep~shallow@48`` -> both cells at width 48."""
    if not scope or scope == "*":
        return []
    names, _, width = scope.partition("@")
    out = []
    for name in names.split("~"):
        if name in families:
            out.append(f"cell/{safe(name)}/{width}" if width else f"family/{safe(name)}")
    return out


def _manifold(graph: KnowledgeGraph, snapshot: Mapping[str, Any]) -> tuple[str, set[str]]:
    snap_id = f"snapshot/{safe(snapshot['scope'])}"
    graph.add_node(Node(snap_id, "Snapshot", {"scope": snapshot["scope"], "schema": snapshot["schema"]}, snapshot, snapshot["schema"]))
    dims = {d["id"]: d for d in snapshot.get("dimension", ())}
    cells: dict[tuple[str, int], list[str]] = {}
    for c in snapshot["checkpoints"]:
        d = dims.get(c["id"], {})
        node_id = f"ckpt/{safe(c['id'])}"
        graph.add_node(Node(node_id, "Checkpoint", {
            "family": c["family"], "width": c["width"], "seed": c["seed"], "drift_rms": c["drift_rms"], "mds": list(c["mds"]),
            "ambient": d.get("ambient"), "numerical_rank": d.get("numerical_rank"),
            "participation_ratio": d.get("participation_ratio"), "twonn": d.get("twonn"),
        }))
        cells.setdefault((c["family"], c["width"]), []).append(node_id)
    graph.add_edge(Edge(f"charted/{safe(snapshot['scope'])}", "Charted",
                        ((IN, "snapshot", snap_id), *((OUT, "checkpoint", f"ckpt/{safe(c['id'])}") for c in snapshot["checkpoints"]))))
    families = sorted({f for f, _ in cells})
    for f in families:
        graph.add_node(Node(f"family/{safe(f)}", "Family", {"family": f, "scope": snapshot["scope"]}))
    centroids = {}
    for f, rows in snapshot.get("trajectories", {}).items():
        for row in rows:
            centroids[(f, row["width"])] = list(row["centroid"])
    for (f, w), members in sorted(cells.items()):
        cell = f"cell/{safe(f)}/{w}"
        graph.add_node(Node(cell, "Cell", {"family": f, "width": w, "seeds": len(members), "centroid": centroids.get((f, w))}))
        graph.add_edge(Edge(f"incell/{safe(f)}/{w}", "InCell", (*((IN, "checkpoint", m) for m in members), (OUT, "cell", cell))))
        graph.add_edge(Edge(f"offamily/{safe(f)}/{w}", "OfFamily", ((IN, "cell", cell), (OUT, "family", f"family/{safe(f)}"))))
    for f in families:
        widths = sorted(w for g, w in cells if g == f)
        graph.add_edge(Edge(f"trajectory/{safe(f)}", "Trajectory", (
            *((IN, "cell", f"cell/{safe(f)}/{w}") for w in widths), (OUT, "family", f"family/{safe(f)}")), {"widths": widths}))
    ids, matrix = snapshot["distance"]["ids"], snapshot["distance"]["matrix"]
    pairs = set()
    for i, row in enumerate(matrix):
        order = sorted((float(x), j) for j, x in enumerate(row) if j != i)[:NEAREST]
        for _, j in order:
            pairs.add((min(i, j), max(i, j)))
    for i, j in sorted(pairs):
        graph.add_edge(Edge(f"near/{safe(ids[i])}/{safe(ids[j])}", "Near", (
            (IN, "a", f"ckpt/{safe(ids[i])}"), (IN, "b", f"ckpt/{safe(ids[j])}")), {"procrustes": matrix[i][j]}))
    _forecasts(graph, snapshot, snap_id)
    return snap_id, set(families)


def _forecasts(graph: KnowledgeGraph, snapshot: Mapping[str, Any], snap_id: str) -> None:
    """Width extrapolations with their T3b error band, as nodes an MSP planner can retrieve and must respect."""
    for quantity in ("seed_dispersion", "treatment_drift"):
        for family, entry in sorted(snapshot.get(quantity, {}).items()):
            if f"family/{safe(family)}" not in graph.nodes:
                continue
            for k, band in enumerate(entry.get("bands", ())):
                envelope = band.get("envelope") or "not_estimated"
                conditional = envelope == "estimated"
                node_id = f"forecast/{quantity}/{safe(family)}/{band['target_width']}"
                graph.add_node(Node(node_id, "Forecast", {
                    "quantity": quantity, "family": family, "target_width": band["target_width"],
                    "observed_widths": entry.get("widths"), "prediction": band.get("prediction"),
                    "linear_log_prediction": band.get("linear_log_prediction"), "curvature": band.get("curvature"),
                    "lower_log_error": band.get("two_point_minimax_lower_log"), "upper_log_error": band.get("interpolant_upper_log"),
                    # no band is certified: an estimated M gives a bar conditional on M really bounding the curvature
                    "bounded": False, "conditional_bound": conditional, "envelope": envelope, "status": band.get("status"),
                    "evidence": f"/{quantity}/{family}/bands/{k}", "certified": False,
                    "M_source": ("estimated: 2 * max |second divided difference| of log value over the observed log widths; "
                                 "not a proved bound on the true curvature through the target") if conditional else None,
                }))
                # neither curvature premise is established without an envelope: R.T3b_upper would give a bar
                # under some bound M, R.T3b_none denies one only if the admissible curvature is unbounded
                rules = ["R.T3b_minimax", "R.T3b_upper", "R.T3b_exact"] if conditional else ["R.T3b_upper", "R.T3b_none"]
                premise = ("prior.curvature_bound with an estimated M (not certified)" if conditional else
                           "none established: R.T3b_upper needs prior.curvature_bound, R.T3b_none needs prior.curvature_unbounded")
                inc = [(IN, "snapshot", snap_id), (IN, "family", f"family/{safe(family)}")]
                inc += [(IN, "rule", f"rule/{r}") for r in rules if f"rule/{r}" in graph.nodes]
                graph.add_edge(Edge(f"forecasts/{quantity}/{safe(family)}/{band['target_width']}", "Forecasts",
                                    (*inc, (OUT, "forecast", node_id)), {"premise": premise}))


def build_graph(
    corpus: Corpus, verdicts: Sequence[Verdict], measurements: Sequence[Mapping[str, Any]] = (), *,
    snapshot: Mapping[str, Any] | None = None, lean_evidence: Mapping[str, Any] | None = None,
    corpus_document: Mapping[str, Any] | None = None, dispositions: Sequence[Mapping[str, Any]] = (),
) -> KnowledgeGraph:
    graph = KnowledgeGraph({"corpus_sha256": corpus.source_sha256, "lean_ok": corpus.lean_ok, "namespace": corpus.namespace})
    corpus_id = f"corpus/{corpus.source_sha256[:16]}"
    document = corpus_document if corpus_document is not None else {"corpus_sha256": corpus.source_sha256}
    graph.add_node(Node(corpus_id, "Corpus", {"sha256": corpus.source_sha256, "lean_ok": corpus.lean_ok, "namespace": corpus.namespace},
                        document, "knowledge.corpus/1"))
    _literal_nodes(graph, corpus)
    for rule in corpus.rules:
        graph.add_node(Node(f"rule/{safe(rule.id)}", "Rule", {
            "rule": rule.id, "status": rule.status, "statement": rule.statement, "informal": rule.informal,
            "premises": [str(p) for p in rule.premises], "conclusion": str(rule.conclusion), "lean": list(rule.lean),
        }))
        graph.add_edge(Edge(f"entails/{safe(rule.id)}", "Entails", (
            *((IN, "premise", lit_id(p)) for p in rule.premises), (IN, "rule", f"rule/{safe(rule.id)}"),
            (OUT, "conclusion", lit_id(rule.conclusion))), {"status": rule.status}))
    for w in corpus.witnesses:
        graph.add_node(Node(f"witness/{safe(w.id)}", "Witness", {
            "witness": w.id, "status": w.status, "statement": w.statement, "note": w.note, "lean": list(w.lean),
            "holds": sorted(str(x) for x in w.holds),
        }))
        graph.add_edge(Edge(f"witnesses/{safe(w.id)}", "Witnesses", (
            (IN, "witness", f"witness/{safe(w.id)}"), *((OUT, "holds", lit_id(x)) for x in sorted(w.holds, key=str)))))
    _lean_nodes(graph, corpus, lean_evidence)
    for h in corpus.hypotheses:
        graph.add_node(Node(f"hyp/{safe(h.id)}", "Hypothesis", {
            "hypothesis": h.id, "form": h.form, "origin": h.origin, "text": h.text, "claim": str(h.claim),
            "assumes": [str(a) for a in h.assumes], "data_scope": h.data_scope, "scopes": list(h.scopes), "note": h.note,
        }))
        graph.add_edge(Edge(f"poses/{safe(h.id)}", "Poses", (
            (IN, "hypothesis", f"hyp/{safe(h.id)}"), *((IN, "assumes", lit_id(a)) for a in h.assumes),
            (OUT, "claim", lit_id(h.claim)))))

    families: set[str] = set()
    snap_id = None
    if snapshot is not None:
        snap_id, families = _manifold(graph, snapshot)
    measured: dict[str, str] = {}
    evidence_nodes: dict[str, str] = {}
    for row in measurements:
        source = row["source"]
        if snap_id is not None and source == "geometry-snapshot.json":
            container = snap_id
        else:
            container = evidence_nodes.setdefault(source, f"evidence/{safe(source)}")
            graph.add_node(Node(container, "Evidence", {"file": source}, {"file": source}, "knowledge.evidence-ref/1"))
        mid = measurement_id(row)
        graph.add_node(Node(mid, "Measurement", {
            "literal": row["literal"], "scope": row["scope"], "evidence": row["evidence"], "detail": row.get("detail", ""), "source": source,
        }))
        graph.add_edge(Edge(f"measures/{mid}", "Measures", ((IN, "snapshot", container), (OUT, "measurement", mid))))
        graph.add_edge(Edge(f"asserts/{mid}", "Asserts", ((IN, "measurement", mid), (OUT, "literal", lit_id(lit(row["literal"]))))))
        literal_scope = lit(row["literal"]).scope or ""
        subjects = [s for s in _scope_subjects(literal_scope, families) if s in graph.nodes]
        if subjects:
            graph.add_edge(Edge(f"concerns/{mid}", "Concerns", ((IN, "measurement", mid), *((OUT, "subject", s) for s in subjects))))
        measured[_measured_key(row)] = mid
    used_by_source: dict[str, set[str]] = {}
    for v in verdicts:
        _verdict_edges(graph, corpus, v, corpus_id, measured)
        for m in v.measurements:
            for path in provenance(m["source"]):
                used_by_source.setdefault(path, set()).add(f"hyp/{safe(v.hypothesis)}")
    for document in dispositions:
        _objections(graph, corpus, document, used_by_source)
    return graph


def _objection_target(graph: KnowledgeGraph, corpus: Corpus, ref: str) -> str | None:
    if ref.startswith("lean:"):
        name = ref[5:]
        node_id = f"lean/{safe(f'{corpus.namespace}.{name}' if corpus.namespace else name)}"
    else:
        prefix = {"R.": "rule/", "W.": "witness/", "H.": "hyp/"}.get(ref[:2])
        node_id = f"{prefix}{safe(ref)}" if prefix else None
    return node_id if node_id in graph.nodes else None


EVIDENCE_PREFIX = "evidence/knowledge/"
_PRODUCERS = {"geometry-snapshot.json": ("src/cognitive_core/knowledge/geometry.py",)}


def provenance(source: str) -> list[str]:
    """Repo paths a measurement read from evidence file ``source`` depends on: the file itself, the code that derives
    literals from it, and for a sealed result its seal and results files. Paths assume the default evidence
    directory; a measurement loaded from another directory is attributed to the same-named repo files."""
    paths = [EVIDENCE_PREFIX + source, *_PRODUCERS.get(source, ())]
    if source.endswith(".measurements.json"):
        stem = source[: -len(".measurements.json")]
        paths += [f"{EVIDENCE_PREFIX}{stem}.json", f"{EVIDENCE_PREFIX}{stem}.results.json"]
    return paths


def _artifact_targets(graph: KnowledgeGraph, ref: str, used_by_source: Mapping[str, set[str]]) -> list[str]:
    """A file ref becomes a File node; an evidence file (or the code deriving literals from it) also reaches every
    hypothesis judged by a measurement that depends on it, so objections to that evidence surface when the
    hypothesis is retrieved. Refs are matched by full repo path, so same-named files in other directories do not."""
    if "/" not in ref and "." not in ref:
        return []
    node_id = f"file/{safe(ref)}"  # 'artifact/' ids and the 'Artifact' kind are reserved by the cognitive_core graph store
    if node_id not in graph.nodes:
        graph.add_node(Node(node_id, "File", {"path": ref}))
    return [node_id, *sorted(t for t in used_by_source.get(ref, ()) if t in graph.nodes)]


def _objections(graph: KnowledgeGraph, corpus: Corpus, document: Mapping[str, Any],
                used_by_source: Mapping[str, set[str]] | None = None) -> None:
    panel = document.get("panel", "")
    for e in document["entries"]:
        oid = f"objection/{safe(e['id'])}"
        targets = []
        for r in e["refs"]:
            t = _objection_target(graph, corpus, r)
            if t:
                targets.append(t)
            elif not r.startswith("lean:") and r[:2] not in ("R.", "W.", "H."):
                targets += _artifact_targets(graph, r, used_by_source or {})
        targets = list(dict.fromkeys(targets))
        # an objection reaching no hypothesis, rule, witness or theorem is about the engine or tooling as a whole
        scoped = any(graph.nodes[t].kind in ("Hypothesis", "Rule", "Witness", "LeanTheorem") for t in targets)
        graph.add_node(Node(oid, "Objection", {
            "objection": e["id"], "claim": e["claim"], "models": e["models"], "mechanism": e["mechanism"], "bucket": e["bucket"],
            "reason": e["reason"], "refs": list(e["refs"]), "open": e["bucket"] in OPEN_BUCKETS, "panel": panel,
            "agreement": e.get("agreement", "AGREED"), "scope": "targeted" if scoped else "global",
        }))
        if targets:
            graph.add_edge(Edge(f"objects/{safe(e['id'])}", "Objects", ((IN, "objection", oid), *((OUT, "target", t) for t in targets)),
                                {"bucket": e["bucket"]}))


# -- ingest ------------------------------------------------------------------------------------------------------


def _key(kind: str, item_id: str) -> str:
    return f"kg.{kind}.{hashlib.sha256(item_id.encode()).hexdigest()[:48]}"


def ingest(graph: KnowledgeGraph, store: Any) -> dict[str, int]:
    """Write the graph into an ExperimentStore opened with :func:`knowledge_schema`. Replaying the same graph is a
    no-op (stable idempotency keys); a changed graph is rejected by the ledger rather than silently merged."""
    for node in sorted(graph.nodes.values(), key=lambda n: n.id):
        artifact = None
        if node.document is not None:
            artifact = store.artifacts.put_json(node.document, schema=node.document_schema)
        attributes = {k: v for k, v in node.attributes.items() if v is not None}
        store.graph.declare_entity(node.id, node.kind, artifact=artifact, attributes=attributes, idempotency_key=_key("e", node.id))
    for edge in sorted(graph.edges.values(), key=lambda e: e.id):
        store.graph.assert_relation(edge.id, edge.kind, list(edge.incidences), attributes=edge.attributes,
                                    idempotency_key=_key("r", edge.id))
    return {"entities": len(graph.nodes), "relations": len(graph.edges)}


def graph_from_store(store: Any) -> KnowledgeGraph:
    """Rebuild the graph from the store alone (documents re-read and digest-checked from the artifact store)."""
    from ..artifacts import ArtifactRef

    snapshot = store.graph.snapshot()
    graph = KnowledgeGraph()
    for entity in sorted(snapshot.entities, key=lambda e: e["entity_id"]):
        if entity["entity_kind"] not in KINDS:
            continue
        document = schema = None
        if entity.get("artifact"):
            ref = ArtifactRef.from_dict(entity["artifact"])
            document, schema = store.artifacts.read_json(ref), ref.schema
        graph.add_node(Node(entity["entity_id"], entity["entity_kind"], dict(entity.get("attributes") or {}), document, schema))
        if entity["entity_kind"] == "Corpus":
            a = entity["attributes"]
            graph.meta = {"corpus_sha256": a["sha256"], "lean_ok": a["lean_ok"], "namespace": a.get("namespace", "")}
    for relation in sorted(snapshot.relations, key=lambda r: r["relation_id"]):
        if relation["relation_kind"] not in _ROLE_ORDER:
            continue
        order = _ROLE_ORDER[relation["relation_kind"]]
        incidences = sorted(relation["incidences"], key=lambda i: (order[i["role"]], i["ordinal"]))
        graph.add_edge(Edge(relation["relation_id"], relation["relation_kind"],
                            tuple((i["direction"], i["role"], i["entity_id"]) for i in incidences), dict(relation.get("attributes") or {})))
    return graph


__all__ = [
    "Edge", "KINDS", "KnowledgeGraph", "NEAREST", "Node", "RELATIONS", "SCHEMA", "build_graph", "capped", "decimalize",
    "graph_from_store", "ingest", "knowledge_schema", "lit_id", "measurement_id", "safe",
]
