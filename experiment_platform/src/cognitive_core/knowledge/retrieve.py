"""kgRAG over the knowledge hypergraph: lexical seeding, role-aware expansion, and a cited context pack.

Retrieval never upgrades a claim. Each item carries the status the logic layer gave it (a hypothesis's verdict, a rule's
proof status, a measurement's dataset scope) and the citations that back it: rule ids with their Lean theorem names,
witness ids, and ``file#json-pointer`` evidence. A consumer (an MSP writer, a planner, an LLM) may only treat as
established what those citations establish.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .graph_build import KnowledgeGraph, Node

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from in is it of on or that the this to with not".split())
SEARCHABLE = ("Hypothesis", "Rule", "Witness", "Literal", "Measurement", "Forecast", "LeanTheorem", "Family", "Checkpoint",
              "Objection")
SKIP = frozenset({"Corpus", "Snapshot", "LeanAudit", "Evidence", "File"})  # containers: cited, not expanded into

# Which relations to follow from a node of each kind, and which roles of that relation to collect.
EXPAND: dict[str, dict[str, tuple[str, ...] | None]] = {
    "Hypothesis": {"Poses": None, "Judges": None, "Decides": ("condition",), "Objects": ("objection",)},
    "Verdict": {"Judges": None, "Revives": None},
    "Rule": {"Entails": None, "ProvedBy": ("theorem",), "Objects": ("objection",)},
    "Literal": {"Entails": None, "Asserts": ("measurement",), "Poses": ("hypothesis",), "Witnesses": ("witness",), "Contradicts": None},
    "Witness": {"Witnesses": None, "ProvedBy": ("theorem",), "Objects": ("objection",)},
    "Measurement": {"Asserts": None, "Concerns": None},
    "LeanTheorem": {"ProvedBy": ("proved",), "Objects": ("objection",)},
    "Objection": {"Objects": ("target",)},
    "Checkpoint": {"InCell": ("cell",), "Near": None},
    "Cell": {"OfFamily": None, "Concerns": ("measurement",)},
    "Family": {"Trajectory": None, "Forecasts": ("forecast",), "Concerns": ("measurement",)},
    "Forecast": {"Forecasts": None},
}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _searchable_text(node: Node) -> str:
    parts = [node.id]
    for key, value in node.attributes.items():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            parts.extend(value)
    return " ".join(parts)


class Index:
    """BM25 over node text. Deterministic: ties break on node id."""

    def __init__(self, graph: KnowledgeGraph, kinds: Iterable[str] = SEARCHABLE, k1: float = 1.2, b: float = 0.75) -> None:
        self.graph, self.k1, self.b = graph, k1, b
        self.docs = {n.id: Counter(tokens(_searchable_text(n))) for n in graph.nodes.values() if n.kind in set(kinds)}
        self.lengths = {i: sum(c.values()) for i, c in self.docs.items()}
        self.avg = (sum(self.lengths.values()) / len(self.lengths)) if self.lengths else 1.0
        df: Counter[str] = Counter()
        for c in self.docs.values():
            df.update(c.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 6, kinds: Iterable[str] | None = None) -> list[tuple[float, str]]:
        wanted = set(kinds) if kinds else None
        terms = tokens(query)
        scored = []
        for node_id, counts in self.docs.items():
            if wanted and self.graph.nodes[node_id].kind not in wanted:
                continue
            score = 0.0
            for t in terms:
                f = counts.get(t, 0)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[node_id] / self.avg))
            if score > 0:
                scored.append((round(score, 9), node_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:k]


def expand(graph: KnowledgeGraph, seeds: Iterable[str], hops: int = 1, budget: int = 40) -> list[tuple[str, int]]:
    """Breadth-first along the role table above; returns (node id, distance) in visit order, seeds first."""
    order: list[tuple[str, int]] = []
    seen: set[str] = set()
    frontier = [s for s in seeds if s in graph.nodes]
    for s in frontier:
        seen.add(s)
        order.append((s, 0))
    for depth in range(1, hops + 1):
        nxt: list[str] = []
        for node_id in frontier:
            rules = EXPAND.get(graph.nodes[node_id].kind, {})
            for edge in sorted(graph.incident(node_id), key=lambda e: e.id):
                if edge.kind not in rules:
                    continue
                roles = rules[edge.kind]
                for _, role, other in edge.incidences:
                    if other in seen or (roles is not None and role not in roles) or graph.nodes[other].kind in SKIP:
                        continue
                    seen.add(other)
                    nxt.append(other)
                    order.append((other, depth))
                    if len(order) >= budget:
                        return order
        frontier = nxt
    return order


def _lean(graph: KnowledgeGraph, node_id: str) -> list[str]:
    edge = graph.edges.get("proved/" + node_id.split("/", 1)[1])
    return [graph.nodes[t].attributes["name"] for t in edge.nodes("theorem")] if edge else []


@dataclass
class Item:
    id: str
    kind: str
    distance: int
    text: str
    status: str | None = None
    cites: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {"id": self.id, "kind": self.kind, "distance": self.distance, "text": self.text}
        if self.status:
            out["status"] = self.status
        if self.cites:
            out["cites"] = self.cites
        return out


def engine_wide_threats(graph: KnowledgeGraph) -> list[str]:
    """Open objections that reach no hypothesis, rule, witness or theorem: they concern the engine, retrieval or
    tooling, so they bear on every verdict rather than on one."""
    return sorted(n.attributes["objection"] for n in graph.of_kind("Objection")
                  if n.attributes["open"] and n.attributes.get("scope") == "global")


def open_threats(graph: KnowledgeGraph, hyp_id: str, include_global: bool = False, via: str = "Judges") -> list[str]:
    """Open objections on the node, and on the rules and witnesses its ``via`` edges cite (tagged 'via'): a
    hypothesis's verdict (Judges) or a forecast's error-band rules (Forecasts). With ``include_global``, also the
    engine-wide ones (tagged 'engine-wide')."""
    def on(target: str) -> list[str]:
        return [graph.nodes[o].attributes["objection"] for e in graph.incident(target, "Objects")
                for o in e.nodes("objection") if graph.nodes[o].attributes["open"]]
    out = dict.fromkeys(on(hyp_id))
    for e in graph.incident(hyp_id, via):
        for t in [*e.nodes("rule"), *e.nodes("witness")]:
            label = graph.nodes[t].attributes.get("rule") or graph.nodes[t].attributes.get("witness")
            out.update(dict.fromkeys(f"{o} (via {label})" for o in on(t) if o not in out))
    if include_global:
        out.update(dict.fromkeys(f"{o} (engine-wide)" for o in engine_wide_threats(graph)))
    return sorted(out)


def describe(graph: KnowledgeGraph, node_id: str, distance: int = 0) -> Item:
    n = graph.nodes[node_id]
    a = n.attributes
    if n.kind == "Hypothesis":
        v = graph.nodes.get(node_id.replace("hyp/", "verdict/", 1))
        doc = v.document if v else {}
        judges = graph.incident(node_id, "Judges")
        rules = [graph.nodes[r].attributes["rule"] for e in judges for r in e.nodes("rule")]
        witnesses = [graph.nodes[w].attributes["witness"] for e in judges for w in e.nodes("witness")]
        lean = sorted({x for e in judges for r in [*e.nodes("rule"), *e.nodes("witness")] for x in _lean(graph, r)})
        evidence = [f"{graph.nodes[m].attributes['source']}#{graph.nodes[m].attributes['evidence']}" for e in judges for m in e.nodes("measurement")]
        tag = ", ".join(x for x in (doc.get("strength"), doc.get("pruning")) if x)
        text = f"{a['hypothesis']}: {a['text']} -> {doc.get('status', 'UNJUDGED')}{f' ({tag})' if tag else ''}: {doc.get('reason', '')}"
        revivals = [e.attributes for e in graph.incident(node_id.replace("hyp/", "verdict/", 1), "Revives")]
        if revivals:
            text += " | obstruction lifted by: " + "; ".join(
                f"{r['change']} => {r['status']}" + (" (also needs one of: " + " | ".join(" & ".join(x) for x in r["requires"]) + ")"
                                                     if r.get("requires") else "") for r in revivals)
        if doc.get("killable_by"):
            text += " | killed by any of: " + "; ".join(" & ".join(k) for k in doc["killable_by"][:4])
        threats = open_threats(graph, node_id)
        if threats:
            text += " | open panel threats: " + ", ".join(threats)
        cites = {k: v for k, v in {"rules": rules, "lean": lean, "witnesses": witnesses, "evidence": evidence}.items() if v}
        return Item(node_id, n.kind, distance, text, doc.get("status"), cites)
    if n.kind == "Verdict":
        return Item(node_id, n.kind, distance, f"verdict on {a['hypothesis']}: {a['status']} - {a.get('reason', '')}", a["status"])
    if n.kind == "Rule":
        lean = _lean(graph, node_id)
        text = f"{a['rule']} [{a['status']}]: {' & '.join(a['premises'])} => {a['conclusion']}. {a['statement']}"
        if a.get("informal"):
            text += f" (informal step: {a['informal']})"
        return Item(node_id, n.kind, distance, text, a["status"], {"rules": [a["rule"]], **({"lean": lean} if lean else {})})
    if n.kind == "Witness":
        lean = _lean(graph, node_id)
        text = f"{a['witness']} [{a['status']}]: {a['statement']} Holds together: {', '.join(a['holds'])}."
        return Item(node_id, n.kind, distance, text, a["status"], {"witnesses": [a["witness"]], **({"lean": lean} if lean else {})})
    if n.kind == "Literal":
        return Item(node_id, n.kind, distance, f"{a['literal']} ({a['atom_kind']}): {a['text']}")
    if n.kind == "Measurement":
        text = f"measured {a['literal']} on {a['scope']}: {a.get('detail', '')}"
        return Item(node_id, n.kind, distance, text, "empirical", {"evidence": [f"{a['source']}#{a['evidence']}"]})
    if n.kind == "LeanTheorem":
        return Item(node_id, n.kind, distance, f"Lean theorem {a['name']} ({a.get('file', '?')}): {a['status']}", a["status"],
                    {"lean": [a["name"]]})
    if n.kind == "Forecast":
        conditional = a.get("conditional_bound") is True
        if conditional:
            bounds = (f"NOT CERTIFIED: on log-log axes, taking |f''| <= M with M = {a['curvature']} ({a.get('M_source') or 'estimated'}), "
                      f"every two-point predictor has worst-case log-error >= {a['lower_log_error']} (T3b minimax, Lean-proved for that "
                      f"class); the linear interpolant's error <= {a['upper_log_error']} (T3b upper). Both hold only if the "
                      f"estimated M really bounds the curvature through the target")
        else:
            bounds = (f"no curvature envelope ({a.get('envelope', 'not_estimated')}), so no error bar was established. A finite "
                      f"bar needs a curvature bound M (T3b upper), or a narrower prior such as an affine log-log law. No "
                      f"finite bar exists only if the admissible curves have unbounded curvature, and T3b none proves that only for a "
                      f"class containing every quadratic bump c (x - a)(x - b) through the two observed sizes "
                      f"(prior.curvature_unbounded); status {a.get('status')}")
        text = f"forecast {a['quantity']} for {a['family']} at width {a['target_width']}: {a.get('prediction')}; {bounds}"
        rules = [graph.nodes[r].attributes["rule"] for e in graph.incident(node_id, "Forecasts") for r in e.nodes("rule")]
        lean = sorted({x for r in rules for x in _lean(graph, f"rule/{r}")})
        cites = {"evidence": [f"geometry-snapshot.json#{a['evidence']}"], **({"rules": rules} if rules else {}), **({"lean": lean} if lean else {})}
        # an estimated M makes the band conditional, never a certified bound
        return Item(node_id, n.kind, distance, text, "conditional_bound" if conditional else a.get("envelope", "not_estimated"), cites)
    if n.kind == "Checkpoint":
        text = (f"{node_id}: {a['family']} width {a['width']} seed {a['seed']}; TwoNN {a.get('twonn')}, participation "
                f"{a.get('participation_ratio')}, rank {a.get('numerical_rank')}/{a.get('ambient')}, drift_rms {a['drift_rms']}, chart {a['mds']}")
        return Item(node_id, n.kind, distance, text, "empirical")
    if n.kind == "Objection":
        state = "OPEN THREAT" if a["open"] else "answered"
        support = (f"{a['models']} models agreed" if a.get("agreement", "AGREED") == "AGREED"
                   else "1 model only, kept after a disproof attempt")
        text = (f"panel objection {a['objection']} ({a.get('panel') or 'panel'}; {support}) [{a['bucket']}, {state}]: {a['mechanism']} "
                f"Disposition: {a['reason']}")
        refs = a["refs"]
        cites = {k: v for k, v in {
            "rules": [r for r in refs if r.startswith("R.")], "witnesses": [r for r in refs if r.startswith("W.")],
            "lean": [r[5:] for r in refs if r.startswith("lean:")],
            "evidence": [r for r in refs if not r.startswith(("R.", "W.", "H.", "lean:"))]}.items() if v}
        return Item(node_id, n.kind, distance, text, a["bucket"], cites)
    if n.kind in ("Cell", "Family"):
        return Item(node_id, n.kind, distance, f"{n.kind.lower()} {node_id}: {a}")
    return Item(node_id, n.kind, distance, f"{n.kind} {node_id}")


def recall_at_k(graph: KnowledgeGraph, cases: Sequence[Mapping[str, str]], ks: Sequence[int] = (1, 3, 6), *,
                kinds: Iterable[str] | None = None) -> dict[str, Any]:
    """Share of ``{"query", "expect"}`` cases whose expected node is among the top-k BM25 seeds (no hop expansion)."""
    index = Index(graph)
    kinds = list(kinds) if kinds is not None else None
    ranked = [[h for _, h in index.search(c["query"], k=max(ks), kinds=kinds)] for c in cases]
    return {
        "kinds": kinds, "cases": len(cases),
        "recall": {str(k): round(sum(c["expect"] in r[:k] for c, r in zip(cases, ranked)) / len(cases), 6) for k in ks},
        "misses_at_1": [c["expect"] for c, r in zip(cases, ranked) if c["expect"] not in r[:1]],
    }


def retrieve(graph: KnowledgeGraph, query: str, *, k: int = 6, hops: int = 1, budget: int = 40,
             kinds: Iterable[str] | None = None, index: Index | None = None) -> dict[str, Any]:
    index = index or Index(graph)
    hits = index.search(query, k=k, kinds=kinds)
    order = expand(graph, [h for _, h in hits], hops=hops, budget=budget)
    items = [describe(graph, node_id, d) for node_id, d in order]
    cites: dict[str, set[str]] = {}
    for it in items:
        for key, values in it.cites.items():
            cites.setdefault(key, set()).update(values)
    lines = [f"[{it.kind}{'/' + it.status if it.status else ''}] {it.text}" for it in items]
    lines.append("Only proved rules (with Lean names), witnesses and evidence pointers are established; informal rules are "
                 "cited but unverified; ARGUED / KILLABLE_BY / "
                 "OPEN hypotheses are undecided (ARGUED rests on an informal step and is not pruned), POSSIBLE means a Lean "
                 "model exhibits it, not that it holds, empirical items hold only on their named dataset, informal steps are "
                 "unverified.")
    return {
        "query": query, "graph": graph.meta, "seeds": [{"id": h, "score": s} for s, h in hits],
        "items": [it.to_dict() for it in items], "citations": {k: sorted(v) for k, v in sorted(cites.items())},
        "text": "\n".join(lines),
    }


__all__ = ["EXPAND", "Index", "Item", "SEARCHABLE", "describe", "engine_wide_threats", "expand", "open_threats", "retrieve", "tokens"]
