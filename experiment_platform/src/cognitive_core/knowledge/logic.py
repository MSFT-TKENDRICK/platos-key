"""Horn-rule reasoning over the corpus: proof trees, verdicts, revival routes and experiment deciders.

Scope semantics. A literal without a scope holds in every scope; ``@*`` holds in every scope; ``@s`` holds only
in ``s``. A hypothesis claim is unscoped, or ``@*`` with an explicit list of scopes, and is evaluated separately
in each scope ``s`` with the facts that hold there. Rules are scope-free and fire inside one scope.

Verdict precedence: INCONSISTENT > DEAD > REFUTED > SUPPORTED > POSSIBLE > ARGUED > KILLABLE_BY > OPEN.

Every status above ARGUED is decided by machine-checked rules (plus measurements and Lean witnesses) alone; informal
rules can only produce ARGUED and can never prune, support or make a hypothesis INCONSISTENT.

* INCONSISTENT: the assumptions (and, for instances, the measurements) derive a literal and its negation through
  machine-checked rules. A contradiction that needs an informal step is reported as ``informal_conflicts`` instead.
* DEAD: the assumptions alone (no measurement) derive ¬claim through machine-checked rules, or, for a universal
  claim, a Lean witness satisfies the assumptions and ¬claim. A dead hypothesis carries its proof tree, its strength
  (``formal``, or ``empirical`` when a premise is measured), its pruning class (``a_priori`` when every leaf is a
  design choice or mathematics, ``conditional`` when a leaf is an empirical premise), and its revival routes.
* REFUTED / SUPPORTED: ``instance`` hypotheses, about one dataset, use measurements; or, a priori, the assumptions
  derive the claim through machine-checked rules.
* POSSIBLE: an existential claim exhibited by a Lean witness together with the assumptions (possible, not necessary).
* ARGUED: the only derivation of the claim or of its negation passes through an informal (argued, not machine-checked)
  rule. Informal steps never prune: the verdict keeps the argument (``argues`` names its direction) and lists the
  deciders that would settle the question through machine-checked rules alone.
* KILLABLE_BY: still open, with the smallest sets of design choices or measurements that would decide it through
  machine-checked rules. Sets that would decide it only through an informal step are listed as ``argued_killable_by``
  and never make a hypothesis KILLABLE_BY on their own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

from .corpus import Corpus, Hypothesis, Literal, Rule, Witness, lit

FORMAL = "formal"  # Lean-checked rules over assumed premises only
EMPIRICAL = "empirical"  # Lean-checked rules, but a premise is a measurement on one dataset
INFORMAL = "informal"  # some step is an argued, not machine-checked, rule
_RANK = {FORMAL: 0, EMPIRICAL: 1, INFORMAL: 2}
PRECEDENCE = ("INCONSISTENT", "DEAD", "REFUTED", "SUPPORTED", "POSSIBLE", "ARGUED", "KILLABLE_BY", "OPEN")
UNDECIDED = ("ARGUED", "KILLABLE_BY", "OPEN")
MEASURED = "measured:"


def weakest(strengths: Iterable[str]) -> str:
    return max(strengths, key=_RANK.__getitem__, default=FORMAL)


@dataclass(frozen=True)
class Derivation:
    literal: Literal
    via: str  # given | rule | witness
    ref: str  # source label, rule id or witness id
    premises: tuple["Derivation", ...] = ()
    strength: str = FORMAL

    def leaves(self) -> frozenset[Literal]:
        if self.via == "given":
            return frozenset({self.literal})
        found: set[Literal] = set()
        for p in self.premises:
            found |= p.leaves()
        return frozenset(found)

    def rules_used(self) -> list[str]:
        out = [self.ref] if self.via == "rule" else []
        for p in self.premises:
            out.extend(r for r in p.rules_used() if r not in out)
        return out

    def to_dict(self, corpus: Corpus | None = None) -> dict[str, Any]:
        node: dict[str, Any] = {"literal": str(self.literal), "via": self.via, "ref": self.ref, "strength": self.strength}
        if corpus is not None and self.via == "rule":
            rule = corpus.rule(self.ref)
            node["lean"] = list(rule.lean)
            if rule.informal:
                node["informal"] = rule.informal
        if self.premises:
            node["premises"] = [p.to_dict(corpus) for p in self.premises]
        return node


Facts = dict[Literal, Derivation]


def close(rules: Iterable[Rule], given: Mapping[Literal, str]) -> Facts:
    """Forward chaining to a fixpoint. Formal rules run first, so every fact keeps a formal proof when it has one."""
    rules = tuple(rules)
    facts: Facts = {}
    for literal, source in given.items():
        strength = EMPIRICAL if source.startswith(MEASURED) else FORMAL
        facts[literal.unscoped()] = Derivation(literal.unscoped(), "given", source, (), strength)
    for allowed in (("proved",), ("proved", "informal")):
        changed = True
        while changed:
            changed = False
            for rule in rules:
                if rule.status not in allowed or rule.conclusion in facts:
                    continue
                if all(p in facts for p in rule.premises):
                    premises = tuple(facts[p] for p in rule.premises)
                    own = FORMAL if rule.status == "proved" else INFORMAL
                    strength = weakest([own, *(d.strength for d in premises)])
                    facts[rule.conclusion] = Derivation(rule.conclusion, "rule", rule.id, premises, strength)
                    changed = True
    return facts


def conflicts(facts: Facts) -> list[Literal]:
    return sorted({f if f.positive else f.negate() for f in facts if f.negate() in facts})


def holds_in(literals: Iterable[tuple[Literal, Any]], scope: str | None) -> list[tuple[Literal, Any]]:
    """The scope-free literals that hold in ``scope`` (``None`` = the unscoped question)."""
    out = []
    for literal, meta in literals:
        if literal.scope is None or literal.scope == "*" or (scope is not None and literal.scope == scope):
            out.append((literal.unscoped(), meta))
    return out


def formal_rules(corpus: Corpus) -> list[Rule]:
    """The usable rules whose every step is machine-checked."""
    return [r for r in corpus.usable_rules() if r.status == "proved"]


def needs(
    corpus: Corpus, target: Literal, facts: Facts, *, depth: int = 3, limit: int = 8, rules: Sequence[Rule] | None = None
) -> list[frozenset[Literal]]:
    """Minimal sets of design choices or measurements whose addition would derive ``target`` (verified by closure).
    A set is rejected only if it introduces a conflict; conflicts the given facts already have under ``rules`` (possible
    for informal rules) are reported elsewhere and do not hide every route."""
    rules = corpus.usable_rules() if rules is None else rules

    def go(t: Literal, d: int, path: frozenset[Literal]) -> list[frozenset[Literal]]:
        if t in facts:
            return [frozenset()]
        if t.negate() in facts or t in path:
            return []
        alts: list[frozenset[Literal]] = []
        if corpus.kind(t) != "math":
            alts.append(frozenset({t}))
        if d > 0:
            for rule in rules:
                if rule.conclusion != t:
                    continue
                parts = [go(p, d - 1, path | {t}) for p in rule.premises]
                if any(not p for p in parts):
                    continue
                for combo in product(*parts):
                    alts.append(frozenset().union(*combo))
                    if len(alts) > limit * 8:
                        break
        return alts

    candidates = {a for a in go(target, depth, frozenset()) if not any(x.negate() in a for x in a)}
    given = {f.literal: f.ref for f in facts.values() if f.via == "given"}
    base = set(conflicts(close(rules, given)))
    verified = []
    for alt in candidates:
        trial = close(rules, {**given, **{x: "added" for x in alt}})
        if target in trial and not set(conflicts(trial)) - base:
            verified.append(alt)
    minimal = [a for a in verified if not any(b < a for b in verified)]
    return sorted(minimal, key=lambda s: (len(s), sorted(map(str, s))))[:limit]


@dataclass
class Verdict:
    hypothesis: str
    status: str
    claim: str
    form: str
    strength: str | None = None
    pruning: str | None = None
    proof: Derivation | None = None
    witness: str | None = None
    argues: str | None = None  # ARGUED only: the literal an informal argument derives (the claim or its negation)
    per_scope: dict[str, dict[str, Any]] = field(default_factory=dict)
    revival: list[dict[str, Any]] = field(default_factory=list)
    killable_by: list[list[str]] = field(default_factory=list)
    supportable_by: list[list[str]] = field(default_factory=list)
    measurements: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    informal_conflicts: list[str] = field(default_factory=list)
    argued_killable_by: list[list[str]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self, corpus: Corpus | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hypothesis": self.hypothesis, "status": self.status, "claim": self.claim, "form": self.form, "reason": self.reason,
        }
        for key in ("strength", "pruning", "witness", "argues"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.proof is not None:
            out["proof"] = self.proof.to_dict(corpus)
            out["rules_used"] = self.proof.rules_used()
            out["leaves"] = sorted(map(str, self.proof.leaves()))
        for key in ("per_scope", "revival", "killable_by", "supportable_by", "argued_killable_by", "measurements", "conflicts",
                    "informal_conflicts"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out


def _given(assumes: Iterable[Literal], source: str = "assumed") -> dict[Literal, str]:
    return {a: source for a in assumes}


def _witness_for(corpus: Corpus, needed: Iterable[Literal]) -> Witness | None:
    needed = frozenset(needed)
    for w in corpus.usable_witnesses():
        if needed <= w.holds:
            return w
    return None


def _strength(derivation: Derivation) -> str:
    return derivation.strength


def _pruning(corpus: Corpus, leaves: Iterable[Literal]) -> str:
    return "conditional" if any(corpus.kind(l) == "empirical" for l in leaves) else "a_priori"


def _route_status(corpus: Corpus, claim: Literal, given: Mapping[Literal, str], witness_needs: Sequence[Literal] | None = None,
                  form: str = "existential") -> dict[str, Any]:
    """What follows for ``claim`` under ``given``: machine-checked outcomes first, informal ones labelled ``argued``.

    A Lean witness exhibiting ``witness_needs`` with the claim certifies an existential claim, but shows only that a
    universal or instance claim is possible (``possible_witness``), not that it holds.
    """
    formal = formal_rules(corpus)
    ffacts, facts = close(formal, given), close(corpus.usable_rules(), given)
    out: dict[str, Any] = {}
    if bad := conflicts(ffacts):
        out.update(status="inconsistent", conflicts=list(map(str, bad)))
        return out
    if informal_bad := conflicts(facts):
        out["informal_conflicts"] = list(map(str, informal_bad))
    if claim.negate() in ffacts:
        out.update(status="still_dead", by=ffacts[claim.negate()].rules_used())
    elif claim in ffacts:
        out.update(status=f"certified_{ffacts[claim].strength}", proof=ffacts[claim].to_dict(corpus))
    elif witness_needs is not None and (w := _witness_for(corpus, [*witness_needs, claim])) is not None:
        out.update(status="certified_witness" if form == "existential" else "possible_witness", witness=w.id)
    elif claim in facts and claim.negate() not in facts:
        out.update(status="argued", proof=facts[claim].to_dict(corpus))
    elif claim.negate() in facts and claim not in facts:
        out.update(status="argued_still_dead", by=facts[claim.negate()].rules_used())
    else:
        extra = needs(corpus, claim, ffacts, depth=2, limit=3, rules=formal)
        nontrivial = [sorted(map(str, s)) for s in extra if s != frozenset({claim})]
        out["status"] = "requires" if nontrivial else "uncertified"
        if nontrivial:
            out["requires"] = nontrivial
    return out


def _routes(corpus: Corpus, h: Hypothesis, claim: Literal, leaves: Iterable[Literal]) -> list[dict[str, Any]]:
    """One revival route per leaf of the kill: negate the leaf and ask what then follows for the claim."""
    routes = []
    for leaf in sorted(leaves, key=str):
        changed = [a for a in h.assumes if a != leaf] + [leaf.negate()]
        route: dict[str, Any] = {"negate": str(leaf), "leaf_kind": corpus.kind(leaf)}
        route.update(_route_status(corpus, claim, _given(changed), witness_needs=changed, form=h.form))
        routes.append(route)
    return routes


def _witness_routes(corpus: Corpus, h: Hypothesis, claim: Literal, w: Witness) -> list[dict[str, Any]]:
    """A universal killed by a witness survives only under an extra assumption the witness violates.

    When the witness carries nothing beyond the assumptions and ¬claim, no added assumption can exclude it, so the
    only routes are changing an assumption itself.
    """
    extras = sorted(w.holds - set(h.assumes) - {claim.negate()}, key=str)
    if not extras:
        return [{**r, "via": "change_assumption"} for r in _routes(corpus, h, claim, h.assumes)]
    routes = []
    for extra in extras:
        added = [*h.assumes, extra.negate()]
        route: dict[str, Any] = {"assume": str(extra.negate()), "excludes_witness": w.id}
        status = _route_status(corpus, claim, _given(added))
        if status["status"] == "requires":
            status = {k: v for k, v in status.items() if k != "requires"} | {"status": "uncertified"}
        if not status["status"].startswith(("certified", "still_dead", "inconsistent")):
            # excluding this witness is not enough if another one still satisfies the strengthened assumptions and ¬claim
            if (other := _witness_for(corpus, [*added, claim.negate()])) is not None:
                status = {"status": "still_dead_witness", "witness": other.id}
        route.update(status)
        routes.append(route)
    return routes


def _deciders(corpus: Corpus, claim: Literal, facts: Facts, rules: Sequence[Rule] | None = None) -> tuple[list[list[str]], list[list[str]]]:
    kill = [sorted(map(str, s)) for s in needs(corpus, claim.negate(), facts, rules=rules)]
    support = [sorted(map(str, s)) for s in needs(corpus, claim, facts, rules=rules)]
    return kill, support


def _argued(corpus: Corpus, verdict: Verdict, target: Literal, proof: Derivation, given: Mapping[Literal, str], claim: Literal,
            *, both: bool = False) -> Verdict:
    """An informal step derives ``target``: keep the argument, do not prune, list machine-checked deciders."""
    verdict.status, verdict.proof, verdict.strength, verdict.argues = "ARGUED", proof, proof.strength, str(target)
    formal = formal_rules(corpus)
    verdict.killable_by, verdict.supportable_by = _deciders(corpus, claim, close(formal, given), formal)
    side = "the negation of the claim" if target == claim.negate() else "the claim"
    informal = [r for r in proof.rules_used() if corpus.rule(r).status == "informal"]
    verdict.reason = (f"only an informal (not machine-checked) argument derives {side}, via {', '.join(informal)}; not pruned. "
                      "Deciders listed are machine-checked routes")
    if both:
        verdict.reason += "; informal arguments also derive the opposite side, so the informal rules conflict here"
    return verdict


def _informal_note(verdict: Verdict) -> Verdict:
    if verdict.informal_conflicts and verdict.status != "INCONSISTENT":
        verdict.reason += (f"; informal (not machine-checked) rules conflict on {', '.join(verdict.informal_conflicts)}, "
                           "which does not affect machine-checked statuses")
    return verdict


def evaluate(corpus: Corpus, h: Hypothesis, measurements: Sequence[Mapping[str, Any]] = ()) -> Verdict:
    return _informal_note(_evaluate(corpus, h, measurements))


def _evaluate(corpus: Corpus, h: Hypothesis, measurements: Sequence[Mapping[str, Any]]) -> Verdict:
    formal = formal_rules(corpus)
    claim = h.claim.unscoped()
    verdict = Verdict(h.id, "OPEN", str(h.claim), h.form)
    given = _given(h.assumes)
    fprior = close(formal, given)

    if bad := conflicts(fprior):
        verdict.status, verdict.conflicts = "INCONSISTENT", list(map(str, bad))
        verdict.reason = "the assumptions derive a literal and its negation through machine-checked rules"
        return verdict
    prior = close(corpus.usable_rules(), given)
    verdict.informal_conflicts = list(map(str, conflicts(prior)))

    if h.form == "instance" and (clash := _instance_conflict(corpus, h, measurements)) is not None:
        label, bad, rows = clash
        verdict.status, verdict.conflicts, verdict.measurements = "INCONSISTENT", bad, rows
        verdict.reason = f"measurements and machine-checked rules conflict in scope {label}"
        return verdict
    against = fprior.get(claim.negate())
    if against is not None:
        verdict.status, verdict.proof, verdict.strength = "DEAD", against, against.strength
        verdict.pruning = _pruning(corpus, against.leaves())
        verdict.revival = _routes(corpus, h, claim, against.leaves())
        verdict.reason = "the assumptions derive the negation of the claim through machine-checked rules"
        return verdict

    if h.form == "universal" and (w := _witness_for(corpus, [*h.assumes, claim.negate()])) is not None:
        verdict.status, verdict.witness, verdict.strength, verdict.pruning = "DEAD", w.id, FORMAL, "a_priori"
        verdict.revival = _witness_routes(corpus, h, claim, w)
        verdict.reason = f"Lean witness {w.id} satisfies the assumptions and the negation of the claim"
        return verdict

    if h.form == "instance":
        return _evaluate_instance(corpus, h, measurements, verdict)

    support = fprior.get(claim)
    if support is not None:
        verdict.status, verdict.proof, verdict.strength = "SUPPORTED", support, support.strength
        verdict.reason = "the assumptions derive the claim through machine-checked rules"
        return verdict
    if h.form == "existential" and (w := _witness_for(corpus, [*h.assumes, claim])) is not None:
        verdict.status, verdict.witness, verdict.strength = "POSSIBLE", w.id, FORMAL
        verdict.reason = f"Lean witness {w.id} exhibits the assumptions together with the claim (possible, not necessary)"
        return verdict

    i_against, i_support = prior.get(claim.negate()), prior.get(claim)
    if i_against is not None:
        return _argued(corpus, verdict, claim.negate(), i_against, given, claim, both=i_support is not None)
    if i_support is not None:
        return _argued(corpus, verdict, claim, i_support, given, claim)

    verdict.killable_by, verdict.supportable_by = _deciders(corpus, claim, fprior, formal)
    argued_kill, _ = _deciders(corpus, claim, prior)
    verdict.argued_killable_by = [k for k in argued_kill if k not in verdict.killable_by]
    verdict.status = "KILLABLE_BY" if verdict.killable_by else "OPEN"
    if verdict.killable_by:
        verdict.reason = "undecided; killable_by lists what would derive the negation through machine-checked rules"
    elif verdict.argued_killable_by:
        verdict.reason = "undecided; no machine-checked route decides it, only informal ones (argued_killable_by)"
    else:
        verdict.reason = "undecided"
    return verdict


def _scoped_given(h: Hypothesis, rows: Sequence[tuple[Literal, Mapping[str, Any]]], scope: str | None
                  ) -> tuple[list[tuple[Literal, Mapping[str, Any]]], dict[Literal, str], dict[Literal, Mapping[str, Any]]]:
    """Assumptions plus the measurements holding in ``scope``; ``origin`` maps each measured given to its row
    (an assumption wins over a measurement of the same literal, which is then not used)."""
    held = holds_in(rows, scope)
    given = {**_given(h.assumes)}
    origin: dict[Literal, Mapping[str, Any]] = {}
    for literal, meta in held:
        if literal not in given:
            given[literal] = f"{MEASURED}{meta.get('source', h.data_scope)}#{meta['evidence']}"
            origin[literal] = meta
    return held, given, origin


def _instance_rows(h: Hypothesis, measurements: Sequence[Mapping[str, Any]]) -> list[tuple[Literal, Mapping[str, Any]]]:
    return [(lit(m["literal"]), m) for m in measurements if m.get("scope") == h.data_scope]


def _instance_conflict(corpus: Corpus, h: Hypothesis, measurements: Sequence[Mapping[str, Any]]
                       ) -> tuple[str, list[str], list[dict[str, Any]]] | None:
    """The first scope whose measurements conflict with the assumptions through machine-checked rules."""
    formal = formal_rules(corpus)
    rows = _instance_rows(h, measurements)
    for scope in h.scopes or (None,):
        _, given, origin = _scoped_given(h, rows, scope)
        if bad := conflicts(close(formal, given)):
            return (scope if scope is not None else "-"), list(map(str, bad)), _dedupe_rows(origin.values())
    return None


def _dedupe_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m in rows:
        out.setdefault(json.dumps([m.get("source"), m.get("scope"), m["literal"], m.get("evidence")], ensure_ascii=False), dict(m))
    return [out[k] for k in sorted(out)]


def _evaluate_instance(corpus: Corpus, h: Hypothesis, measurements: Sequence[Mapping[str, Any]], verdict: Verdict) -> Verdict:
    rules = corpus.usable_rules()
    formal = formal_rules(corpus)
    claim = h.claim.unscoped()
    rows = _instance_rows(h, measurements)
    scopes: Sequence[str | None] = h.scopes or (None,)
    refuted, supported, argued, open_ = [], [], [], []
    informal_bad: set[str] = set(verdict.informal_conflicts)
    used: list[Mapping[str, Any]] = []  # measurement rows that are leaves of a per-scope proof
    for scope in scopes:
        held, given, origin = _scoped_given(h, rows, scope)
        ffacts = close(formal, given)
        label = scope if scope is not None else "-"
        entry: dict[str, Any] = {"measured": sorted(str(l) for l, _ in held)}
        if bad := conflicts(ffacts):
            verdict.status, verdict.conflicts = "INCONSISTENT", list(map(str, bad))
            verdict.reason = f"measurements and machine-checked rules conflict in scope {label}"
            verdict.per_scope[label] = entry
            verdict.measurements = _dedupe_rows(origin.values())
            return verdict
        facts = close(rules, given)
        if scope_bad := conflicts(facts):
            entry["informal_conflicts"] = list(map(str, scope_bad))
            informal_bad.update(entry["informal_conflicts"])
        for target, result in ((claim.negate(), "refuted"), (claim, "supported")):
            if target in ffacts:
                d = ffacts[target]
                entry.update(result=result, strength=d.strength, proof=d.to_dict(corpus))
                (refuted if result == "refuted" else supported).append((label, d))
                used += [origin[l] for l in d.leaves() if l in origin]
                break
        else:
            for target, result in ((claim.negate(), "refuted"), (claim, "supported")):
                if target in facts:
                    d = facts[target]
                    kill, support = _deciders(corpus, claim, ffacts, formal)
                    entry.update(result=f"argued_{result}", strength=d.strength, proof=d.to_dict(corpus),
                                 killable_by=kill, supportable_by=support)
                    argued.append((label, d))
                    used += [origin[l] for l in d.leaves() if l in origin]
                    break
            else:
                kill, support = _deciders(corpus, claim, ffacts, formal)
                entry.update(result="open", killable_by=kill, supportable_by=support)
                argued_kill = [k for k in _deciders(corpus, claim, facts)[0] if k not in kill]
                if argued_kill:
                    entry["argued_killable_by"] = argued_kill
                open_.append(label)
        verdict.per_scope[label] = entry
    verdict.informal_conflicts = sorted(informal_bad)
    verdict.measurements = _dedupe_rows(used)
    if refuted:
        verdict.status = "REFUTED"
        verdict.strength = weakest(d.strength for _, d in refuted)
        verdict.proof = refuted[0][1]
        verdict.reason = f"refuted in {', '.join(s for s, _ in refuted)}"
        others = [(r, [s for s, e in verdict.per_scope.items() if e["result"] == r])
                  for r in ("supported", "argued_refuted", "argued_supported", "open")]
        verdict.reason += "".join(f"; {r.replace('_', ' ')} in {', '.join(w)}" for r, w in others if w)
    elif supported and not open_ and not argued:
        verdict.status = "SUPPORTED"
        verdict.strength = weakest(d.strength for _, d in supported)
        verdict.proof = supported[0][1]
        verdict.reason = f"supported in every listed scope ({len(supported)}) of {h.data_scope}; empirical, not general"
    else:
        undecided = open_ + [s for s, _ in argued]
        kill = sorted({tuple(k) for s in undecided for k in verdict.per_scope[s].get("killable_by", ())})
        verdict.killable_by = [list(k) for k in kill]
        argued_kill = sorted({tuple(k) for s in open_ for k in verdict.per_scope[s].get("argued_killable_by", ())} - set(kill))
        verdict.argued_killable_by = [list(k) for k in argued_kill]
        parts = [f"open in {', '.join(open_)}"] if open_ else []
        if len(undecided) == 1:
            # every other scope is supported, so supporting this one supports the hypothesis
            verdict.supportable_by = list(verdict.per_scope[undecided[0]].get("supportable_by", ()))
        else:
            parts.append("supportable_by is per scope: every undecided scope would have to be supported")
        for result in ("refuted", "supported"):
            where = [s for s, _ in argued if verdict.per_scope[s]["result"] == f"argued_{result}"]
            if where:
                parts.append(f"{result} only by an informal (not machine-checked) step in {', '.join(where)}")
        if supported:
            parts.append(f"supported in {', '.join(s for s, _ in supported)}")
        if argued:
            verdict.status, verdict.proof = "ARGUED", argued[0][1]
            verdict.strength = weakest(d.strength for _, d in argued)
            verdict.argues = str(argued[0][1].literal)
        else:
            verdict.status = "KILLABLE_BY" if kill else "OPEN"
        verdict.reason = "; ".join(parts) + ("; not pruned" if argued else "")
    return verdict


def evaluate_all(corpus: Corpus, measurements: Sequence[Mapping[str, Any]] = ()) -> list[Verdict]:
    return [evaluate(corpus, h, measurements) for h in corpus.hypotheses]


def preflight(corpus: Corpus, design: Iterable[str | Literal], goals: Iterable[str | Literal]) -> dict[str, Any]:
    """Check an MSP writer design against goals before any training: which goals are already impossible, and why."""
    design = tuple(lit(d) for d in design)
    for d in design:
        corpus.atom(d)
    facts = close(corpus.usable_rules(), _given(design, "design"))
    formal_bad = conflicts(close(formal_rules(corpus), _given(design, "design")))
    report: dict[str, Any] = {
        "design": [str(d) for d in design], "conflicts": [str(c) for c in formal_bad],
        "informal_conflicts": [str(c) for c in conflicts(facts) if c not in formal_bad], "goals": {},
    }
    for goal in goals:
        g = lit(goal)
        corpus.atom(g)
        h = Hypothesis(f"preflight:{g}", "existential", f"design achieves {g}", design, g, "preflight")
        report["goals"][str(g)] = evaluate(corpus, h).to_dict(corpus)
    ffacts = close(formal_rules(corpus), _given(design, "design"))
    report["implied"] = sorted(str(f) for f, d in ffacts.items() if d.via == "rule")
    report["implied_informal"] = sorted(str(f) for f, d in facts.items() if d.via == "rule" and f not in ffacts)
    return report


def suggest(corpus: Corpus, verdicts: Iterable[Verdict]) -> list[dict[str, Any]]:
    """Rank the measurements (empirical literals) that would decide the most still-open hypotheses."""
    tally: dict[str, set[str]] = {}
    for v in verdicts:
        undecided = v.status in UNDECIDED
        routes = [(v.hypothesis, r) for r in [*v.killable_by, *v.supportable_by]] if undecided else []
        for label, scope in v.per_scope.items():
            result = scope.get("result", "")
            if undecided or result == "open" or result.startswith("argued_"):
                # a scope left open inside an otherwise decided hypothesis is named H@scope
                who = v.hypothesis if undecided else f"{v.hypothesis}@{label}"
                routes += [(who, r) for r in [*scope.get("killable_by", []), *scope.get("supportable_by", [])]]
        for who, route in routes:
            for text in route:
                if corpus.kind(lit(text)) == "empirical":
                    tally.setdefault(text, set()).add(who)
    ranked = sorted(tally.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return [{"measure": k, "decides": sorted(v), "count": len(v), "text": corpus.atom(lit(k)).text} for k, v in ranked]


__all__ = [
    "Derivation", "EMPIRICAL", "FORMAL", "INFORMAL", "MEASURED", "PRECEDENCE", "UNDECIDED", "Verdict", "close", "conflicts", "evaluate",
    "evaluate_all", "formal_rules", "holds_in", "needs", "preflight", "suggest", "weakest",
]
