"""The proof-backed knowledge corpus: atoms, Horn rules, Lean witnesses and hypotheses.

``corpus.json`` is data; this module parses it, validates it and binds every rule and witness to the
axiom-audited Lean evidence. A rule counts as ``proved`` only when every Lean theorem it cites is proved in
that evidence and the rule declares no informal step. ``informal`` rules may still be used, and any
conclusion that relies on one is labelled informal. ``unproved`` rules and witnesses are never used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping

from .lean_axioms import proved_theorems

SCHEMA = "knowledge.corpus/1"
NEG = "¬"
KINDS = ("design", "math", "empirical")
FORMS = ("universal", "existential", "instance")


class CorpusError(ValueError):
    pass


@dataclass(frozen=True, order=True)
class Literal:
    """``atom``, ``¬atom``, either optionally followed by ``@scope``; the scope is split at the first ``@``."""

    atom: str
    positive: bool = True
    scope: str | None = None

    @classmethod
    def parse(cls, text: str) -> "Literal":
        if type(text) is not str or not text.strip():
            raise CorpusError(f"literal must be a non-empty string, got {text!r}")
        body = text.strip()
        positive = not body.startswith(NEG)
        if not positive:
            body = body[len(NEG):]
        atom, sep, scope = body.partition("@")
        if not atom or NEG in atom or (sep and not scope):
            raise CorpusError(f"malformed literal {text!r}")
        return cls(atom, positive, scope if sep else None)

    def negate(self) -> "Literal":
        return Literal(self.atom, not self.positive, self.scope)

    def unscoped(self) -> "Literal":
        return Literal(self.atom, self.positive, None)

    def at(self, scope: str | None) -> "Literal":
        return Literal(self.atom, self.positive, scope)

    def __str__(self) -> str:
        return f"{'' if self.positive else NEG}{self.atom}{'' if self.scope is None else '@' + self.scope}"


def lit(text: str | Literal) -> Literal:
    return text if isinstance(text, Literal) else Literal.parse(text)


@dataclass(frozen=True)
class Atom:
    name: str
    kind: str
    text: str


@dataclass(frozen=True)
class Rule:
    id: str
    premises: tuple[Literal, ...]
    conclusion: Literal
    lean: tuple[str, ...]
    statement: str
    informal: str | None
    status: str  # proved | informal | unproved
    lean_status: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Witness:
    id: str
    lean: tuple[str, ...]
    holds: frozenset[Literal]
    statement: str
    note: str | None
    status: str  # proved | unproved


@dataclass(frozen=True)
class Hypothesis:
    id: str
    form: str
    text: str
    assumes: tuple[Literal, ...]
    claim: Literal
    origin: str
    data_scope: str | None = None
    scopes: tuple[str, ...] = ()
    note: str | None = None


@dataclass(frozen=True)
class Corpus:
    atoms: dict[str, Atom]
    rules: tuple[Rule, ...]
    witnesses: tuple[Witness, ...]
    hypotheses: tuple[Hypothesis, ...]
    namespace: str
    notes: tuple[str, ...]
    source_sha256: str
    lean_ok: bool

    def atom(self, literal: Literal) -> Atom:
        try:
            return self.atoms[literal.atom]
        except KeyError:
            raise CorpusError(f"unknown atom {literal.atom!r}") from None

    def kind(self, literal: Literal) -> str:
        return self.atom(literal).kind

    def rule(self, rule_id: str) -> Rule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)

    def witness(self, witness_id: str) -> Witness:
        for w in self.witnesses:
            if w.id == witness_id:
                return w
        raise KeyError(witness_id)

    def hypothesis(self, hypothesis_id: str) -> Hypothesis:
        for h in self.hypotheses:
            if h.id == hypothesis_id:
                return h
        raise KeyError(hypothesis_id)

    def usable_rules(self) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if r.status != "unproved")

    def usable_witnesses(self) -> tuple[Witness, ...]:
        return tuple(w for w in self.witnesses if w.status == "proved")

    def lean_names(self) -> set[str]:
        names = {n for r in self.rules for n in r.lean}
        return names | {n for w in self.witnesses for n in w.lean}


def _package_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "evidence" / "knowledge").is_dir():
            return parent
    raise CorpusError("evidence/knowledge was not found above the knowledge package; pass paths explicitly")


def default_evidence_dir() -> Path:
    return _package_root() / "evidence" / "knowledge"


def default_lean_root() -> Path | None:
    try:
        candidate = _package_root() / "formal_lean"
    except CorpusError:
        return None
    return candidate if (candidate / "lakefile.toml").is_file() else None


def read_corpus_json(path: Path | None = None) -> tuple[dict, bytes]:
    if path is None:
        raw = resources.files(__package__).joinpath("corpus.json").read_bytes()
    else:
        raw = Path(path).read_bytes()
    return json.loads(raw.decode("utf-8")), raw


def load_lean_evidence(path: Path | None = None) -> dict | None:
    path = Path(path) if path else default_evidence_dir() / "lean-axioms.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _literals(values: Iterable[str], where: str, atoms: dict[str, Atom], *, scoped: bool = False) -> tuple[Literal, ...]:
    out = []
    for text in values:
        literal = Literal.parse(text)
        if literal.atom not in atoms:
            raise CorpusError(f"{where}: unknown atom {literal.atom!r}")
        if literal.scope is not None and not scoped:
            raise CorpusError(f"{where}: literal {text!r} must be unscoped")
        out.append(literal)
    return tuple(out)


def build(document: dict, raw: bytes, lean_evidence: dict | None, *, lean_root: Path | None = None) -> Corpus:
    """Validate a corpus document and bind its proof status to Lean evidence (``None`` = nothing proved)."""
    import hashlib

    if document.get("schema") != SCHEMA:
        raise CorpusError(f"unexpected corpus schema {document.get('schema')!r}")
    namespace = document.get("lean_namespace", "")
    atoms: dict[str, Atom] = {}
    for name, info in document["atoms"].items():
        if "@" in name or NEG in name or not name:
            raise CorpusError(f"atom name {name!r} may not contain '@' or '{NEG}'")
        if info.get("kind") not in KINDS:
            raise CorpusError(f"atom {name!r}: kind must be one of {KINDS}")
        atoms[name] = Atom(name, info["kind"], info.get("text", ""))

    status = proved_theorems(lean_evidence, lean_root) if lean_evidence else {}
    known = set(status)

    def qualified(name: str) -> str:
        return f"{namespace}.{name}" if namespace else name

    rules: list[Rule] = []
    seen: set[str] = set()
    for spec in document["rules"]:
        rid = spec["id"]
        if rid in seen:
            raise CorpusError(f"duplicate rule id {rid!r}")
        seen.add(rid)
        premises = _literals(spec["premises"], rid, atoms)
        (conclusion,) = _literals([spec["conclusion"]], rid, atoms)
        if not premises:
            raise CorpusError(f"{rid}: a rule needs at least one premise")
        if conclusion in premises or conclusion.negate() in premises:
            raise CorpusError(f"{rid}: conclusion repeats a premise")
        lean = tuple(spec.get("lean", ()))
        if lean_evidence:
            missing = [n for n in lean if qualified(n) not in known]
            if missing:
                raise CorpusError(f"{rid}: cites Lean theorems absent from the evidence: {missing}")
        lean_status = {n: status.get(qualified(n), "no_evidence") for n in lean}
        informal = spec.get("informal")
        if not lean and not informal:
            raise CorpusError(f"{rid}: a rule without Lean theorems must say why it is used (informal)")
        if any(s != "proved" for s in lean_status.values()):
            rule_status = "unproved"
        else:
            rule_status = "informal" if informal else "proved"
        rules.append(Rule(rid, premises, conclusion, lean, spec.get("statement", ""), informal, rule_status, lean_status))

    witnesses: list[Witness] = []
    for spec in document["witnesses"]:
        wid = spec["id"]
        if wid in seen:
            raise CorpusError(f"duplicate id {wid!r}")
        seen.add(wid)
        holds = frozenset(_literals(spec["holds"], wid, atoms))
        if any(h.negate() in holds for h in holds):
            raise CorpusError(f"{wid}: a witness cannot hold a literal and its negation")
        lean = (spec["lean"], *spec.get("also", ()))
        if lean_evidence:
            missing = [n for n in lean if qualified(n) not in known]
            if missing:
                raise CorpusError(f"{wid}: cites Lean theorems absent from the evidence: {missing}")
        proved = all(status.get(qualified(n)) == "proved" for n in lean)
        witnesses.append(Witness(wid, lean, holds, spec.get("statement", ""), spec.get("note"), "proved" if proved else "unproved"))

    hypotheses: list[Hypothesis] = []
    for spec in document["hypotheses"]:
        hid = spec["id"]
        if hid in seen:
            raise CorpusError(f"duplicate id {hid!r}")
        seen.add(hid)
        form = spec.get("form")
        if form not in FORMS:
            raise CorpusError(f"{hid}: form must be one of {FORMS}")
        assumes = _literals(spec.get("assumes", ()), hid, atoms)
        (claim,) = _literals([spec["claim"]], hid, atoms, scoped=True)
        scopes = tuple(spec.get("scopes", ()))
        if (claim.scope == "*") != bool(scopes):
            raise CorpusError(f"{hid}: a claim scoped '@*' needs an explicit scopes list, and only such a claim may have one")
        if claim.scope not in (None, "*"):
            raise CorpusError(f"{hid}: a hypothesis claim is unscoped or '@*'")
        if {claim.unscoped(), claim.unscoped().negate()} & set(assumes):
            raise CorpusError(f"{hid}: assumes contain the claim or its negation, which would decide it by assumption")
        if any(a.negate() in assumes for a in assumes):
            raise CorpusError(f"{hid}: assumes contain a literal and its negation")
        data_scope = spec.get("data_scope")
        if (form == "instance") != (data_scope is not None):
            raise CorpusError(f"{hid}: exactly the 'instance' hypotheses carry a data_scope")
        hypotheses.append(Hypothesis(hid, form, spec["text"], assumes, claim, spec.get("origin", ""), data_scope, scopes, spec.get("note")))

    return Corpus(
        atoms, tuple(rules), tuple(witnesses), tuple(hypotheses), namespace, tuple(document.get("notes", ())),
        hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), bool(lean_evidence and lean_evidence.get("ok") and lean_evidence.get("fixtures_all_rejected")),
    )


def load(corpus_path: Path | None = None, lean_evidence_path: Path | None = None, *, lean_root: Path | None = None) -> Corpus:
    document, raw = read_corpus_json(corpus_path)
    evidence = load_lean_evidence(lean_evidence_path)
    return build(document, raw, evidence, lean_root=lean_root)


def _text_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# atoms whose measurement is only admitted as the scored outcome of a sealed forecast
SEALED_ATOMS = frozenset({"sealed_forecast_within_tolerance"})
_LITERAL_RULE = " iff P1 and P2; otherwise its negation"


def _check_scoring(path: Path, document: Mapping[str, Any]) -> None:
    """A sealed result is admitted only if its seal and results files still hash to the recorded digests
    (LF-normalised, as the sealing script computes them), the results file scores the same literal, and that
    literal is the one the seal's rule assigns to the recorded P1/P2: positive iff both pass. The admitted row must
    carry the seal's data scope and point at ``/scoring``. These are consistency checks between files written by the
    same pipeline (self-attested); they do not show when the run happened, and the measurement rows are not hashed."""
    stem = path.name[: -len(".measurements.json")]
    seal, results = path.with_name(f"{stem}.json"), path.with_name(f"{stem}.results.json")
    scoring = document.get("scoring")
    if not isinstance(scoring, Mapping):
        raise CorpusError(f"{path.name}: a sealed result needs a scoring block")
    for file, key in ((seal, "seal_sha256"), (results, "results_sha256")):
        if not file.is_file() or _text_sha256(file) != scoring.get(key):
            raise CorpusError(f"{path.name}: {file.name} is missing or no longer matches {key}")
    scored = json.loads(results.read_text(encoding="utf-8"))
    if scored.get("seal_sha256") != scoring["seal_sha256"] or any(scored.get(k) != scoring.get(k) for k in ("P1", "P2")):
        raise CorpusError(f"{path.name}: scoring disagrees with {results.name}")
    rows = list(document.get("literals", ()))
    if [row["literal"] for row in rows] != [scored.get("literal")]:
        raise CorpusError(f"{path.name}: admitted literal differs from the one {results.name} scores")
    sealed = json.loads(seal.read_text(encoding="utf-8"))
    rule = str((sealed.get("pass_criteria") or {}).get("literal_rule", ""))
    if not rule.endswith(_LITERAL_RULE):
        raise CorpusError(f"{path.name}: {seal.name} has no literal_rule of the form '<atom>{_LITERAL_RULE}'")
    atom = rule[: -len(_LITERAL_RULE)].strip()
    passed = scoring.get("P1") is True and scoring.get("P2") is True
    expected = atom if passed else f"{NEG}{atom}"
    row = rows[0]
    if row["literal"] != expected:
        raise CorpusError(f"{path.name}: P1={scoring.get('P1')}, P2={scoring.get('P2')} score {expected!r}, not {row['literal']!r}")
    if row.get("scope") != sealed.get("scope"):
        raise CorpusError(f"{path.name}: row scope {row.get('scope')!r} differs from the seal's scope {sealed.get('scope')!r}")
    if row.get("evidence") != "/scoring":
        raise CorpusError(f"{path.name}: a sealed row's evidence must be /scoring, not {row.get('evidence')!r}")


def load_measurements(evidence_dir: Path | None = None) -> list[dict[str, Any]]:
    """Measured literals from the geometry snapshot plus every ``*.measurements.json`` file (``{"literals": [...]}``)."""
    from .geometry import measured_literals

    evidence_dir = Path(evidence_dir) if evidence_dir else default_evidence_dir()
    found: list[dict[str, Any]] = []
    snapshot = evidence_dir / "geometry-snapshot.json"
    if snapshot.is_file():
        for row in measured_literals(json.loads(snapshot.read_text(encoding="utf-8"))):
            found.append({**row, "source": snapshot.name})
    for path in sorted(evidence_dir.glob("*.measurements.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        stem = path.name[: -len(".measurements.json")]
        sealed_atom = any(Literal.parse(row["literal"]).atom in SEALED_ATOMS for row in document.get("literals", ()))
        has_seal = path.with_name(f"{stem}.json").is_file() or path.with_name(f"{stem}.results.json").is_file()
        if "scoring" in document or sealed_atom or has_seal:
            _check_scoring(path, document)
        for row in document.get("literals", ()):
            found.append({**row, "source": path.name})
    for row in found:
        Literal.parse(row["literal"])
        if not row.get("scope"):
            raise CorpusError(f"measurement {row['literal']!r} from {row['source']} has no data scope")
    return found


__all__ = [
    "Atom", "Corpus", "CorpusError", "FORMS", "Hypothesis", "KINDS", "Literal", "NEG", "Rule", "SCHEMA", "Witness",
    "build", "default_evidence_dir", "default_lean_root", "lit", "load", "load_lean_evidence", "load_measurements",
    "read_corpus_json",
]
