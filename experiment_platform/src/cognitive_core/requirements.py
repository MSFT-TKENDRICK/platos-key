"""Engineering requirements: versioned, additive, evidence-backed; never a route to change the science.

A requirement (``req/<id>``) carries acceptance *criteria* and the *tests* that check them. It is
defined once and afterwards only grows: ``RequirementAmended`` adds criteria and tests, bumps the
requirement version by compare-and-set, and records *why* -- a trigger, the failing test that
exposed the defect (with its evidence as a content-addressed artifact) and a rationale. The
payload has no field that removes, replaces or relaxes anything, and the guard refuses to restate
an existing id, so a test cannot be weakened until it passes. Earlier versions stay readable
(:meth:`RequirementView.at_version`).

Scientific scope is a different thing. Changing the spec, oracle, evaluator, generator or decision
rule is an epoch change (``EpochSucceeded`` in :mod:`cognitive_core.lifecycle`); a criterion
tagged ``"scientific"`` is refused here and pointed at a new epoch. That guard is structural: it
trusts the caller's ``scope`` tag, because only the ledger's epoch components are scientific
*inputs*. Requirements are control-plane records, kept in the ledger and not projected into the graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .artifacts import ArtifactRef
from .errors import GuardViolation, InvalidPayload, SubjectNotFound
from .kinds import EventKind, EventMeta, KindRegistry, PutSubject, StateView, SubjectState
from .payloads import exact, identifier, plain, positive_int, ref, text

if TYPE_CHECKING:
    from .artifacts import ArtifactStore
    from .ledger import Ledger
    from .lifecycle import CommandResult

SCOPES = ("engineering", "scientific")
TRIGGER_KINDS = ("engineering_defect", "coverage_gap", "ambiguous_criterion")
_TEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/\[\]=+@,-]{0,199}$")


def requirement_subject(requirement_id: str) -> str:
    return f"req/{requirement_id}"


# --- payload validation --------------------------------------------------------------------------


def _criteria(items: Any, label: str) -> None:
    if type(items) is not list:
        raise InvalidPayload(f"{label} must be a list")
    seen: set[str] = set()
    for item in items:
        exact(item, ("id", "text", "scope"), f"{label} entry")
        identifier(item["id"], f"{label} id")
        text(item["text"], f"{label} text")
        if item["scope"] not in SCOPES:
            raise InvalidPayload(f"{label} scope must be one of {list(SCOPES)}")
        if item["id"] in seen:
            raise InvalidPayload(f"duplicate {label} id {item['id']!r}")
        seen.add(item["id"])


def _test_id(value: Any, name: str) -> str:
    if type(value) is not str or not _TEST_ID_RE.match(value):
        raise InvalidPayload(f"{name} must match {_TEST_ID_RE.pattern}")
    return value


def _tests(items: Any, label: str) -> None:
    if type(items) is not list:
        raise InvalidPayload(f"{label} must be a list")
    seen: set[str] = set()
    for item in items:
        exact(item, ("id", "text"), f"{label} entry")
        _test_id(item["id"], f"{label} id")
        text(item["text"], f"{label} text")
        if item["id"] in seen:
            raise InvalidPayload(f"duplicate {label} id {item['id']!r}")
        seen.add(item["id"])


def _defined_validate(payload: Any) -> None:
    exact(payload, ("requirement_id", "title", "criteria", "tests", "authorized_by"), "RequirementDefined")
    identifier(payload["requirement_id"], "requirement_id")
    text(payload["title"], "title", 200)
    _criteria(payload["criteria"], "criteria")
    _tests(payload["tests"], "tests")
    if not payload["criteria"] or not payload["tests"]:
        raise InvalidPayload("a requirement needs at least one criterion and at least one test")
    text(payload["authorized_by"], "authorized_by", 128)


def _amended_validate(payload: Any) -> None:
    exact(
        payload,
        ("requirement_id", "expected_version", "add_criteria", "add_tests", "trigger", "failing_test", "rationale", "authorized_by"),
        "RequirementAmended",
    )
    identifier(payload["requirement_id"], "requirement_id")
    positive_int(payload["expected_version"], "expected_version")
    _criteria(payload["add_criteria"], "add_criteria")
    _tests(payload["add_tests"], "add_tests")
    if not payload["add_criteria"] and not payload["add_tests"]:
        raise InvalidPayload("an amendment must add at least one criterion or test")
    trigger = payload["trigger"]
    exact(trigger, ("kind", "description"), "trigger")
    if trigger["kind"] not in TRIGGER_KINDS:
        raise InvalidPayload(f"trigger kind must be one of {list(TRIGGER_KINDS)}")
    text(trigger["description"], "trigger description")
    failing = payload["failing_test"]
    exact(failing, ("test_id", "evidence"), "failing_test")
    _test_id(failing["test_id"], "failing_test.test_id")
    ref(failing["evidence"], "failing_test.evidence")
    text(payload["rationale"], "rationale")
    text(payload["authorized_by"], "authorized_by", 128)


# --- guards --------------------------------------------------------------------------------------


def _refuse_scientific(criteria: Sequence[Mapping[str, Any]]) -> None:
    scientific = [c["id"] for c in criteria if c["scope"] != "engineering"]
    if scientific:
        raise GuardViolation(
            f"criteria {scientific} are scientific in scope; a change to the spec, oracle, evaluator, generator or "
            "decision rule requires a new epoch (succeed_epoch), not a requirement"
        )


def _defined_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    _refuse_scientific(payload["criteria"])
    subject_id = requirement_subject(payload["requirement_id"])
    view.require_absent(subject_id)
    data = {
        "requirement_id": payload["requirement_id"], "title": payload["title"], "authorized_by": payload["authorized_by"],
        "criteria": [{**c, "version": 1} for c in payload["criteria"]],
        "tests": [{**t, "version": 1} for t in payload["tests"]],
        "amendments": [],
    }
    return [PutSubject(subject_id, "requirement", "active", data, expected_version=0)]


def _amended_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    current = view.require_subject(
        requirement_subject(payload["requirement_id"]),
        expected_version=payload["expected_version"], states=("active",), subject_kind="requirement",
    )
    _refuse_scientific(payload["add_criteria"])
    known_criteria = {c["id"] for c in current.data["criteria"]}
    known_tests = {t["id"] for t in current.data["tests"]}
    restated = [c["id"] for c in payload["add_criteria"] if c["id"] in known_criteria]
    restated += [t["id"] for t in payload["add_tests"] if t["id"] in known_tests]
    if restated:
        raise GuardViolation(
            f"amendments are additive: {restated} already exist and cannot be restated, weakened or replaced"
        )
    failing_id = payload["failing_test"]["test_id"]
    if failing_id not in known_tests | {t["id"] for t in payload["add_tests"]}:
        raise GuardViolation(f"failing_test {failing_id!r} is neither a test of this requirement nor one the amendment adds")
    version = current.version + 1
    amendment = {
        "number": len(current.data["amendments"]) + 1, "version": version, "event_id": meta.event_id,
        "trigger": payload["trigger"], "failing_test": payload["failing_test"], "rationale": payload["rationale"],
        "added_criteria": [c["id"] for c in payload["add_criteria"]], "added_tests": [t["id"] for t in payload["add_tests"]],
        "authorized_by": payload["authorized_by"],
    }
    data = current.data | {
        "criteria": [*current.data["criteria"], *({**c, "version": version} for c in payload["add_criteria"])],
        "tests": [*current.data["tests"], *({**t, "version": version} for t in payload["add_tests"])],
        "amendments": [*current.data["amendments"], amendment],
    }
    return [PutSubject(current.subject_id, "requirement", "active", data, current.version)]


def _amended_refs(payload: Any) -> list[ArtifactRef]:
    return [ref(payload["failing_test"]["evidence"], "failing_test.evidence")]


def register(registry: KindRegistry) -> None:
    stream = lambda payload: requirement_subject(payload["requirement_id"])  # noqa: E731
    registry.register(EventKind("RequirementDefined", 1, _defined_validate, stream, _defined_decide))
    registry.register(EventKind("RequirementAmended", 1, _amended_validate, stream, _amended_decide, _amended_refs))


# --- views ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RequirementView:
    requirement_id: str
    title: str
    state: str
    version: int
    criteria: tuple[dict[str, Any], ...]
    tests: tuple[dict[str, Any], ...]
    amendments: tuple[dict[str, Any], ...]

    @classmethod
    def from_subject(cls, subject: SubjectState) -> "RequirementView":
        d = subject.data
        return cls(
            d["requirement_id"], d["title"], subject.state, subject.version,
            tuple(d["criteria"]), tuple(d["tests"]), tuple(d["amendments"]),
        )

    def at_version(self, version: int) -> "RequirementView":
        """The requirement as it stood once ``version`` had been recorded (1 = as defined)."""
        if type(version) is not int or not 1 <= version <= self.version:
            raise InvalidPayload(f"version must be between 1 and {self.version}, not {version!r}")
        return RequirementView(
            self.requirement_id, self.title, self.state, version,
            tuple(c for c in self.criteria if c["version"] <= version),
            tuple(t for t in self.tests if t["version"] <= version),
            tuple(a for a in self.amendments if a["version"] <= version),
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}


# --- commands ------------------------------------------------------------------------------------


def _with_default_scope(items: Any) -> Any:
    if not isinstance(items, (list, tuple)):
        return items
    return [{"scope": "engineering", **item} if isinstance(item, Mapping) else item for item in items]


def _as_list(items: Any) -> Any:
    if not isinstance(items, (list, tuple)):
        return items
    return [dict(item) if isinstance(item, Mapping) else item for item in items]


class RequirementCommands:
    """Mixed into :class:`~cognitive_core.lifecycle.ControlPlane`, which supplies the ledger, the artifact
    store and ``_command``/``_require_artifact``."""

    ledger: "Ledger"
    artifacts: "ArtifactStore"

    def define_requirement(
        self,
        requirement_id: str,
        *,
        title: str,
        criteria: Sequence[Mapping[str, Any]],
        tests: Sequence[Mapping[str, Any]],
        authorized_by: str,
        idempotency_key: str,
    ) -> "CommandResult":
        payload = {
            "requirement_id": requirement_id, "title": title, "criteria": _with_default_scope(criteria),
            "tests": _as_list(tests), "authorized_by": authorized_by,
        }
        return self._command("RequirementDefined", payload, idempotency_key)  # type: ignore[attr-defined]

    def amend_requirement(
        self,
        requirement_id: str,
        *,
        expected_version: int,
        add_criteria: Sequence[Mapping[str, Any]],
        add_tests: Sequence[Mapping[str, Any]],
        trigger: Mapping[str, Any],
        failing_test: Mapping[str, Any],
        rationale: str,
        authorized_by: str,
        idempotency_key: str,
    ) -> "CommandResult":
        """Add criteria/tests after an engineering defect. ``failing_test`` is ``{"test_id", "evidence"}`` where
        ``evidence`` is an :class:`ArtifactRef` (for example the captured failing run) that must exist and verify."""
        if not isinstance(failing_test, Mapping):
            raise InvalidPayload("failing_test is required: the test that failed, and the artifact that shows it failing")
        evidence = self._require_artifact(failing_test.get("evidence"), "failing_test.evidence")  # type: ignore[attr-defined]
        payload = {
            "requirement_id": requirement_id, "expected_version": expected_version,
            "add_criteria": _with_default_scope(add_criteria), "add_tests": _as_list(add_tests),
            "trigger": plain(trigger), "failing_test": {**plain(failing_test), "evidence": evidence.to_dict()},
            "rationale": rationale, "authorized_by": authorized_by,
        }
        return self._command("RequirementAmended", payload, idempotency_key)  # type: ignore[attr-defined]

    def requirement(self, requirement_id: str) -> RequirementView:
        subject = self.ledger.subject(requirement_subject(requirement_id))
        if subject is None or subject.subject_kind != "requirement":
            raise SubjectNotFound(f"requirement {requirement_id!r} does not exist")
        return RequirementView.from_subject(subject)

    def requirements(self) -> list[RequirementView]:
        return [RequirementView.from_subject(s) for s in self.ledger.subjects("req/")]
