"""Event kinds, command-side state views and the ops that kinds decide.

A *kind* is a registered event type. Its ``decide`` function is pure with respect
to the authoritative state view it is given: it either raises a ledger error
(rejecting the command) or returns state ops. The same ``decide`` runs when a
command is accepted and again, in order, when ``Ledger.verify`` replays the whole
log, so an event that could not have been legally accepted is detectable later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from . import canonical
from .errors import (
    CanonicalError,
    GuardViolation,
    IllegalTransition,
    SubjectNotFound,
    UnknownKind,
    VersionConflict,
)

_KIND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$")


@dataclass(frozen=True)
class SubjectState:
    subject_id: str
    subject_kind: str
    version: int
    state: str
    data: Any
    created_seq: int
    updated_seq: int


@dataclass(frozen=True)
class EntityRecord:
    entity_id: str
    entity_kind: str
    data: Any
    created_seq: int


@dataclass(frozen=True)
class PutSubject:
    """Create (``expected_version == 0``) or advance one guarded subject by exactly one version."""

    subject_id: str
    subject_kind: str
    state: str
    data: Any
    expected_version: int


@dataclass(frozen=True)
class PutEntity:
    """Register an immutable entity. Entities can never be redefined."""

    entity_id: str
    entity_kind: str
    data: Any


Op = PutSubject | PutEntity


@dataclass(frozen=True)
class EventMeta:
    seq: int
    event_id: str
    stream_id: str
    stream_sequence: int
    recorded_at: str
    effective_at: str | None
    caused_by: tuple[str, ...]
    supersedes: tuple[str, ...]
    command_key: str | None


def _canonical_text(label: str, value: Any) -> str:
    try:
        return canonical.encode(value).decode("utf-8")
    except CanonicalError as exc:
        raise GuardViolation(f"{label} is not canonical JSON: {exc}") from exc


class StateView:
    """Authoritative state as seen by a command. Subclasses supply storage."""

    def subject(self, subject_id: str) -> SubjectState | None:
        raise NotImplementedError

    def entity(self, entity_id: str) -> EntityRecord | None:
        raise NotImplementedError

    def list_subjects(self, prefix: str) -> list[SubjectState]:
        raise NotImplementedError

    def _insert_subject(self, record: SubjectState) -> None:
        raise NotImplementedError

    def _update_subject(self, record: SubjectState) -> None:
        raise NotImplementedError

    def _insert_entity(self, record: EntityRecord) -> None:
        raise NotImplementedError

    def require_absent(self, subject_id: str) -> None:
        if self.subject(subject_id) is not None:
            raise GuardViolation(f"subject {subject_id!r} already exists")

    def require_subject(
        self,
        subject_id: str,
        *,
        expected_version: int | None = None,
        states: Iterable[str] | None = None,
        subject_kind: str | None = None,
    ) -> SubjectState:
        """Existence, then compare-and-set, then legality, in that fixed order."""
        current = self.subject(subject_id)
        if current is None:
            raise SubjectNotFound(f"subject {subject_id!r} does not exist")
        if subject_kind is not None and current.subject_kind != subject_kind:
            raise GuardViolation(f"subject {subject_id!r} is a {current.subject_kind!r}, not a {subject_kind!r}")
        if expected_version is not None and current.version != expected_version:
            raise VersionConflict(
                f"subject {subject_id!r}: expected version {expected_version}, actual version {current.version}"
            )
        if states is not None:
            allowed = sorted(states)
            if current.state not in allowed:
                raise IllegalTransition(
                    f"subject {subject_id!r} is in state {current.state!r}; this transition requires one of {allowed}"
                )
        return current

    def plan(self, ops: Sequence[Op], seq: int) -> list[tuple[str, Any]]:
        """Validate ops against current state without writing anything."""
        writes: list[tuple[str, Any]] = []
        touched_subjects: set[str] = set()
        touched_entities: set[str] = set()
        for op in ops:
            if isinstance(op, PutSubject):
                if op.subject_id in touched_subjects:
                    raise GuardViolation(f"event writes subject {op.subject_id!r} more than one time")
                touched_subjects.add(op.subject_id)
                _canonical_text(f"data of subject {op.subject_id!r}", op.data)
                current = self.subject(op.subject_id)
                actual = 0 if current is None else current.version
                if op.expected_version != actual:
                    raise VersionConflict(
                        f"subject {op.subject_id!r}: expected version {op.expected_version}, actual version {actual}"
                    )
                if current is not None and current.subject_kind != op.subject_kind:
                    raise GuardViolation(f"subject {op.subject_id!r} cannot change kind")
                record = SubjectState(
                    op.subject_id,
                    op.subject_kind,
                    actual + 1,
                    op.state,
                    op.data,
                    seq if current is None else current.created_seq,
                    seq,
                )
                writes.append(("insert_subject" if current is None else "update_subject", record))
            elif isinstance(op, PutEntity):
                if op.entity_id in touched_entities or self.entity(op.entity_id) is not None:
                    raise GuardViolation(f"entity {op.entity_id!r} already registered")
                touched_entities.add(op.entity_id)
                _canonical_text(f"data of entity {op.entity_id!r}", op.data)
                writes.append(("insert_entity", EntityRecord(op.entity_id, op.entity_kind, op.data, seq)))
            else:
                raise GuardViolation(f"unsupported op {op!r}")
        return writes

    def commit(self, writes: Sequence[tuple[str, Any]]) -> None:
        for action, record in writes:
            if action == "insert_subject":
                self._insert_subject(record)
            elif action == "update_subject":
                self._update_subject(record)
            else:
                self._insert_entity(record)

    def apply(self, ops: Sequence[Op], seq: int) -> None:
        self.commit(self.plan(ops, seq))


class MemoryView(StateView):
    """In-memory fold of the log, used by verification replay."""

    def __init__(self) -> None:
        self.subjects: dict[str, SubjectState] = {}
        self.entities: dict[str, EntityRecord] = {}

    def subject(self, subject_id: str) -> SubjectState | None:
        return self.subjects.get(subject_id)

    def entity(self, entity_id: str) -> EntityRecord | None:
        return self.entities.get(entity_id)

    def list_subjects(self, prefix: str) -> list[SubjectState]:
        return [self.subjects[key] for key in sorted(self.subjects) if key.startswith(prefix)]

    def _insert_subject(self, record: SubjectState) -> None:
        self.subjects[record.subject_id] = record

    _update_subject = _insert_subject

    def _insert_entity(self, record: EntityRecord) -> None:
        self.entities[record.entity_id] = record


@dataclass(frozen=True)
class EventKind:
    name: str
    schema_version: int
    validate: Callable[[Any], None]
    stream: Callable[[Any], str]
    decide: Callable[[StateView, Any, EventMeta], Sequence[Op]]
    # Artifacts the payload refers to; store-level verification checks each one on disk.
    refs: Callable[[Any], Iterable[Any]] | None = None
    # When set, every event this kind supersedes must be of one of these kinds. Enforced on append and replay.
    supersedes_kinds: tuple[str, ...] | None = None

    def check_supersedes(self, target_kinds: Iterable[tuple[str, str]]) -> None:
        if self.supersedes_kinds is None:
            return
        for target, target_kind in target_kinds:
            if target_kind not in self.supersedes_kinds:
                raise GuardViolation(
                    f"{self.name} cannot retract event {target} of kind {target_kind!r}; "
                    f"it may only retract {sorted(self.supersedes_kinds)}"
                )

    def __post_init__(self) -> None:
        if type(self.name) is not str or not _KIND_RE.match(self.name):
            raise ValueError(f"invalid event kind name {self.name!r}")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("schema_version must be a positive integer")


class KindRegistry:
    def __init__(self) -> None:
        self._kinds: dict[tuple[str, int], EventKind] = {}

    def register(self, kind: EventKind) -> EventKind:
        key = (kind.name, kind.schema_version)
        if key in self._kinds:
            raise ValueError(f"event kind {kind.name!r} version {kind.schema_version} already registered")
        self._kinds[key] = kind
        return kind

    def get(self, name: str, version: int | None = None) -> EventKind:
        if version is None:
            versions = [v for (n, v) in self._kinds if n == name]
            if not versions:
                raise UnknownKind(f"unknown event kind {name!r}")
            version = max(versions)
        try:
            return self._kinds[(name, version)]
        except KeyError:
            raise UnknownKind(f"unknown event kind {name!r} version {version}") from None

    def names(self) -> list[str]:
        return sorted({name for name, _ in self._kinds})
