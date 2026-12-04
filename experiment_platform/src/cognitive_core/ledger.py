"""SQLite append-only command ledger.

* One writer at a time: every command runs in ``BEGIN IMMEDIATE``.
* Events form a SHA-256 hash chain from a genesis record that binds the store id
  and trust profile. Payloads are ccj-1 canonical bytes, digested separately.
* Guarded state (``subject_state``, ``entity_registry``, ``supersession``) is
  written in the *same* transaction as the event that causes it, by the same
  ``decide`` functions that verification later replays.
* SQLite triggers reject accidental direct edits. They are guard rails, not
  security: ``verify()`` does not rely on them and detects isolated tampering even
  if every trigger has been dropped.

Limits that cannot be removed without an external anchor: the store owner can
rewrite the whole log and recompute every hash, and can delete a tail of events
while also lowering the head. Pin ``head()`` somewhere the owner does not control
and pass it to ``verify(expected_head=...)`` to detect both.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import canonical
from .errors import (
    CanonicalError,
    GuardViolation,
    IdempotencyConflict,
    InvalidPayload,
    LedgerError,
    LedgerIntegrityError,
    UnknownKind,
)
from .kinds import EntityRecord, EventMeta, KindRegistry, MemoryView, StateView, SubjectState
from .trust import TRUST_PROFILE, require_supported

APPLICATION_ID = 0x43434C31  # "CCL1"
LEDGER_FORMAT = 1
DEFAULT_PRODUCER = "cognitive-core/ledger"

_HASHED_FIELDS = (
    "seq", "event_id", "stream_id", "stream_sequence", "kind", "schema_version", "producer", "recorded_at",
    "effective_at", "caused_by", "supersedes", "payload_digest", "command_key", "request_digest", "prev_hash",
)
_COLUMNS = (
    "seq,event_id,stream_id,stream_sequence,kind,schema_version,producer,recorded_at,effective_at,caused_by,"
    "supersedes,payload,payload_digest,command_key,request_digest,prev_hash,event_hash"
)
_EVENT_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
_KEY_RE = re.compile(r"^[A-Za-z0-9._:/@=+-]{1,200}$")
_STORE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _guard(table: str, event: str, condition: str, message: str, label: str | None = None) -> tuple[str, str]:
    name = f"{label or table}_{event.lower()}_guard"
    return (
        name,
        f"CREATE TRIGGER {name} BEFORE {event} ON {table} WHEN {condition} "
        f"BEGIN SELECT RAISE(ABORT, '{message}'); END",
    )


_HEAD_SEQ = "(SELECT seq FROM ledger_head)"

SCHEMA: list[tuple[str, str]] = [
    ("ledger_meta", "CREATE TABLE ledger_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID"),
    (
        "events",
        "CREATE TABLE events ("
        "seq INTEGER PRIMARY KEY CHECK (seq >= 1), event_id TEXT NOT NULL UNIQUE, stream_id TEXT NOT NULL, "
        "stream_sequence INTEGER NOT NULL CHECK (stream_sequence >= 1), kind TEXT NOT NULL, "
        "schema_version INTEGER NOT NULL, producer TEXT NOT NULL, recorded_at TEXT NOT NULL, effective_at TEXT, "
        "caused_by TEXT NOT NULL, supersedes TEXT NOT NULL, payload BLOB NOT NULL, payload_digest TEXT NOT NULL, "
        "command_key TEXT, request_digest TEXT, prev_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE, "
        "UNIQUE (stream_id, stream_sequence))",
    ),
    ("events_command_key", "CREATE UNIQUE INDEX events_command_key ON events (command_key) WHERE command_key IS NOT NULL"),
    (
        "ledger_head",
        "CREATE TABLE ledger_head (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL, event_hash TEXT NOT NULL)",
    ),
    ("supersession", "CREATE TABLE supersession (target_event_id TEXT PRIMARY KEY, by_seq INTEGER NOT NULL) WITHOUT ROWID"),
    (
        "subject_state",
        "CREATE TABLE subject_state (subject_id TEXT PRIMARY KEY, subject_kind TEXT NOT NULL, version INTEGER NOT NULL, "
        "state TEXT NOT NULL, data TEXT NOT NULL, created_seq INTEGER NOT NULL, updated_seq INTEGER NOT NULL) WITHOUT ROWID",
    ),
    (
        "entity_registry",
        "CREATE TABLE entity_registry (entity_id TEXT PRIMARY KEY, entity_kind TEXT NOT NULL, data TEXT NOT NULL, "
        "created_seq INTEGER NOT NULL) WITHOUT ROWID",
    ),
    _guard("events", "UPDATE", "1", "events is append-only"),
    _guard("events", "DELETE", "1", "events is append-only"),
    _guard(
        "events", "INSERT",
        "NEW.seq != (SELECT seq FROM ledger_head) + 1 OR NEW.prev_hash != (SELECT event_hash FROM ledger_head)",
        "event chain broken: seq and prev_hash must extend the head",
    ),
    _guard(
        "events", "INSERT",
        "NEW.stream_sequence != COALESCE((SELECT MAX(stream_sequence) FROM events WHERE stream_id = NEW.stream_id), 0) + 1",
        "stream_sequence must be contiguous per stream", label="events_stream",
    ),
    (
        "events_advance_head",
        "CREATE TRIGGER events_advance_head AFTER INSERT ON events BEGIN "
        "UPDATE ledger_head SET seq = NEW.seq, event_hash = NEW.event_hash WHERE id = 1; END",
    ),
    _guard(
        "ledger_head", "UPDATE",
        "NEW.seq != OLD.seq + 1 OR NEW.event_hash != (SELECT event_hash FROM events WHERE seq = NEW.seq)",
        "ledger_head may only advance to the newest event (head)",
    ),
    _guard("ledger_head", "DELETE", "1", "ledger_head is append-only (head)"),
    _guard("ledger_meta", "UPDATE", "1", "ledger_meta is append-only"),
    _guard("ledger_meta", "DELETE", "1", "ledger_meta is append-only"),
    _guard("ledger_meta", "INSERT", "EXISTS (SELECT 1 FROM ledger_head)", "ledger_meta is append-only"),
    _guard("supersession", "UPDATE", "1", "supersession is append-only"),
    _guard("supersession", "DELETE", "1", "supersession is append-only"),
    _guard("supersession", "INSERT", f"NEW.by_seq != {_HEAD_SEQ}", "supersession insert requires the head event"),
    _guard(
        "subject_state", "INSERT",
        f"NEW.version != 1 OR NEW.created_seq != NEW.updated_seq OR NEW.updated_seq != {_HEAD_SEQ}",
        "subject_state insert requires version 1 written by the head event",
    ),
    _guard(
        "subject_state", "UPDATE",
        "NEW.subject_id != OLD.subject_id OR NEW.subject_kind != OLD.subject_kind OR NEW.created_seq != OLD.created_seq "
        f"OR NEW.version != OLD.version + 1 OR NEW.updated_seq != {_HEAD_SEQ} OR NEW.updated_seq <= OLD.updated_seq",
        "subject_state update requires version + 1 written by a fresh head event",
    ),
    _guard("subject_state", "DELETE", "1", "subject_state is append-only"),
    _guard("entity_registry", "INSERT", f"NEW.created_seq != {_HEAD_SEQ}", "entity_registry insert requires the head event"),
    _guard("entity_registry", "UPDATE", "1", "entity_registry is append-only"),
    _guard("entity_registry", "DELETE", "1", "entity_registry is append-only"),
]

TRIGGER_NAMES = frozenset(name for name, sql in SCHEMA if sql.startswith("CREATE TRIGGER"))


def _normalise_sql(sql: str) -> str:
    return " ".join(sql.split())


def genesis_hash(store_id: str, trust_profile: Mapping[str, Any]) -> str:
    return canonical.digest(
        {
            "domain": "cognitive_core.ledger.genesis/1",
            "store_id": store_id,
            "trust_profile": dict(trust_profile),
            "canonical_version": canonical.CANONICAL_VERSION,
            "ledger_format": LEDGER_FORMAT,
        }
    )


def compute_event_hash(fields: Mapping[str, Any]) -> str:
    record: dict[str, Any] = {"domain": "cognitive_core.ledger.event/1"}
    for name in _HASHED_FIELDS:
        value = fields[name]
        record[name] = list(value) if name in ("caused_by", "supersedes") else value
    return canonical.digest(record)


def request_digest(
    kind: str, payload: Any, caused_by: Sequence[str], supersedes: Sequence[str], effective_at: str | None, producer: str
) -> str:
    """Identity of a command for idempotency: everything the caller chose, including who is producing the event."""
    return canonical.digest(
        {
            "kind": kind,
            "payload": payload,
            "caused_by": list(caused_by),
            "supersedes": list(supersedes),
            "effective_at": effective_at,
            "producer": producer,
        }
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _check_time(name: str, value: Any) -> str:
    if type(value) is str and _TIME_RE.match(value):
        try:
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
            return value
        except ValueError:
            pass
    raise InvalidPayload(f"{name} must be an RFC 3339 UTC time like 2026-01-01T00:00:00.000000Z, got {value!r}")


def _event_ids(name: str, values: Any) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise InvalidPayload(f"{name} must be a sequence of event ids")
    ids = tuple(values)
    for value in ids:
        if type(value) is not str or not _EVENT_ID_RE.match(value):
            raise InvalidPayload(f"{name}: {value!r} is not a valid event id")
    if len(set(ids)) != len(ids):
        raise InvalidPayload(f"{name}: duplicate event id")
    return ids


@dataclass(frozen=True)
class Head:
    seq: int
    event_hash: str


@dataclass(frozen=True)
class Event:
    seq: int
    event_id: str
    stream_id: str
    stream_sequence: int
    kind: str
    schema_version: int
    producer: str
    recorded_at: str
    effective_at: str | None
    caused_by: tuple[str, ...]
    supersedes: tuple[str, ...]
    payload: Any
    payload_digest: str
    command_key: str | None
    request_digest: str | None
    prev_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, Any]:
        data = {name: getattr(self, name) for name in self.__dataclass_fields__}
        data["caused_by"] = list(self.caused_by)
        data["supersedes"] = list(self.supersedes)
        return data


@dataclass(frozen=True)
class AppendResult:
    event: Event
    replayed: bool


@dataclass(frozen=True)
class Problem:
    code: str
    detail: str
    seq: int | None = None


@dataclass(frozen=True)
class VerifyReport:
    problems: tuple[Problem, ...]
    head: Head | None
    events: int

    @property
    def ok(self) -> bool:
        return not self.problems

    def raise_if_failed(self) -> None:
        if self.problems:
            shown = "; ".join(f"[{p.code}{'' if p.seq is None else f' seq={p.seq}'}] {p.detail}" for p in self.problems[:8])
            more = "" if len(self.problems) <= 8 else f" (+{len(self.problems) - 8} more)"
            raise LedgerIntegrityError(f"ledger verification failed: {shown}{more}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "events": self.events,
            "head": None if self.head is None else {"seq": self.head.seq, "event_hash": self.head.event_hash},
            "problems": [{"code": p.code, "seq": p.seq, "detail": p.detail} for p in self.problems],
        }


def _decode_json_text(text: str) -> Any:
    return canonical.decode_canonical(text.encode("utf-8"))


class _SqlView(StateView):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @staticmethod
    def _subject(row: Any) -> SubjectState | None:
        if row is None:
            return None
        return SubjectState(row[0], row[1], row[2], row[3], _decode_json_text(row[4]), row[5], row[6])

    _SUBJECT_COLUMNS = "subject_id, subject_kind, version, state, data, created_seq, updated_seq"

    def subject(self, subject_id: str) -> SubjectState | None:
        row = self._conn.execute(
            f"SELECT {self._SUBJECT_COLUMNS} FROM subject_state WHERE subject_id = ?", (subject_id,)
        ).fetchone()
        return self._subject(row)

    def entity(self, entity_id: str) -> EntityRecord | None:
        row = self._conn.execute(
            "SELECT entity_id, entity_kind, data, created_seq FROM entity_registry WHERE entity_id = ?", (entity_id,)
        ).fetchone()
        return None if row is None else EntityRecord(row[0], row[1], _decode_json_text(row[2]), row[3])

    def list_subjects(self, prefix: str) -> list[SubjectState]:
        rows = self._conn.execute(
            f"SELECT {self._SUBJECT_COLUMNS} FROM subject_state WHERE substr(subject_id, 1, ?) = ? ORDER BY subject_id",
            (len(prefix), prefix),
        ).fetchall()
        return [self._subject(row) for row in rows]

    def _insert_subject(self, record: SubjectState) -> None:
        self._conn.execute(
            f"INSERT INTO subject_state ({self._SUBJECT_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (record.subject_id, record.subject_kind, record.version, record.state,
             canonical.encode(record.data).decode("utf-8"), record.created_seq, record.updated_seq),
        )

    def _update_subject(self, record: SubjectState) -> None:
        cursor = self._conn.execute(
            "UPDATE subject_state SET version = ?, state = ?, data = ?, updated_seq = ? WHERE subject_id = ? AND version = ?",
            (record.version, record.state, canonical.encode(record.data).decode("utf-8"), record.updated_seq,
             record.subject_id, record.version - 1),
        )
        if cursor.rowcount != 1:
            raise LedgerIntegrityError(f"subject {record.subject_id!r} changed underneath a held write lock")

    def _insert_entity(self, record: EntityRecord) -> None:
        self._conn.execute(
            "INSERT INTO entity_registry (entity_id, entity_kind, data, created_seq) VALUES (?, ?, ?, ?)",
            (record.entity_id, record.entity_kind, canonical.encode(record.data).decode("utf-8"), record.created_seq),
        )


class Txn:
    """The write transaction handed out by :meth:`Ledger.transact`."""

    def __init__(self, ledger: "Ledger", conn: sqlite3.Connection) -> None:
        self._ledger = ledger
        self._conn = conn
        self.view: StateView = _SqlView(conn)
        self.poisoned = False

    def append(
        self,
        kind: str,
        payload: Any,
        *,
        caused_by: Sequence[str] = (),
        supersedes: Sequence[str] = (),
        effective_at: str | None = None,
        command_key: str | None = None,
        producer: str | None = None,
    ) -> AppendResult:
        if self.poisoned:
            raise LedgerIntegrityError("transaction was poisoned by an earlier write failure; roll it back")
        ledger, conn = self._ledger, self._conn
        causes = _event_ids("caused_by", caused_by)
        supers = _event_ids("supersedes", supersedes)
        if effective_at is not None:
            _check_time("effective_at", effective_at)
        if command_key is not None and (type(command_key) is not str or not _KEY_RE.match(command_key)):
            raise InvalidPayload(f"invalid idempotency key {command_key!r}")
        producer = ledger.producer if producer is None else producer
        if type(producer) is not str or not 0 < len(producer) <= 128:
            raise InvalidPayload("producer must be a non-empty string of at most 128 characters")
        try:
            body = canonical.encode(payload)
        except CanonicalError as exc:
            raise InvalidPayload(f"payload is not canonical JSON: {exc}") from exc
        digest = request_digest(kind, payload, causes, supers, effective_at, producer)

        if command_key is not None:
            row = conn.execute(f"SELECT {_COLUMNS} FROM events WHERE command_key = ?", (command_key,)).fetchone()
            if row is not None:
                if row[14] != digest:
                    raise IdempotencyConflict(
                        f"idempotency key {command_key!r} was already used for different request content"
                    )
                return AppendResult(ledger._event_from_row(row), True)

        event_kind = ledger.registry.get(kind)
        event_kind.validate(payload)
        stream_id = event_kind.stream(payload)
        if type(stream_id) is not str or not 0 < len(stream_id) <= 256:
            raise InvalidPayload("stream id must be a non-empty string of at most 256 characters")

        for target in causes:
            if conn.execute("SELECT 1 FROM events WHERE event_id = ?", (target,)).fetchone() is None:
                raise GuardViolation(f"unknown event {target}")
        target_kinds: list[tuple[str, str]] = []
        for target in supers:
            row = conn.execute("SELECT kind FROM events WHERE event_id = ?", (target,)).fetchone()
            if row is None:
                raise GuardViolation(f"unknown event {target}")
            target_kinds.append((target, row[0]))
        event_kind.check_supersedes(target_kinds)

        head_seq, head_hash, previous_time = conn.execute(
            "SELECT h.seq, h.event_hash, (SELECT e.recorded_at FROM events e WHERE e.seq = h.seq) FROM ledger_head h"
        ).fetchone()
        seq = head_seq + 1
        event_id = ledger._new_id()
        if not _EVENT_ID_RE.match(event_id):
            raise LedgerError(f"id factory produced an invalid event id {event_id!r}")
        recorded_at = _check_time("recorded_at", ledger._clock())
        if previous_time is not None and recorded_at < previous_time:
            # A wall clock that stepped backwards must not make receipt times regress along the chain; seq stays the order.
            recorded_at = previous_time
        stream_sequence = conn.execute(
            "SELECT COALESCE(MAX(stream_sequence), 0) + 1 FROM events WHERE stream_id = ?", (stream_id,)
        ).fetchone()[0]
        meta = EventMeta(seq, event_id, stream_id, stream_sequence, recorded_at, effective_at, causes, supers, command_key)
        ops = event_kind.decide(self.view, payload, meta)
        writes = self.view.plan(list(ops), seq)
        # After decide so a kind's state-machine error (e.g. IllegalTransition) wins over this generic guard.
        for target in supers:
            row = conn.execute("SELECT by_seq FROM supersession WHERE target_event_id = ?", (target,)).fetchone()
            if row is not None:
                raise GuardViolation(f"event {target} is already superseded by seq {row[0]}")

        fields = {
            "seq": seq, "event_id": event_id, "stream_id": stream_id, "stream_sequence": stream_sequence,
            "kind": kind, "schema_version": event_kind.schema_version, "producer": producer,
            "recorded_at": recorded_at, "effective_at": effective_at, "caused_by": causes, "supersedes": supers,
            "payload_digest": canonical.sha256_hex(body),
            "command_key": command_key, "request_digest": digest if command_key is not None else None,
            "prev_hash": head_hash,
        }
        event_hash = compute_event_hash(fields)
        try:
            conn.execute(
                f"INSERT INTO events ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (seq, event_id, stream_id, stream_sequence, kind, event_kind.schema_version, producer, recorded_at,
                 effective_at, canonical.encode(list(causes)).decode(), canonical.encode(list(supers)).decode(), body,
                 fields["payload_digest"], command_key, fields["request_digest"], head_hash, event_hash),
            )
            self.view.commit(writes)
            for target in supers:
                conn.execute("INSERT INTO supersession (target_event_id, by_seq) VALUES (?, ?)", (target, seq))
        except sqlite3.Error as exc:
            self.poisoned = True
            raise LedgerIntegrityError(f"ledger write rejected by the database: {exc}") from exc
        except BaseException:
            self.poisoned = True
            raise
        event = Event(seq, event_id, stream_id, stream_sequence, kind, event_kind.schema_version, producer, recorded_at,
                      effective_at, causes, supers, payload, fields["payload_digest"], command_key,
                      fields["request_digest"], head_hash, event_hash)
        return AppendResult(event, False)


class Ledger:
    def __init__(
        self,
        path: Path,
        registry: KindRegistry,
        *,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
        producer: str = DEFAULT_PRODUCER,
    ) -> None:
        self.path = Path(path)
        self.registry = registry
        self.producer = producer
        self._clock = clock or _utc_now
        self._new_id = id_factory or (lambda: str(uuid.uuid4()))
        self._conn: sqlite3.Connection | None = None
        self._meta: dict[str, str] | None = None

    # -- lifecycle ---------------------------------------------------------------------------

    @staticmethod
    def _connect(path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        registry: KindRegistry,
        store_id: str,
        trust_profile: Mapping[str, Any] | None = None,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
        producer: str = DEFAULT_PRODUCER,
    ) -> "Ledger":
        path = Path(path)
        profile = require_supported(TRUST_PROFILE if trust_profile is None else trust_profile)
        if type(store_id) is not str or not _STORE_ID_RE.match(store_id):
            raise LedgerError("store_id must match [A-Za-z0-9._-]{1,64}")
        if path.exists():
            raise LedgerError(f"ledger already exists at {path}")
        ledger = cls(path, registry, clock=clock, id_factory=id_factory, producer=producer)
        conn = ledger._conn = cls._connect(path)
        try:
            if conn.execute("PRAGMA journal_mode = WAL").fetchone()[0].lower() != "wal":
                raise LedgerError("SQLite could not enable write-ahead logging on this filesystem")
            conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            conn.execute(f"PRAGMA user_version = {LEDGER_FORMAT}")
            genesis = genesis_hash(store_id, profile)
            conn.execute("BEGIN IMMEDIATE")
            for name, sql in SCHEMA:
                if sql.startswith("CREATE TRIGGER"):
                    continue
                conn.execute(sql)
            meta = {
                "store_id": store_id,
                "trust_profile": canonical.encode(profile).decode(),
                "canonical_version": canonical.CANONICAL_VERSION,
                "ledger_format": str(LEDGER_FORMAT),
                "genesis_hash": genesis,
                "created_at": ledger._clock(),
            }
            conn.executemany("INSERT INTO ledger_meta (key, value) VALUES (?, ?)", sorted(meta.items()))
            conn.execute("INSERT INTO ledger_head (id, seq, event_hash) VALUES (1, 0, ?)", (genesis,))
            for name, sql in SCHEMA:
                if sql.startswith("CREATE TRIGGER"):
                    conn.execute(sql)
            conn.execute("COMMIT")
        except BaseException:
            ledger._conn = None
            conn.close()
            for suffix in ("", "-wal", "-shm"):
                Path(str(path) + suffix).unlink(missing_ok=True)
            raise
        return ledger

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        registry: KindRegistry,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
        producer: str = DEFAULT_PRODUCER,
    ) -> "Ledger":
        path = Path(path)
        if not path.is_file():
            raise LedgerError(f"no ledger at {path}")
        ledger = cls(path, registry, clock=clock, id_factory=id_factory, producer=producer)
        conn = ledger._conn = cls._connect(path)
        try:
            app_id = conn.execute("PRAGMA application_id").fetchone()[0]
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if app_id != APPLICATION_ID:
                raise LedgerError(f"{path} is not a cognitive-core ledger")
            if version != LEDGER_FORMAT:
                raise LedgerError(f"unsupported ledger format version {version}")
            ledger.meta()
        except BaseException:
            ledger._conn = None
            conn.close()
            raise
        return ledger

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise LedgerError("ledger is closed")
        return self._conn

    # -- writes ------------------------------------------------------------------------------

    def _check_head(self, conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT seq, event_hash FROM ledger_head").fetchone()
        if row is None:
            raise LedgerIntegrityError("ledger head row is missing")
        last = conn.execute("SELECT seq, event_hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        expected = (0, self.meta()["genesis_hash"]) if last is None else tuple(last)
        if tuple(row) != expected:
            raise LedgerIntegrityError(f"ledger head {tuple(row)} does not match the last event {expected}")

    @contextmanager
    def transact(self) -> Iterator[Txn]:
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise LedgerError(f"could not acquire the ledger write lock: {exc}") from exc
        txn = Txn(self, conn)
        try:
            self._check_head(conn)
            yield txn
        except BaseException:
            self._rollback(conn)
            raise
        if txn.poisoned:
            self._rollback(conn)
            raise LedgerIntegrityError("transaction rolled back: an earlier write in it failed")
        try:
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            self._rollback(conn)
            raise LedgerError(f"commit failed: {exc}") from exc

    @staticmethod
    def _rollback(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def append(self, kind: str, payload: Any, **kwargs: Any) -> AppendResult:
        with self.transact() as txn:
            return txn.append(kind, payload, **kwargs)

    # -- reads -------------------------------------------------------------------------------

    def meta(self) -> dict[str, Any]:
        if self._meta is None:
            rows = dict(self._connection().execute("SELECT key, value FROM ledger_meta").fetchall())
            missing = {"store_id", "trust_profile", "canonical_version", "ledger_format", "genesis_hash"} - set(rows)
            if missing:
                raise LedgerIntegrityError(f"ledger_meta is missing {sorted(missing)}")
            self._meta = rows
        rows = self._meta
        return {
            "store_id": rows["store_id"],
            "trust_profile": _decode_json_text(rows["trust_profile"]),
            "canonical_version": rows["canonical_version"],
            "ledger_format": int(rows["ledger_format"]),
            "genesis_hash": rows["genesis_hash"],
            "created_at": rows.get("created_at"),
        }

    def head(self) -> Head:
        row = self._connection().execute("SELECT seq, event_hash FROM ledger_head").fetchone()
        if row is None:
            raise LedgerIntegrityError("ledger head row is missing")
        return Head(row[0], row[1])

    def _event_from_row(self, row: Sequence[Any]) -> Event:
        payload_bytes = bytes(row[11])
        if canonical.sha256_hex(payload_bytes) != row[12]:
            raise LedgerIntegrityError(f"event seq {row[0]}: payload does not match its recorded digest")
        try:
            payload = canonical.decode_canonical(payload_bytes)
            causes = tuple(_decode_json_text(row[9]))
            supers = tuple(_decode_json_text(row[10]))
        except CanonicalError as exc:
            raise LedgerIntegrityError(f"event seq {row[0]} is not canonical: {exc}") from exc
        return Event(row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], causes, supers, payload,
                     row[12], row[13], row[14], row[15], row[16])

    def event(self, seq: int) -> Event | None:
        row = self._connection().execute(f"SELECT {_COLUMNS} FROM events WHERE seq = ?", (seq,)).fetchone()
        return None if row is None else self._event_from_row(row)

    def event_by_id(self, event_id: str) -> Event | None:
        row = self._connection().execute(f"SELECT {_COLUMNS} FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return None if row is None else self._event_from_row(row)

    def events(self, after: int = 0, until: int | None = None) -> Iterator[Event]:
        conn = self._connection()
        cursor = after
        while True:
            limit = "" if until is None else " AND seq <= ?"
            params: tuple[Any, ...] = (cursor,) if until is None else (cursor, until)
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM events WHERE seq > ?{limit} ORDER BY seq LIMIT 500", params
            ).fetchall()
            if not rows:
                return
            for row in rows:
                yield self._event_from_row(row)
            cursor = rows[-1][0]

    def stream_events(self, stream_id: str) -> Iterator[Event]:
        rows = self._connection().execute(
            f"SELECT {_COLUMNS} FROM events WHERE stream_id = ? ORDER BY stream_sequence", (stream_id,)
        ).fetchall()
        return iter([self._event_from_row(row) for row in rows])

    def superseded_by(self, event_id: str) -> int | None:
        row = self._connection().execute(
            "SELECT by_seq FROM supersession WHERE target_event_id = ?", (event_id,)
        ).fetchone()
        return None if row is None else row[0]

    def subject(self, subject_id: str) -> SubjectState | None:
        return _SqlView(self._connection()).subject(subject_id)

    def subjects(self, prefix: str = "") -> list[SubjectState]:
        return _SqlView(self._connection()).list_subjects(prefix)

    def entity(self, entity_id: str) -> EntityRecord | None:
        return _SqlView(self._connection()).entity(entity_id)

    # -- verification ------------------------------------------------------------------------

    def verify(self, expected_head: Head | None = None) -> VerifyReport:
        conn = self._connection()
        problems: list[Problem] = []

        def add(code: str, detail: str, seq: int | None = None) -> None:
            problems.append(Problem(code, detail, seq))

        conn.execute("BEGIN")
        try:
            head_row = conn.execute("SELECT seq, event_hash FROM ledger_head").fetchone()
            count = self._verify_inside_snapshot(conn, add, head_row, expected_head)
        finally:
            conn.execute("COMMIT")
        head = None if head_row is None else Head(head_row[0], head_row[1])
        return VerifyReport(tuple(problems), head, count)

    def _verify_inside_snapshot(
        self, conn: sqlite3.Connection, add: Callable[..., None], head_row: Any, expected_head: Head | None
    ) -> int:
        integrity = [row[0] for row in conn.execute("PRAGMA integrity_check").fetchall()]
        if integrity != ["ok"]:
            add("sqlite_integrity", "; ".join(integrity[:5]))

        actual = {
            name: _normalise_sql(sql)
            for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL").fetchall()
        }
        expected = {name: _normalise_sql(sql) for name, sql in SCHEMA}
        for name in sorted(expected.keys() - actual.keys()):
            add("schema", f"missing schema object {name}")
        for name in sorted(actual.keys() - expected.keys()):
            add("schema", f"unexpected schema object {name}")
        for name in sorted(expected.keys() & actual.keys()):
            if expected[name] != actual[name]:
                add("schema", f"schema object {name} was modified")

        meta_rows = dict(conn.execute("SELECT key, value FROM ledger_meta").fetchall())
        genesis: str | None = None
        try:
            profile = _decode_json_text(meta_rows["trust_profile"])
            require_supported(profile)
            genesis = genesis_hash(meta_rows["store_id"], profile)
            if meta_rows.get("genesis_hash") != genesis:
                add("genesis", "genesis hash does not match store id and trust profile")
            if meta_rows.get("canonical_version") != canonical.CANONICAL_VERSION or meta_rows.get("ledger_format") != str(LEDGER_FORMAT):
                add("genesis", "unsupported canonical or ledger format version")
        except Exception as exc:  # noqa: BLE001 - any malformed metadata is an integrity finding
            add("genesis", f"ledger metadata unreadable: {exc}")

        view = MemoryView()
        fold_ok = genesis is not None
        previous_hash = genesis
        expected_seq = 1
        count = 0
        last: tuple[int, str] | None = None
        previous_time: str | None = None
        id_to_seq: dict[str, int] = {}
        superseded: dict[str, int] = {}
        stream_counts: dict[str, int] = {}
        keys: set[str] = set()
        hash_by_seq: dict[int, str] = {}
        kind_by_id: dict[str, str] = {}

        cursor = conn.execute(f"SELECT {_COLUMNS} FROM events ORDER BY seq")
        for row in cursor:
            count += 1
            seq = row[0]
            try:
                fold_ok = self._verify_event(
                    row, add, view, fold_ok, previous_hash, expected_seq, id_to_seq, superseded, stream_counts, keys,
                    kind_by_id,
                )
            except Exception as exc:  # noqa: BLE001
                fold_ok = False
                add("malformed", f"event row unreadable: {exc!r}", seq if isinstance(seq, int) else None)
            expected_seq = (seq if isinstance(seq, int) else expected_seq) + 1
            previous_hash = row[16]
            last = (seq, row[16])
            if isinstance(seq, int):
                hash_by_seq[seq] = row[16]
            stamp = row[7]
            if isinstance(stamp, str) and _TIME_RE.match(stamp):
                if previous_time is not None and stamp < previous_time:
                    add("time_order", f"recorded_at {stamp} is earlier than the previous event's {previous_time}", seq)
                previous_time = stamp

        expected_head_row = (0, genesis) if last is None else last
        if head_row is None or tuple(head_row) != tuple(expected_head_row):
            add("head", f"ledger head {None if head_row is None else tuple(head_row)} does not match the last event {expected_head_row}")

        if fold_ok:
            self._compare_state(conn, add, view)
        recorded = {row[0]: row[1] for row in conn.execute("SELECT target_event_id, by_seq FROM supersession")}
        if recorded != superseded:
            add("supersession", "supersession table does not match the events' supersedes links")

        if expected_head is not None:
            known = genesis if expected_head.seq == 0 else hash_by_seq.get(expected_head.seq)
            if known != expected_head.event_hash:
                add("pinned_head", f"pinned head {expected_head} is not a prefix of this ledger")
        return count

    def _verify_event(
        self, row: Any, add: Callable[..., None], view: MemoryView, fold_ok: bool, previous_hash: str | None,
        expected_seq: int, id_to_seq: dict[str, int], superseded: dict[str, int], stream_counts: dict[str, int],
        keys: set[str], kind_by_id: dict[str, str],
    ) -> bool:
        (seq, event_id, stream_id, stream_sequence, kind, schema_version, producer, recorded_at, effective_at,
         caused_text, supers_text, payload_blob, payload_digest, command_key, req_digest, prev_hash, event_hash) = row
        if seq != expected_seq:
            add("seq_gap", f"expected seq {expected_seq}, found {seq}", seq)
            fold_ok = False
        if prev_hash != previous_hash:
            add("chain", "prev_hash does not match the previous event hash", seq)
        if not isinstance(event_id, str) or not _EVENT_ID_RE.match(event_id):
            add("event_id", "malformed event id", seq)
        elif event_id in id_to_seq:
            add("event_id", "duplicate event id", seq)
        else:
            id_to_seq[event_id] = seq
            kind_by_id[event_id] = kind
        if not isinstance(recorded_at, str) or not _TIME_RE.match(recorded_at):
            add("time", "recorded_at is not RFC 3339 UTC", seq)

        payload_bytes = bytes(payload_blob)
        if canonical.sha256_hex(payload_bytes) != payload_digest:
            add("payload_digest", "payload bytes do not match the recorded digest", seq)
        payload: Any = None
        try:
            payload = canonical.decode_canonical(payload_bytes)
        except CanonicalError as exc:
            add("payload", f"payload is not canonical JSON: {exc}", seq)
            fold_ok = False
        causes = _decode_json_text(caused_text)
        supers = _decode_json_text(supers_text)

        hashed = {
            "seq": seq, "event_id": event_id, "stream_id": stream_id, "stream_sequence": stream_sequence,
            "kind": kind, "schema_version": schema_version, "producer": producer, "recorded_at": recorded_at,
            "effective_at": effective_at, "caused_by": causes, "supersedes": supers,
            "payload_digest": payload_digest, "command_key": command_key, "request_digest": req_digest,
            "prev_hash": prev_hash,
        }
        if compute_event_hash(hashed) != event_hash:
            add("event_hash", "event hash does not match its contents", seq)

        stream_counts[stream_id] = stream_counts.get(stream_id, 0) + 1
        if stream_sequence != stream_counts[stream_id]:
            add("stream_sequence", f"stream {stream_id!r} sequence {stream_sequence} is not contiguous", seq)

        for target in (*causes, *supers):
            if target not in id_to_seq or id_to_seq[target] >= seq:
                add("link", f"references unknown or later event {target}", seq)
        for target in supers:
            if target in superseded:
                add("link", f"event {target} is superseded twice", seq)
            superseded[target] = seq

        if command_key is None:
            if req_digest is not None:
                add("request_digest", "request digest recorded without an idempotency key", seq)
        else:
            if command_key in keys:
                add("idempotency", f"idempotency key {command_key!r} appears twice", seq)
            keys.add(command_key)
            if payload is not None and req_digest != request_digest(kind, payload, causes, supers, effective_at, producer):
                add("request_digest", "request digest does not match the recorded request", seq)

        try:
            event_kind = self.registry.get(kind, schema_version)
        except UnknownKind as exc:
            add("unknown_kind", str(exc), seq)
            return False
        if payload is None:
            return False
        try:
            event_kind.validate(payload)
            event_kind.check_supersedes((target, kind_by_id.get(target, "")) for target in supers)
            if event_kind.stream(payload) != stream_id:
                add("stream_mismatch", f"stream {stream_id!r} is not the stream this kind assigns", seq)
                return False
            if not fold_ok:
                return False
            meta = EventMeta(seq, event_id, stream_id, stream_sequence, recorded_at, effective_at, tuple(causes),
                             tuple(supers), command_key)
            view.apply(list(event_kind.decide(view, payload, meta)), seq)
        except Exception as exc:  # noqa: BLE001 - a replay failure of any kind is a finding
            add("replay_rejected", f"event is not legal on replay: {exc}", seq)
            return False
        return fold_ok

    @staticmethod
    def _compare_state(conn: sqlite3.Connection, add: Callable[..., None], view: MemoryView) -> None:
        stored_subjects = {
            row[0]: tuple(row)
            for row in conn.execute(
                "SELECT subject_id, subject_kind, version, state, data, created_seq, updated_seq FROM subject_state"
            )
        }
        folded_subjects = {
            s.subject_id: (s.subject_id, s.subject_kind, s.version, s.state, canonical.encode(s.data).decode(),
                           s.created_seq, s.updated_seq)
            for s in view.subjects.values()
        }
        stored_entities = {
            row[0]: tuple(row) for row in conn.execute("SELECT entity_id, entity_kind, data, created_seq FROM entity_registry")
        }
        folded_entities = {
            e.entity_id: (e.entity_id, e.entity_kind, canonical.encode(e.data).decode(), e.created_seq)
            for e in view.entities.values()
        }
        for label, stored, folded in (("subject", stored_subjects, folded_subjects), ("entity", stored_entities, folded_entities)):
            for key in sorted(stored.keys() | folded.keys()):
                if stored.get(key) != folded.get(key):
                    add("state_divergence", f"{label} {key!r} differs from the state folded from the event log")
