"""A rebuildable SQLite projection of the ledger as a typed temporal hypergraph.

The ledger is the only authority. This file is a disposable, watermarked read model: it records the last
ledger event it folded (``watermark_seq`` and that event's hash), the projector version and the store id.
A projection whose watermark hash is not the ledger's hash at that sequence, or that was built for another
store, is *refused* (:class:`ProjectionDivergence`) rather than silently repaired; ``rebuild`` drops and
replays it, and ``verify`` compares it against a clean in-memory replay. Commands never read this file.

Query semantics (every fact remembers the ledger event that introduced it):

* ``as_of=N`` restricts to facts introduced by events with ``seq <= N``.
* ``view="believed"`` applies only supersession links that existed at ``as_of`` (what was believed then).
* ``view="corrected"`` applies every supersession link known at the watermark (what is known now about then).
* ``include_superseded=True`` keeps superseded facts visible; ``snapshot().superseded`` lists the applicable links.

The file uses a rollback journal (not WAL) and short-lived connections, so it can be copied or deleted.
"""

from __future__ import annotations

import sqlite3
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from . import canonical
from .artifacts import ArtifactRef
from .errors import InvalidQuery, LedgerError, ProjectionDivergence
from .graph_schema import GraphSchema
from .ledger import Event, Ledger, Problem
from .lifecycle import final_run_state

PROJECTOR_VERSION = "graph-projector/2"
VIEWS = ("believed", "corrected")
PROVENANCE_DIRECTIONS = ("up", "down")
# Membership edges describe structure (an attempt belongs to a run), not derivation; provenance skips them.
STRUCTURAL_RELATIONS = ("Attempted",)

_TABLES = (
    ("g_meta", "key"),
    ("g_entity", "entity_id"),
    ("g_relation", "relation_id"),
    ("g_incidence", "relation_id, direction, role, ordinal"),
    ("g_assertion", "assertion_id"),
    ("g_supersession", "target_event_id"),
)

_DDL = (
    "CREATE TABLE IF NOT EXISTS g_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS g_entity (
        entity_id TEXT PRIMARY KEY, entity_kind TEXT NOT NULL, artifact TEXT, attributes TEXT NOT NULL,
        event_seq INTEGER NOT NULL, event_id TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS g_relation (
        relation_id TEXT PRIMARY KEY, relation_kind TEXT NOT NULL, attributes TEXT NOT NULL,
        event_seq INTEGER NOT NULL, event_id TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS g_relation_kind ON g_relation (relation_kind)",
    """CREATE TABLE IF NOT EXISTS g_incidence (
        relation_id TEXT NOT NULL, direction TEXT NOT NULL, role TEXT NOT NULL, ordinal INTEGER NOT NULL,
        position INTEGER NOT NULL, entity_id TEXT NOT NULL, PRIMARY KEY (relation_id, direction, role, ordinal))""",
    "CREATE INDEX IF NOT EXISTS g_incidence_entity ON g_incidence (entity_id, direction)",
    """CREATE TABLE IF NOT EXISTS g_assertion (
        assertion_id TEXT PRIMARY KEY, subject_id TEXT NOT NULL, predicate TEXT NOT NULL, object_entity TEXT,
        value TEXT, evidence TEXT, status TEXT NOT NULL, event_seq INTEGER NOT NULL, event_id TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS g_assertion_subject ON g_assertion (subject_id, predicate)",
    """CREATE TABLE IF NOT EXISTS g_supersession (
        target_event_id TEXT PRIMARY KEY, target_seq INTEGER NOT NULL, by_seq INTEGER NOT NULL,
        by_event_id TEXT NOT NULL, reason TEXT, authority TEXT)""",
)


def _j(value: Any) -> str:
    return canonical.encode(value).decode("utf-8")


def _unj(text: str | None) -> Any:
    return None if text is None else canonical.decode_canonical(text.encode("utf-8"))


# --- results ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionStatus:
    projector_version: str
    watermark_seq: int
    watermark_hash: str
    head_seq: int
    lag: int

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class GraphSnapshot:
    entities: tuple[dict[str, Any], ...]
    relations: tuple[dict[str, Any], ...]
    assertions: tuple[dict[str, Any], ...]
    superseded: tuple[dict[str, Any], ...]
    as_of: int
    view: str
    include_superseded: bool
    watermark_seq: int
    projector_version: str
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": list(self.entities), "relations": list(self.relations), "assertions": list(self.assertions),
            "superseded": list(self.superseded), "as_of": self.as_of, "view": self.view,
            "include_superseded": self.include_superseded, "watermark_seq": self.watermark_seq,
            "projector_version": self.projector_version, "digest": self.digest,
        }


@dataclass(frozen=True)
class Provenance:
    """``entities`` maps each reached entity (the root excluded) to its shortest distance from the root."""

    root: str
    direction: str
    entities: dict[str, int]
    relations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"root": self.root, "direction": self.direction, "entities": dict(self.entities), "relations": list(self.relations)}


@dataclass(frozen=True)
class ProjectionReport:
    problems: tuple[Problem, ...]
    status: ProjectionStatus | None

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "status": None if self.status is None else self.status.to_dict(),
            "problems": [{"code": p.code, "detail": p.detail} for p in self.problems],
        }


@dataclass(frozen=True)
class _Scope:
    as_of: int
    view: str
    include_superseded: bool
    watermark: int
    link_limit: int

    def where(self, alias: str) -> tuple[str, tuple[int, ...]]:
        clause = f"{alias}.event_seq <= ?"
        params: list[int] = [self.as_of]
        if not self.include_superseded:
            clause += f" AND {alias}.event_id NOT IN (SELECT target_event_id FROM g_supersession WHERE by_seq <= ?)"
            params.append(self.link_limit)
        return clause, tuple(params)


# --- folding ledger events into rows ---------------------------------------------------------------


def _put_entity(
    conn: sqlite3.Connection, event: Event, entity_id: str, kind: str, artifact: Any, attributes: Any, *, ignore: bool = False
) -> None:
    conn.execute(
        f"INSERT {'OR IGNORE ' if ignore else ''}INTO g_entity VALUES (?, ?, ?, ?, ?, ?)",
        (entity_id, kind, None if artifact is None else _j(artifact), _j(attributes), event.seq, event.event_id),
    )


def _put_relation(
    conn: sqlite3.Connection, event: Event, relation_id: str, kind: str, incidences: Iterable[dict[str, str]], attributes: Any
) -> None:
    conn.execute("INSERT INTO g_relation VALUES (?, ?, ?, ?, ?)", (relation_id, kind, _j(attributes), event.seq, event.event_id))
    ordinals: dict[tuple[str, str], int] = {}
    for position, incidence in enumerate(incidences):
        key = (incidence["direction"], incidence["role"])
        ordinal = ordinals.get(key, 0)
        ordinals[key] = ordinal + 1
        conn.execute(
            "INSERT INTO g_incidence VALUES (?, ?, ?, ?, ?, ?)",
            (relation_id, key[0], key[1], ordinal, position, incidence["entity_id"]),
        )


def _put_assertion(
    conn: sqlite3.Connection, event: Event, assertion_id: str, subject_id: str, predicate: str, object_entity: str | None,
    value: Any, evidence: Any, status: str,
) -> None:
    conn.execute(
        "INSERT INTO g_assertion VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (assertion_id, subject_id, predicate, object_entity, None if value is None else _j(value),
         None if evidence is None else _j(evidence), status, event.seq, event.event_id),
    )


def _attempt_count(conn: sqlite3.Connection, run_id: str) -> int:
    prefix = f"attempt/{run_id}/"
    return conn.execute(
        "SELECT COUNT(*) FROM g_entity WHERE entity_kind = 'Attempt' AND substr(entity_id, 1, ?) = ?", (len(prefix), prefix)
    ).fetchone()[0]


def _fold_entity_declared(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_entity(conn, event, p["entity_id"], p["entity_kind"], p["artifact"], p["attributes"])


def _fold_relation_asserted(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_relation(conn, event, p["relation_id"], p["relation_kind"], p["incidences"], p["attributes"])


def _fold_assertion_made(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_assertion(conn, event, p["assertion_id"], p["subject_id"], p["predicate"], p["object_entity"], p["value"], p["evidence"], p["status"])


def _fold_epoch_opened(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_entity(conn, event, p["epoch_id"], "Epoch", p["artifact"], {"lineage": p["lineage"], "ordinal": p["ordinal"]})


def _fold_epoch_succeeded(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_entity(conn, event, p["epoch_id"], "Epoch", p["artifact"], {"lineage": p["lineage"], "ordinal": p["ordinal"]})
    _put_relation(
        conn, event, f"lifecycle/succession/{p['epoch_id']}", "Succession",
        [
            {"direction": "in", "role": "predecessor", "entity_id": p["predecessor"]["epoch_id"]},
            {"direction": "out", "role": "successor", "entity_id": p["epoch_id"]},
        ],
        {"reason": p["reason"], "authorized_by": p["authorized_by"]},
    )


def artifact_entity_id(ref: ArtifactRef | Mapping[str, Any]) -> str:
    """The projected Artifact entity for one full artifact reference.

    Identity is the whole reference (digest, length, media type, schema), so two specs with the same bytes but a
    different declared schema are different entities. The byte digest stays a prefix, so ``artifact/<digest>/`` finds
    every reference to the same bytes.
    """
    document = ref.to_dict() if isinstance(ref, ArtifactRef) else dict(ref)
    return f"artifact/{document['digest']}/{canonical.digest(document)}"


def _fold_run_proposed(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    run_entity, spec_entity = f"run/{p['run_id']}", artifact_entity_id(p["spec"])
    # Runs that share a full spec reference share this one Artifact entity; each run still has its own Instantiate relation.
    _put_entity(conn, event, spec_entity, "Artifact", p["spec"], {}, ignore=True)
    _put_entity(
        conn, event, run_entity, "Run", None,
        {"campaign_id": p["campaign_id"], "iteration": p["iteration"], "epoch_id": p["epoch_id"], "epoch_digest": p["epoch_digest"]},
    )
    _put_relation(
        conn, event, f"lifecycle/instantiate/{p['run_id']}", "Instantiate",
        [
            {"direction": "in", "role": "epoch", "entity_id": p["epoch_id"]},
            {"direction": "in", "role": "spec", "entity_id": spec_entity},
            {"direction": "out", "role": "run", "entity_id": run_entity},
        ],
        {},
    )


def _fold_attempt_started(conn: sqlite3.Connection, event: Event) -> None:
    run_id = event.payload["run_id"]
    run_entity = f"run/{run_id}"
    row = conn.execute("SELECT attributes FROM g_entity WHERE entity_id = ?", (run_entity,)).fetchone()
    if row is None:
        raise ProjectionDivergence(f"seq {event.seq}: attempt started for unknown run {run_id}")
    number = _attempt_count(conn, run_id) + 1
    attempt_entity = f"attempt/{run_id}/{number}"
    _put_entity(conn, event, attempt_entity, "Attempt", None, {"run_id": run_id, "epoch_id": _unj(row[0])["epoch_id"], "number": number})
    _put_relation(
        conn, event, f"lifecycle/attempted/{run_id}/{number}", "Attempted",
        [{"direction": "in", "role": "run", "entity_id": run_entity}, {"direction": "out", "role": "attempt", "entity_id": attempt_entity}],
        {},
    )


def _fold_attempt_finished(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    run_id, number = p["run_id"], p["attempt_number"]
    _put_assertion(
        conn, event, f"lifecycle/attempt-outcome/{run_id}/{number}", f"attempt/{run_id}/{number}", "outcome", None,
        {"attempt_number": number, "outcome": p["outcome"], "cost": p["cost"], "failure": p["failure"]}, p["result"], "observed",
    )


def _fold_run_finished(conn: sqlite3.Connection, event: Event) -> None:
    run_id = event.payload["run_id"]
    attempts = _attempt_count(conn, run_id)
    row = conn.execute("SELECT value FROM g_assertion WHERE assertion_id = ?", (f"lifecycle/attempt-outcome/{run_id}/{attempts}",)).fetchone()
    if row is None:
        raise ProjectionDivergence(f"seq {event.seq}: run {run_id} finished without a recorded final attempt outcome")
    state = final_run_state(_unj(row[0])["outcome"])
    _put_assertion(
        conn, event, f"lifecycle/run-final/{run_id}", f"run/{run_id}", "final_state", None, {"state": state, "attempts": attempts}, None, "observed"
    )


def _fold_run_cancelled(conn: sqlite3.Connection, event: Event) -> None:
    run_id = event.payload["run_id"]
    _put_assertion(
        conn, event, f"lifecycle/run-cancelled/{run_id}", f"run/{run_id}", "cancelled", None, {"reason": event.payload["reason"]}, None, "observed"
    )


def _fold_run_invalidated(conn: sqlite3.Connection, event: Event) -> None:
    p = event.payload
    _put_assertion(
        conn, event, f"lifecycle/run-invalidated/{p['run_id']}", f"run/{p['run_id']}", "invalidated", None,
        {"reason": p["reason"], "authority": p["authority"]}, None, "observed",
    )


_FOLDS: dict[str, Callable[[sqlite3.Connection, Event], None]] = {
    "EntityDeclared": _fold_entity_declared,
    "RelationAsserted": _fold_relation_asserted,
    "AssertionMade": _fold_assertion_made,
    "EpochOpened": _fold_epoch_opened,
    "EpochSucceeded": _fold_epoch_succeeded,
    "RunProposed": _fold_run_proposed,
    "AttemptStarted": _fold_attempt_started,
    "AttemptFinished": _fold_attempt_finished,
    "RunFinished": _fold_run_finished,
    "RunCancelled": _fold_run_cancelled,
    "RunInvalidated": _fold_run_invalidated,
}


class GraphProjection:
    """Read model over a :class:`Ledger`. All queries catch up first unless ``sync=False``."""

    def __init__(self, ledger: Ledger, schema: GraphSchema, path: Path) -> None:
        self.ledger = ledger
        self.schema = schema
        self.path = Path(path)

    @property
    def projector_version(self) -> str:
        return f"{PROJECTOR_VERSION}+schema.{self.schema.digest[:16]}"

    # -- storage ---------------------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30.0, isolation_level=None)

    @staticmethod
    def _memory() -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", isolation_level=None)
        for statement in _DDL:
            conn.execute(statement)
        return conn

    @staticmethod
    def _read_meta(conn: sqlite3.Connection) -> dict[str, str]:
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'g_meta'").fetchone() is None:
                return {}
            return dict(conn.execute("SELECT key, value FROM g_meta").fetchall())
        except sqlite3.DatabaseError as exc:
            raise ProjectionDivergence(f"projection file is unreadable ({exc}); rebuild it") from exc

    @staticmethod
    def _rollback(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _genesis(self) -> str:
        return self.ledger.meta()["genesis_hash"]

    def _reset(self, conn: sqlite3.Connection) -> None:
        for table, _ in _TABLES:
            conn.execute(f"DELETE FROM {table}")
        self._write_meta(conn, 0, self._genesis())

    def _write_meta(self, conn: sqlite3.Connection, seq: int, event_hash: str) -> None:
        rows = {
            "projector_version": self.projector_version, "store_id": self.ledger.meta()["store_id"],
            "watermark_seq": str(seq), "watermark_hash": event_hash,
        }
        for key, value in rows.items():
            conn.execute("INSERT OR REPLACE INTO g_meta VALUES (?, ?)", (key, value))

    def _fold(self, conn: sqlite3.Connection, after: int, until: int) -> tuple[int, str] | None:
        last: tuple[int, str] | None = None
        for event in self.ledger.events(after=after, until=until):
            try:
                fold = _FOLDS.get(event.kind)
                if fold is not None:
                    fold(conn, event)
                for target in event.supersedes:
                    target_event = self.ledger.event_by_id(target)
                    if target_event is None:
                        raise ProjectionDivergence(f"seq {event.seq}: supersedes unknown event {target}")
                    reason, authority = event.payload.get("reason"), event.payload.get("authority")
                    conn.execute(
                        "INSERT INTO g_supersession VALUES (?, ?, ?, ?, ?, ?)",
                        (target, target_event.seq, event.seq, event.event_id,
                         reason if type(reason) is str else None, authority if type(authority) is str else None),
                    )
            except ProjectionDivergence:
                raise
            except (sqlite3.Error, KeyError, TypeError, ValueError) as exc:
                raise ProjectionDivergence(f"cannot fold event seq {event.seq} ({event.kind}): {exc!r}") from exc
            last = (event.seq, event.event_hash)
        return last

    # -- catch-up --------------------------------------------------------------------------------

    def status(self) -> ProjectionStatus:
        """What is persisted right now; never writes. A missing or other-version file reports watermark 0."""
        head = self.ledger.head()
        seq, event_hash = 0, self._genesis()
        if self.path.exists():
            conn = self._connect()
            try:
                meta = self._read_meta(conn)
            finally:
                conn.close()
            if meta.get("projector_version") == self.projector_version:
                seq, event_hash = int(meta["watermark_seq"]), meta["watermark_hash"]
        return ProjectionStatus(self.projector_version, seq, event_hash, head.seq, head.seq - seq)

    def sync(self) -> ProjectionStatus:
        """Fold every committed event after the watermark in one write transaction on the projection file."""
        conn = self._connect()
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
                for statement in _DDL:
                    conn.execute(statement)
                self._catch_up(conn)
                conn.execute("COMMIT")
            except sqlite3.DatabaseError as exc:
                self._rollback(conn)
                raise ProjectionDivergence(f"projection file could not be updated ({exc}); rebuild it") from exc
            except BaseException:
                self._rollback(conn)
                raise
        finally:
            conn.close()
        return self.status()

    def _catch_up(self, conn: sqlite3.Connection) -> None:
        head = self.ledger.head()  # read after taking the write lock so a concurrent syncer cannot be ahead of us
        meta = dict(conn.execute("SELECT key, value FROM g_meta").fetchall())
        if meta.get("projector_version") != self.projector_version:
            self._reset(conn)  # a new projector or schema version is an upgrade, not corruption
            meta = dict(conn.execute("SELECT key, value FROM g_meta").fetchall())
        store_id = self.ledger.meta()["store_id"]
        if meta.get("store_id") != store_id:
            raise ProjectionDivergence(f"projection was built for store {meta.get('store_id')!r}, not {store_id!r}; rebuild it")
        watermark = int(meta["watermark_seq"])
        if watermark > head.seq:
            raise ProjectionDivergence(f"projection watermark {watermark} is ahead of the ledger head {head.seq}; rebuild it")
        known = self._genesis() if watermark == 0 else getattr(self.ledger.event(watermark), "event_hash", None)
        if known != meta["watermark_hash"]:
            raise ProjectionDivergence(f"projection watermark hash at seq {watermark} is not the ledger's; rebuild it")
        last = self._fold(conn, watermark, head.seq)
        if last is not None:
            self._write_meta(conn, *last)

    def drop(self) -> None:
        for suffix in ("", "-journal", "-wal", "-shm"):
            Path(str(self.path) + suffix).unlink(missing_ok=True)

    def rebuild(self) -> ProjectionStatus:
        self.drop()
        return self.sync()

    def verify(self) -> ProjectionReport:
        """Catch up, then compare every table with a clean in-memory replay of the same ledger prefix."""
        problems: list[Problem] = []
        try:
            status = self.sync()
        except (ProjectionDivergence, LedgerError) as exc:
            problems.append(Problem("divergence", str(exc)))
            return ProjectionReport(tuple(problems), None)
        expected = self._memory()
        try:
            self._reset(expected)
            last = self._fold(expected, 0, status.watermark_seq)
            if last is not None:
                self._write_meta(expected, *last)
            expected_digests = self._table_digests(expected)
        finally:
            expected.close()
        actual = self._connect()
        try:
            integrity = [row[0] for row in actual.execute("PRAGMA integrity_check").fetchall()]
            if integrity != ["ok"]:
                problems.append(Problem("sqlite_integrity", "; ".join(integrity[:5])))
            actual_digests = self._table_digests(actual)
        finally:
            actual.close()
        for table, _ in _TABLES:
            if actual_digests[table] != expected_digests[table]:
                problems.append(Problem("table", f"{table} differs from a clean replay of ledger events 1..{status.watermark_seq}"))
        return ProjectionReport(tuple(problems), status)

    @staticmethod
    def _table_digests(conn: sqlite3.Connection) -> dict[str, str]:
        return {
            table: canonical.digest([list(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY {order}")])
            for table, order in _TABLES
        }

    # -- queries ---------------------------------------------------------------------------------

    @contextmanager
    def _reader(
        self, as_of: int | None, view: str, include_superseded: bool, sync: bool
    ) -> Iterator[tuple[sqlite3.Connection, _Scope]]:
        if view not in VIEWS:
            raise InvalidQuery(f"unknown view {view!r}; use one of {list(VIEWS)}")
        if type(include_superseded) is not bool:
            raise InvalidQuery("include_superseded must be a bool")
        if sync:
            self.sync()
        conn: sqlite3.Connection | None = None
        meta: dict[str, str] = {}
        if self.path.exists():
            conn = self._connect()
            try:
                conn.execute("BEGIN")
                meta = self._read_meta(conn)
            except BaseException:
                conn.close()
                raise
            if meta.get("projector_version") != self.projector_version:
                conn.close()
                conn, meta = None, {}
        if conn is None:
            conn = self._memory()
            conn.execute("BEGIN")
        try:
            watermark = int(meta.get("watermark_seq", 0))
            if as_of is None:
                as_of = watermark
            if type(as_of) is not int or not 0 <= as_of <= watermark:
                raise InvalidQuery(
                    f"as_of {as_of!r} is outside the projection: it must be an integer from 0 to the watermark {watermark} "
                    f"(ledger head {self.ledger.head().seq})"
                )
            yield conn, _Scope(as_of, view, include_superseded, watermark, as_of if view == "believed" else watermark)
        finally:
            self._rollback(conn)
            conn.close()

    @staticmethod
    def _entity_dicts(conn: sqlite3.Connection, scope: _Scope, entity_id: str | None = None) -> list[dict[str, Any]]:
        where, params = scope.where("e")
        extra, extra_params = ("", ()) if entity_id is None else (" AND e.entity_id = ?", (entity_id,))
        rows = conn.execute(
            "SELECT e.entity_id, e.entity_kind, e.artifact, e.attributes, e.event_seq, e.event_id FROM g_entity e "
            f"WHERE {where}{extra} ORDER BY e.event_seq, e.entity_id",
            (*params, *extra_params),
        ).fetchall()
        return [
            {"entity_id": r[0], "entity_kind": r[1], "artifact": _unj(r[2]), "attributes": _unj(r[3]), "event_seq": r[4], "event_id": r[5]}
            for r in rows
        ]

    @staticmethod
    def _relation_dicts(
        conn: sqlite3.Connection, scope: _Scope, relation_id: str | None = None, kind: str | None = None,
        bindings: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        where, params = scope.where("r")
        clauses, values = [where], list(params)
        if relation_id is not None:
            clauses.append("r.relation_id = ?")
            values.append(relation_id)
        if kind is not None:
            clauses.append("r.relation_kind = ?")
            values.append(kind)
        for role, entity_id in sorted((bindings or {}).items()):
            clauses.append("EXISTS (SELECT 1 FROM g_incidence i WHERE i.relation_id = r.relation_id AND i.role = ? AND i.entity_id = ?)")
            values.extend((role, entity_id))
        rows = conn.execute(
            "SELECT r.relation_id, r.relation_kind, r.attributes, r.event_seq, r.event_id FROM g_relation r "
            f"WHERE {' AND '.join(clauses)} ORDER BY r.event_seq, r.relation_id",
            values,
        ).fetchall()
        relations = []
        for r in rows:
            incidences = conn.execute(
                "SELECT direction, role, ordinal, entity_id FROM g_incidence WHERE relation_id = ? ORDER BY position", (r[0],)
            ).fetchall()
            relations.append(
                {
                    "relation_id": r[0], "relation_kind": r[1], "attributes": _unj(r[2]), "event_seq": r[3], "event_id": r[4],
                    "incidences": [{"direction": i[0], "role": i[1], "ordinal": i[2], "entity_id": i[3]} for i in incidences],
                }
            )
        return relations

    @staticmethod
    def _assertion_dicts(
        conn: sqlite3.Connection, scope: _Scope, subject_id: str | None = None, predicate: str | None = None
    ) -> list[dict[str, Any]]:
        where, params = scope.where("a")
        clauses, values = [where], list(params)
        if subject_id is not None:
            clauses.append("a.subject_id = ?")
            values.append(subject_id)
        if predicate is not None:
            clauses.append("a.predicate = ?")
            values.append(predicate)
        rows = conn.execute(
            "SELECT a.assertion_id, a.subject_id, a.predicate, a.object_entity, a.value, a.evidence, a.status, a.event_seq, a.event_id "
            f"FROM g_assertion a WHERE {' AND '.join(clauses)} ORDER BY a.event_seq, a.assertion_id",
            values,
        ).fetchall()
        return [
            {
                "assertion_id": r[0], "subject_id": r[1], "predicate": r[2], "object_entity": r[3], "value": _unj(r[4]),
                "evidence": _unj(r[5]), "status": r[6], "event_seq": r[7], "event_id": r[8],
            }
            for r in rows
        ]

    def snapshot(
        self, as_of: int | None = None, *, view: str = "believed", include_superseded: bool = False, sync: bool = True
    ) -> GraphSnapshot:
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            entities = tuple(self._entity_dicts(conn, scope))
            relations = tuple(self._relation_dicts(conn, scope))
            assertions = tuple(self._assertion_dicts(conn, scope))
            superseded = tuple(
                {"target_event_id": r[0], "by_seq": r[1], "by_event_id": r[2], "reason": r[3], "authority": r[4]}
                for r in conn.execute(
                    "SELECT target_event_id, by_seq, by_event_id, reason, authority FROM g_supersession "
                    "WHERE by_seq <= ? AND target_seq <= ? ORDER BY by_seq, target_event_id",
                    (scope.link_limit, scope.as_of),
                )
            )
        # The digest covers the content and the question asked, not the watermark: the same as-of
        # question about settled history keeps one digest as the ledger grows.
        digest = canonical.digest(
            {
                "entities": list(entities), "relations": list(relations), "assertions": list(assertions),
                "superseded": list(superseded), "as_of": scope.as_of, "view": view, "include_superseded": include_superseded,
            }
        )
        return GraphSnapshot(
            entities, relations, assertions, superseded, scope.as_of, view, include_superseded, scope.watermark,
            self.projector_version, digest,
        )

    def entity(
        self, entity_id: str, *, as_of: int | None = None, view: str = "believed", include_superseded: bool = False, sync: bool = True
    ) -> dict[str, Any] | None:
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            found = self._entity_dicts(conn, scope, entity_id)
        return found[0] if found else None

    def relation(
        self, relation_id: str, *, as_of: int | None = None, view: str = "believed", include_superseded: bool = False, sync: bool = True
    ) -> dict[str, Any] | None:
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            found = self._relation_dicts(conn, scope, relation_id=relation_id)
        return found[0] if found else None

    def find_relations(
        self, kind: str, bindings: dict[str, str] | None = None, *, as_of: int | None = None, view: str = "believed",
        include_superseded: bool = False, sync: bool = True,
    ) -> list[dict[str, Any]]:
        """Relations of ``kind`` in which every ``role -> entity_id`` binding holds (a role-based join)."""
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            return self._relation_dicts(conn, scope, kind=kind, bindings=bindings)

    def assertions(
        self, subject_id: str | None = None, predicate: str | None = None, *, as_of: int | None = None,
        view: str = "believed", include_superseded: bool = False, sync: bool = True,
    ) -> list[dict[str, Any]]:
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            return self._assertion_dicts(conn, scope, subject_id, predicate)

    def provenance(
        self, entity_id: str, *, direction: str = "up", as_of: int | None = None, view: str = "believed",
        include_superseded: bool = False, sync: bool = True,
    ) -> Provenance:
        """Breadth-first walk over derivation relations. ``up`` follows relations that *produced* an entity back to
        their inputs; ``down`` follows relations that *consumed* it forward to their outputs. Cycle-safe."""
        if direction not in PROVENANCE_DIRECTIONS:
            raise InvalidQuery(f"unknown direction {direction!r}; use one of {list(PROVENANCE_DIRECTIONS)}")
        start, end = ("out", "in") if direction == "up" else ("in", "out")
        with self._reader(as_of, view, include_superseded, sync) as (conn, scope):
            where, params = scope.where("r")
            skip = ",".join("?" for _ in STRUCTURAL_RELATIONS)
            distance = {entity_id: 0}
            traversed: set[str] = set()
            queue = deque([entity_id])
            while queue:
                node = queue.popleft()
                relations = conn.execute(
                    "SELECT r.relation_id FROM g_incidence i JOIN g_relation r ON r.relation_id = i.relation_id "
                    f"WHERE i.entity_id = ? AND i.direction = ? AND r.relation_kind NOT IN ({skip}) AND {where}",
                    (node, start, *STRUCTURAL_RELATIONS, *params),
                ).fetchall()
                for (relation_id,) in relations:
                    traversed.add(relation_id)
                    for (other,) in conn.execute(
                        "SELECT entity_id FROM g_incidence WHERE relation_id = ? AND direction = ? ORDER BY position", (relation_id, end)
                    ):
                        if other not in distance:
                            distance[other] = distance[node] + 1
                            queue.append(other)
        reached = {entity: steps for entity, steps in distance.items() if entity != entity_id}
        return Provenance(entity_id, direction, reached, tuple(sorted(traversed)))
