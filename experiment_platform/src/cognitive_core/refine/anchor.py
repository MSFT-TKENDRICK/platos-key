"""Durable write-ahead fencing for a single local refinement lineage."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .. import canonical
from ..errors import GuardViolation


def _location(path) -> str:
    value = str(Path(path).resolve())
    if os.name == "nt" and value.startswith("\\\\?\\UNC\\"):
        return "\\\\" + value[8:]
    if os.name == "nt" and value.startswith("\\\\?\\"):
        return value[4:]
    return value


def _durable(path: Path) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if os.name != "nt":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class AuthorityAnchor:
    @staticmethod
    def read_identity(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise GuardViolation("missing refinement authority anchor")
        try:
            with closing(sqlite3.connect(str(path), timeout=30.0)) as conn:
                row = conn.execute("SELECT identity FROM authority WHERE id=1").fetchone()
        except sqlite3.Error as exc:
            raise GuardViolation(f"refinement authority anchor is unreadable: {exc}") from exc
        if row is None:
            raise GuardViolation("refinement authority anchor has no identity")
        return canonical.decode_canonical(bytes(row[0]))

    def __init__(self, path, identity, location, *, initial_head=None):
        self.path = Path(path).resolve()
        self.identity = identity
        self.location = _location(location)
        if self.path.exists():
            self._verify()
        elif initial_head is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode=DELETE")
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute(
                    "CREATE TABLE authority (id INTEGER PRIMARY KEY CHECK(id=1), identity BLOB NOT NULL, "
                    "location TEXT NOT NULL, retired INTEGER NOT NULL, seq INTEGER NOT NULL, event_hash TEXT NOT NULL, "
                    "pending BLOB, relocation BLOB, last_abandoned BLOB)"
                )
                conn.execute(
                    "INSERT INTO authority VALUES (1, ?, ?, 0, ?, ?, NULL, NULL, NULL)",
                    (canonical.encode(identity), self.location, initial_head["seq"], initial_head["event_hash"]),
                )
            _durable(self.path)
        else:
            raise GuardViolation("missing refinement authority anchor")
        self._verify()

    def _connect(self):
        conn = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def _verify(self):
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT identity, location, retired FROM authority WHERE id=1"
                ).fetchone()
        except sqlite3.Error as exc:
            raise GuardViolation(f"refinement authority anchor is unreadable: {exc}") from exc
        if row is None or bytes(row[0]) != canonical.encode(self.identity):
            raise GuardViolation("refinement anchor identity differs from this store, repository or root")
        if row[1] != self.location or row[2]:
            raise GuardViolation("refinement anchor is retired or bound to another location")

    def snapshot(self):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT location, retired, seq, event_hash, pending, relocation, last_abandoned "
                "FROM authority WHERE id=1"
            ).fetchone()
        if row is None:
            raise GuardViolation("refinement authority anchor has no lineage record")
        decode = lambda value: None if value is None else canonical.decode_canonical(bytes(value))
        return {"location": row[0], "retired": bool(row[1]), "head": {"seq": row[2], "event_hash": row[3]},
                "pending": decode(row[4]), "relocation": decode(row[5]), "last_abandoned": decode(row[6])}

    def assert_location(self, location):
        state = self.snapshot()
        if state["retired"] or state["location"] != _location(location):
            raise GuardViolation("refinement anchor is not active at this original location")

    def begin(self, pending):
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT seq, event_hash, pending, retired, location FROM authority WHERE id=1").fetchone()
            if row is None or row[3] or row[4] != self.location:
                conn.execute("ROLLBACK")
                raise GuardViolation("refinement anchor is retired or relocated")
            if row[2] is not None:
                existing = canonical.decode_canonical(bytes(row[2]))
                if existing == pending:
                    conn.execute("COMMIT")
                    return
                conn.execute("ROLLBACK")
                raise GuardViolation("another durable lineage event is pending")
            if pending.get("previous") != {"seq": row[0], "event_hash": row[1]}:
                conn.execute("ROLLBACK")
                raise GuardViolation("anchor event was prepared against a stale lineage head")
            conn.execute("UPDATE authority SET pending=? WHERE id=1", (canonical.encode(pending),))
            conn.execute("COMMIT")
        _durable(self.path)

    def finish(self, event):
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT seq, event_hash, pending, retired, location FROM authority WHERE id=1"
            ).fetchone()
            if row is None or row[3] or row[4] != self.location:
                conn.execute("ROLLBACK")
                raise GuardViolation("there is no active durable event to finish")
            if row[2] is None:
                if {"seq": row[0], "event_hash": row[1]} == {
                        "seq": event.seq, "event_hash": event.event_hash}:
                    conn.execute("COMMIT")
                    return
                conn.execute("ROLLBACK")
                raise GuardViolation("refinement anchor advanced past a different event")
            pending = canonical.decode_canonical(bytes(row[2]))
            expected = pending["event"]
            actual = {
                "event_id": event.event_id, "seq": event.seq, "event_hash": event.event_hash,
                "prev_hash": event.prev_hash, "kind": event.kind, "payload": event.payload,
                "recorded_at": event.recorded_at, "effective_at": event.effective_at,
                "caused_by": list(event.caused_by), "supersedes": list(event.supersedes),
                "command_key": event.command_key, "producer": event.producer,
            }
            if (expected != {key: actual[key] for key in expected}
                    or pending["previous"] != {"seq": row[0], "event_hash": row[1]}
                    or event.seq != row[0] + 1 or event.prev_hash != row[1]):
                conn.execute("ROLLBACK")
                raise GuardViolation("ledger event differs from its durable anchor intent")
            conn.execute(
                "UPDATE authority SET seq=?, event_hash=?, pending=NULL WHERE id=1",
                (event.seq, event.event_hash),
            )
            conn.execute("COMMIT")
        _durable(self.path)

    def finish_committed(self, event, ledger):
        """Finish a committed ``event``, or confirm a peer already anchored it.

        Writers finish after releasing the ledger lock, so a reconciling peer may have finished
        this exact event and begun another intent first. That is settlement, not divergence, but
        only when the event sits at its sequence inside the anchored ledger prefix.
        """
        try:
            self.finish(event)
        except GuardViolation:
            head = self.snapshot()["head"]
            anchored = ledger.event(head["seq"]) if head["seq"] >= event.seq else None
            committed = ledger.event(event.seq) if anchored is not None else None
            if (anchored is None or anchored.event_hash != head["event_hash"] or committed is None
                    or (committed.event_id, committed.event_hash) != (event.event_id, event.event_hash)):
                raise

    def abandon_uncommitted(self, reason, *, observed_head):
        if type(reason) is not str or not reason.strip():
            raise GuardViolation("anchor abandonment requires a reason")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT seq, event_hash, pending FROM authority WHERE id=1"
            ).fetchone()
            if row is None or row[2] is None or observed_head != {"seq": row[0], "event_hash": row[1]}:
                conn.execute("ROLLBACK")
                raise GuardViolation("cannot abandon an event after the ledger has advanced")
            pending = canonical.decode_canonical(bytes(row[2]))
            conn.execute(
                "UPDATE authority SET pending=NULL, last_abandoned=? WHERE id=1",
                (canonical.encode({"pending": pending, "reason": reason}),),
            )
            conn.execute("COMMIT")
        _durable(self.path)

    def retire(self, *, location):
        if _location(location) != self.location:
            raise GuardViolation("retirement location does not match the anchored lineage")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT pending, retired FROM authority WHERE id=1").fetchone()
            if row is None or row[0] is not None or row[1]:
                conn.execute("ROLLBACK")
                raise GuardViolation("cannot retire an incomplete or already-retired lineage")
            conn.execute("UPDATE authority SET retired=1 WHERE id=1")
            conn.execute("COMMIT")
        _durable(self.path)

    def relocate(self, destination):
        destination = _location(destination)
        if Path(self.location).exists():
            raise GuardViolation("relocation requires the original active lab location to be removed")
        if not Path(destination).is_dir():
            raise GuardViolation("relocation destination must be an existing restored lab directory")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT location, retired, seq, event_hash, pending, relocation FROM authority WHERE id=1"
            ).fetchone()
            if row is None or row[1] or row[4] is not None:
                conn.execute("ROLLBACK")
                raise GuardViolation("cannot relocate a retired or incomplete refinement lineage")
            if row[0] == destination:
                relocation = None if row[5] is None else canonical.decode_canonical(bytes(row[5]))
                if relocation is None or relocation["to"] != destination:
                    conn.execute("ROLLBACK")
                    raise GuardViolation("anchor destination has no matching durable relocation record")
                conn.execute("COMMIT")
                self.location = destination
                return relocation
            if row[0] != self.location:
                conn.execute("ROLLBACK")
                raise GuardViolation("anchor location changed before relocation")
            head = {"seq": row[2], "event_hash": row[3]}
            relocation = {"from": row[0], "to": destination, "head": head}
            conn.execute("UPDATE authority SET location=?, relocation=? WHERE id=1",
                         (destination, canonical.encode(relocation)))
            conn.execute("COMMIT")
        _durable(self.path)
        self.location = destination
        return relocation
