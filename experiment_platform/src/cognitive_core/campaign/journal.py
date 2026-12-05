"""SQLite campaign state plus independently retained monotonic checkpoint.

An attached rollback-journal transaction advances both. Reopening a stale copied
campaign fails against the caller-supplied anchor. An owner rewriting BOTH histories
is outside the trust model. No distributed or power-loss guarantee is made.
"""

import sqlite3
import uuid
from pathlib import Path

from .. import canonical
from ..errors import GuardViolation


class Journal:
    def __init__(self, root, anchor, *, initial=None):
        self.root, self.anchor = Path(root).resolve(), Path(anchor).resolve()
        if self.anchor.is_relative_to(self.root):
            raise GuardViolation("monotonic checkpoint must be independently retained outside campaign")
        create = initial is not None
        db = self.root / "campaign.sqlite3"
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
            self.anchor.parent.mkdir(parents=True, exist_ok=True)
        elif not self.anchor.is_file() or not db.is_file():
            raise GuardViolation("missing independently pinned checkpoint or campaign")
        self.conn = sqlite3.connect(db, isolation_level=None, timeout=30)
        try:
            self.conn.execute("PRAGMA journal_mode=DELETE")
            self.conn.execute("PRAGMA synchronous=FULL")
            self.conn.execute("ATTACH DATABASE ? AS anchor", (str(self.anchor),))
            self.conn.execute("PRAGMA anchor.journal_mode=DELETE")
            self.conn.execute("PRAGMA anchor.synchronous=FULL")
            if create:
                self.conn.executescript("""
                    CREATE TABLE latest(id TEXT PRIMARY KEY, seq INTEGER, hash TEXT, state BLOB);
                    CREATE TABLE events(seq INTEGER PRIMARY KEY, bytes BLOB, hash TEXT);
                    CREATE TABLE IF NOT EXISTS anchor.checkpoints(id TEXT PRIMARY KEY, seq INTEGER, hash TEXT);
                """)
                self.identity, self.seq, self.hash = uuid.uuid4().hex, 0, "0"*64
                self.conn.execute("BEGIN IMMEDIATE")
                self.conn.execute("INSERT INTO latest VALUES (?,0,?,?)",
                                  (self.identity, self.hash, canonical.encode(initial)))
                self.conn.execute("INSERT INTO anchor.checkpoints VALUES (?,0,?)", (self.identity, self.hash))
                self.conn.execute("COMMIT")
                self.state = initial
                self.save({"kind": "Allocated"})
            else:
                row = self.conn.execute("SELECT id,seq,hash,state FROM latest").fetchone()
                if row is None:
                    raise GuardViolation("missing campaign state")
                self.identity, self.seq, self.hash, raw = row
                self.state = canonical.decode_canonical(raw)
                self.check()
                previous, latest = "0"*64, None
                for seq, data, digest in self.conn.execute("SELECT seq,bytes,hash FROM events ORDER BY seq"):
                    event = canonical.decode_canonical(data)
                    if (event["seq"] != seq or event["previous"] != previous
                            or canonical.sha256_hex(data) != digest):
                        raise GuardViolation("campaign journal integrity failure")
                    previous, latest = digest, event
                if (latest is None or previous != self.hash or latest["seq"] != self.seq
                        or latest["state_sha256"] != canonical.digest(self.state)):
                    raise GuardViolation("campaign state differs from checkpoint")
        except BaseException:
            self.conn.close()
            raise

    def check(self):
        local = self.conn.execute("SELECT seq,hash FROM latest WHERE id=?", (self.identity,)).fetchone()
        anchor = self.conn.execute("SELECT seq,hash FROM anchor.checkpoints WHERE id=?", (self.identity,)).fetchone()
        if local != (self.seq, self.hash) or anchor != local:
            raise GuardViolation("stale campaign or independently pinned checkpoint mismatch; no budget reset")

    def save(self, event):
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.check()
            seq = self.seq+1
            raw = canonical.encode({"seq": seq, "previous": self.hash,
                                    "state_sha256": canonical.digest(self.state), "event": event})
            digest = canonical.sha256_hex(raw)
            self.conn.execute("INSERT INTO events VALUES (?,?,?)", (seq, raw, digest))
            self.conn.execute("UPDATE latest SET seq=?,hash=?,state=? WHERE id=?",
                              (seq, digest, canonical.encode(self.state), self.identity))
            self.conn.execute("UPDATE anchor.checkpoints SET seq=?,hash=? WHERE id=?",
                              (seq, digest, self.identity))
            self.conn.execute("COMMIT")
            self.seq, self.hash = seq, digest
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    def close(self):
        self.conn.close()
