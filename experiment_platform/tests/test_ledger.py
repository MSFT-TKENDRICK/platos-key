"""SQLite append-only ledger: sequencing, hash chain, idempotency, guarded state, tamper evidence."""

import hashlib
import json
import sqlite3

import pytest

import toy_kinds
from cognitive_core import canonical
from cognitive_core import ledger as ledger_module
from cognitive_core.errors import (
    GuardViolation,
    IdempotencyConflict,
    IllegalTransition,
    InvalidPayload,
    LedgerError,
    LedgerIntegrityError,
    SubjectNotFound,
    UnknownKind,
    VersionConflict,
)
from cognitive_core.ledger import Head, Ledger
from cognitive_core.trust import TRUST_PROFILE


def make(path, **kwargs):
    kwargs.setdefault("clock", toy_kinds.Clock())
    kwargs.setdefault("id_factory", toy_kinds.SequentialIds())
    return Ledger.create(path, registry=toy_kinds.registry(), store_id="store-test", **kwargs)


@pytest.fixture()
def ledger(tmp_path):
    with make(tmp_path / "ledger.sqlite3") as instance:
        yield instance


def create(ledger, name, key=None):
    return ledger.append("toy.counter.created", {"id": name}, command_key=key)


def bump(ledger, name, version, by=1, key=None, **kwargs):
    return ledger.append(
        "toy.counter.bumped", {"id": name, "expected_version": version, "by": by}, command_key=key, **kwargs
    )


def close(ledger, name, version, key=None):
    return ledger.append("toy.counter.closed", {"id": name, "expected_version": version}, command_key=key)


def populate(ledger):
    create(ledger, "c1")  # seq 1
    bump(ledger, "c1", 1, by=2)  # seq 2
    bump(ledger, "c1", 2, by=3)  # seq 3
    create(ledger, "c2")  # seq 4
    close(ledger, "c1", 3)  # seq 5
    return ledger


def independent_hash(record):
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- creation, identity, trust profile -------------------------------------------------------


def test_genesis_head_and_trust_profile_are_recorded(ledger):
    meta = ledger.meta()
    assert meta["store_id"] == "store-test"
    assert meta["trust_profile"] == TRUST_PROFILE
    assert TRUST_PROFILE["containment"] == "none"
    genesis = independent_hash(
        {
            "domain": "cognitive_core.ledger.genesis/1",
            "store_id": "store-test",
            "trust_profile": dict(TRUST_PROFILE),
            "canonical_version": "ccj-1",
            "ledger_format": 1,
        }
    )
    assert ledger.head() == Head(0, genesis)
    assert meta["genesis_hash"] == genesis


def test_unsupported_trust_profile_is_rejected(tmp_path):
    bad = dict(TRUST_PROFILE, containment="sandbox")
    with pytest.raises(LedgerError, match="trust profile"):
        Ledger.create(tmp_path / "x.sqlite3", registry=toy_kinds.registry(), store_id="s", trust_profile=bad)


def test_create_refuses_existing_file_and_open_refuses_foreign_database(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    make(path).close()
    with pytest.raises(LedgerError, match="exists"):
        make(path)
    foreign = tmp_path / "foreign.sqlite3"
    conn = sqlite3.connect(foreign)
    conn.execute("CREATE TABLE t(x)")
    conn.commit()
    conn.close()
    with pytest.raises(LedgerError, match="not a cognitive-core ledger"):
        Ledger.open(foreign, registry=toy_kinds.registry())
    with pytest.raises(LedgerError, match="no ledger"):
        Ledger.open(tmp_path / "missing.sqlite3", registry=toy_kinds.registry())


def test_state_and_idempotency_survive_reopen(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    first = make(path)
    original = create(first, "c1", key="k-create")
    bump(first, "c1", 1)
    head = first.head()
    first.close()
    with Ledger.open(path, registry=toy_kinds.registry()) as reopened:
        assert reopened.head() == head
        assert reopened.subject("c1").version == 2
        replay = create(reopened, "c1", key="k-create")
        assert replay.replayed and replay.event == original.event
        assert reopened.head() == head
        assert reopened.verify().ok


# --- hash chain, event identity, server time ------------------------------------------------------


def test_event_hash_format_matches_the_documented_record(ledger):
    first = ledger.append("toy.counter.created", {"id": "c1"}, command_key="key-1", effective_at="2025-12-31T00:00:00.000000Z").event
    payload_digest = hashlib.sha256(b'{"id":"c1"}').hexdigest()
    request = {
        "kind": "toy.counter.created",
        "payload": {"id": "c1"},
        "caused_by": [],
        "supersedes": [],
        "effective_at": "2025-12-31T00:00:00.000000Z",
        "producer": first.producer,
    }
    record = {
        "domain": "cognitive_core.ledger.event/1",
        "seq": 1,
        "event_id": "00000000-0000-4000-8000-000000000001",
        "stream_id": "c1",
        "stream_sequence": 1,
        "kind": "toy.counter.created",
        "schema_version": 1,
        "producer": first.producer,
        "recorded_at": "2026-01-01T00:00:02.000000Z",
        "effective_at": "2025-12-31T00:00:00.000000Z",
        "caused_by": [],
        "supersedes": [],
        "payload_digest": payload_digest,
        "command_key": "key-1",
        "request_digest": independent_hash(request),
        "prev_hash": ledger.meta()["genesis_hash"],
    }
    assert first.payload_digest == payload_digest
    assert first.request_digest == record["request_digest"]
    assert first.event_hash == independent_hash(record)
    assert ledger.head() == Head(1, first.event_hash)


def test_chain_links_every_event_to_its_predecessor_and_times_are_server_assigned(ledger):
    populate(ledger)
    events = list(ledger.events())
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]
    previous = ledger.meta()["genesis_hash"]
    for event in events:
        assert event.prev_hash == previous
        previous = event.event_hash
    assert ledger.head() == Head(5, previous)
    assert [e.recorded_at for e in events] == [f"2026-01-01T00:00:0{i}.000000Z" for i in range(2, 7)]
    assert len({e.event_id for e in events}) == 5


def test_streams_have_stable_identity_and_contiguous_sequences(ledger):
    populate(ledger)
    c1 = list(ledger.stream_events("c1"))
    c2 = list(ledger.stream_events("c2"))
    assert [(e.seq, e.stream_sequence) for e in c1] == [(1, 1), (2, 2), (3, 3), (5, 4)]
    assert [(e.seq, e.stream_sequence) for e in c2] == [(4, 1)]


def test_effective_time_is_caller_supplied_and_distinct_from_receipt_time(ledger):
    event = ledger.append("toy.counter.created", {"id": "c1"}, effective_at="2020-05-05T05:05:05.000000Z").event
    assert event.effective_at == "2020-05-05T05:05:05.000000Z"
    assert event.recorded_at == "2026-01-01T00:00:02.000000Z"  # call 1 stamped the genesis record
    with pytest.raises(InvalidPayload, match="effective_at"):
        ledger.append("toy.counter.created", {"id": "c2"}, effective_at="yesterday")


def test_receipt_time_never_runs_backwards_when_the_wall_clock_steps_back(tmp_path):
    stamps = iter(
        ["2026-03-01T00:00:00.000000Z", "2026-03-01T00:00:10.000000Z", "2026-03-01T00:00:03.000000Z",
         "2026-03-01T00:00:03.000000Z", "2026-03-01T00:00:20.000000Z"]
    )
    with make(tmp_path / "ledger.sqlite3", clock=lambda: next(stamps)) as stepping:  # the first stamp is the genesis record
        events = [create(stepping, "c1").event, create(stepping, "c2").event, create(stepping, "c3").event, create(stepping, "c4").event]
        assert [e.recorded_at for e in events] == [
            "2026-03-01T00:00:10.000000Z", "2026-03-01T00:00:10.000000Z", "2026-03-01T00:00:10.000000Z", "2026-03-01T00:00:20.000000Z",
        ]
        assert [e.seq for e in events] == [1, 2, 3, 4] and stepping.verify().ok


def test_verify_reports_receipt_times_that_regress_even_when_the_chain_was_rehashed(ledger):
    populate(ledger)
    conn = raw(ledger)
    drop_triggers(conn)
    rewrite_and_rehash(ledger, conn, lambda record: record.update(recorded_at="2025-12-31T23:59:59.000000Z") if record["seq"] == 3 else None)
    assert codes(ledger.verify()) == {"schema", "time_order"}


def test_two_connections_interleave_into_one_valid_chain(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    a = make(path)
    b = Ledger.open(path, registry=toy_kinds.registry())
    create(a, "c1")
    create(b, "c2")
    bump(a, "c2", 1)
    assert [e.seq for e in b.events()] == [1, 2, 3]
    assert a.verify().ok and b.verify().ok
    a.close()
    b.close()


# --- command validation ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, payload, error",
    [
        ("toy.unknown", {"id": "c1"}, UnknownKind),
        ("toy.counter.created", {"id": "c1", "extra": 1}, InvalidPayload),
        ("toy.counter.created", {"id": 1.5}, InvalidPayload),
        ("toy.counter.created", {"id": float("nan")}, InvalidPayload),
        ("toy.counter.bumped", {"id": "c1", "expected_version": 1, "by": "x"}, InvalidPayload),
    ],
)
def test_invalid_commands_append_nothing(ledger, kind, payload, error):
    with pytest.raises(error):
        ledger.append(kind, payload)
    assert ledger.head().seq == 0


def test_unknown_subject_duplicate_create_and_illegal_transition(ledger):
    with pytest.raises(SubjectNotFound):
        bump(ledger, "ghost", 1)
    create(ledger, "c1")
    with pytest.raises(GuardViolation, match="already exists"):
        create(ledger, "c1")
    close(ledger, "c1", 1)
    with pytest.raises(IllegalTransition, match="closed"):
        bump(ledger, "c1", 2)
    with pytest.raises(IllegalTransition):
        close(ledger, "c1", 2)
    assert ledger.head().seq == 2 and ledger.subject("c1").state == "closed"


def test_compare_and_set_rejects_stale_expected_version_without_side_effects(ledger):
    create(ledger, "c1")
    bump(ledger, "c1", 1)
    head = ledger.head()
    with pytest.raises(VersionConflict) as info:
        bump(ledger, "c1", 1)
    assert "expected version 1" in str(info.value) and "actual version 2" in str(info.value)
    assert ledger.head() == head
    assert ledger.subject("c1").data["n"] == 1
    assert bump(ledger, "c1", 2).event.seq == 3


def test_check_order_is_existence_then_cas_then_legality(ledger):
    create(ledger, "c1")
    close(ledger, "c1", 1)
    with pytest.raises(VersionConflict):  # stale version on a closed subject: CAS wins over legality
        bump(ledger, "c1", 1)
    with pytest.raises(IllegalTransition):
        bump(ledger, "c1", 2)


def test_state_and_event_commit_atomically(ledger):
    create(ledger, "c1")
    head = ledger.head()
    with pytest.raises(RuntimeError):
        with ledger.transact() as txn:
            txn.append("toy.counter.bumped", {"id": "c1", "expected_version": 1, "by": 5})
            assert txn.view.subject("c1").data["n"] == 5  # visible inside the transaction
            raise RuntimeError("abandon")
    assert ledger.head() == head and ledger.subject("c1").data["n"] == 0
    with pytest.raises(GuardViolation, match="boom"):
        ledger.append("toy.boom", {"id": "c1"})
    with pytest.raises(GuardViolation, match="more than one"):
        ledger.append("toy.counter.doubled", {"id": "c1"})
    assert ledger.head() == head and ledger.subject("c1").version == 1


def test_one_transaction_may_append_several_events_that_see_each_other(ledger):
    with ledger.transact() as txn:
        txn.append("toy.counter.created", {"id": "c1"})
        txn.append("toy.counter.bumped", {"id": "c1", "expected_version": 1, "by": 4})
        txn.append("toy.counter.bumped", {"id": "c1", "expected_version": 2, "by": 4})
    assert ledger.head().seq == 3 and ledger.subject("c1").data["n"] == 8
    assert ledger.verify().ok


def test_entities_are_immutable_once_registered(ledger):
    ledger.append("toy.entity.declared", {"entity_id": "e1", "entity_kind": "Thing"})
    entity = ledger.entity("e1")
    assert (entity.entity_kind, entity.created_seq, entity.data) == ("Thing", 1, {"declared_at_seq": 1})
    with pytest.raises(GuardViolation, match="already registered"):
        ledger.append("toy.entity.declared", {"entity_id": "e1", "entity_kind": "Other"})
    assert ledger.entity("missing") is None


# --- idempotency ----------------------------------------------------------------------------


def test_same_key_same_content_returns_the_original_event(ledger):
    create(ledger, "c1")
    first = bump(ledger, "c1", 1, key="k1")
    assert not first.replayed
    head = ledger.head()
    again = bump(ledger, "c1", 1, key="k1")
    assert again.replayed and again.event == first.event
    assert ledger.head() == head and ledger.subject("c1").data["n"] == 1


def test_replay_returns_the_original_even_after_state_moved_on(ledger):
    create(ledger, "c1")
    original = bump(ledger, "c1", 1, key="k1")
    close(ledger, "c1", 2)
    with pytest.raises(IllegalTransition):
        bump(ledger, "c1", 3)  # a fresh command is judged against current state
    assert bump(ledger, "c1", 1, key="k1").event == original.event  # a replay is not


@pytest.mark.parametrize(
    "mutate",
    [
        lambda l: bump(l, "c1", 1, by=2, key="k1"),
        lambda l: l.append("toy.counter.closed", {"id": "c1", "expected_version": 1}, command_key="k1"),
        lambda l: bump(l, "c1", 1, by=1, key="k1", effective_at="2020-01-01T00:00:00.000000Z"),
        lambda l: bump(l, "c1", 1, by=1, key="k1", producer="another-client"),
    ],
    ids=["payload", "kind", "effective_at", "producer"],
)
def test_same_key_with_changed_content_is_an_error(ledger, mutate):
    create(ledger, "c1")
    bump(ledger, "c1", 1, by=1, key="k1")
    head = ledger.head()
    with pytest.raises(IdempotencyConflict):
        mutate(ledger)
    assert ledger.head() == head


def test_rejected_commands_do_not_consume_their_idempotency_key(ledger):
    create(ledger, "c1")
    with pytest.raises(VersionConflict):
        bump(ledger, "c1", 7, key="k1")
    accepted = bump(ledger, "c1", 1, key="k1")
    assert not accepted.replayed and accepted.event.seq == 2


# --- causes and supersession ------------------------------------------------------------------


def test_causes_and_supersession_are_recorded_and_validated(ledger):
    first = create(ledger, "c1").event
    wrong = bump(ledger, "c1", 1, by=1).event
    fix = bump(ledger, "c1", 2, by=9, caused_by=[first.event_id], supersedes=[wrong.event_id]).event
    assert fix.caused_by == (first.event_id,) and fix.supersedes == (wrong.event_id,)
    assert ledger.superseded_by(wrong.event_id) == fix.seq
    assert ledger.superseded_by(fix.event_id) is None
    with pytest.raises(GuardViolation, match="already superseded"):
        bump(ledger, "c1", 3, supersedes=[wrong.event_id])
    with pytest.raises(GuardViolation, match="unknown event"):
        bump(ledger, "c1", 3, caused_by=["00000000-0000-4000-8000-0000000000ff"])
    with pytest.raises(InvalidPayload, match="duplicate"):
        bump(ledger, "c1", 3, caused_by=[first.event_id, first.event_id])
    with pytest.raises(InvalidPayload, match="event id"):
        bump(ledger, "c1", 3, supersedes=["not-an-id"])
    assert ledger.verify().ok


# --- database-level guard rails (best effort; verify() is the real check) ---------------------------


def raw(ledger):
    return sqlite3.connect(ledger.path, isolation_level=None)


@pytest.mark.parametrize(
    "statement, message",
    [
        ("UPDATE events SET kind='x' WHERE seq=1", "append-only"),
        ("DELETE FROM events WHERE seq=5", "append-only"),
        ("INSERT INTO events SELECT seq+7,event_id||'x',stream_id,stream_sequence+1,kind,schema_version,producer,recorded_at,"
         "effective_at,caused_by,supersedes,payload,payload_digest,NULL,NULL,prev_hash,event_hash||'x' FROM events WHERE seq=5", "chain"),
        ("UPDATE subject_state SET state='closed' WHERE subject_id='c2'", "version"),
        ("UPDATE subject_state SET version=version+1 WHERE subject_id='c2'", "version"),
        ("DELETE FROM subject_state WHERE subject_id='c2'", "append-only"),
        ("UPDATE ledger_head SET seq=99", "head"),
        ("DELETE FROM ledger_meta", "append-only"),
    ],
)
def test_triggers_block_direct_sql_edits(ledger, statement, message):
    populate(ledger)
    with pytest.raises(sqlite3.DatabaseError, match=message):
        raw(ledger).execute(statement)
    assert ledger.verify().ok


def test_supersession_rows_cannot_be_edited_or_forged(ledger):
    first = create(ledger, "c1").event
    bump(ledger, "c1", 1, supersedes=[first.event_id])
    conn = raw(ledger)
    for statement in ("DELETE FROM supersession", "UPDATE supersession SET by_seq=1",
                      "INSERT INTO supersession VALUES('x', 1)"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(statement)
    assert ledger.verify().ok


def test_head_consistency_is_checked_before_every_write_transaction(ledger):
    populate(ledger)
    conn = raw(ledger)
    drop_triggers(conn)
    conn.execute("DELETE FROM events WHERE seq=5")
    with pytest.raises(LedgerIntegrityError, match="head"):
        create(ledger, "c3")


# --- tamper evidence by verify() --------------------------------------------------------------------


def drop_triggers(conn):
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')


def codes(report):
    return {problem.code for problem in report.problems}


def rewrite_and_rehash(ledger, conn, change):
    """What a store owner can do: edit chosen fields of any event (``change`` mutates a column dict), then re-chain."""
    rows = conn.execute("SELECT * FROM events ORDER BY seq").fetchall()
    columns = [d[0] for d in conn.execute("SELECT * FROM events LIMIT 1").description]
    previous = ledger.meta()["genesis_hash"]
    for row in rows:
        record = dict(zip(columns, row))
        change(record)
        record["prev_hash"] = previous
        hashed = {k: record[k] for k in (
            "seq", "event_id", "stream_id", "stream_sequence", "kind", "schema_version", "producer", "recorded_at",
            "effective_at", "payload_digest", "command_key", "request_digest", "prev_hash")}
        hashed["caused_by"] = json.loads(record["caused_by"])
        hashed["supersedes"] = json.loads(record["supersedes"])
        previous = ledger_module.compute_event_hash(hashed)
        conn.execute("UPDATE events SET producer=?, recorded_at=?, prev_hash=?, event_hash=? WHERE seq=?",
                     (record["producer"], record["recorded_at"], record["prev_hash"], previous, record["seq"]))
    conn.execute("UPDATE ledger_head SET event_hash=?", (previous,))


def forge(conn, ledger, kind, payload, *, stream_id=None, caused_by=(), **overrides):
    """Append a chain-consistent event directly via SQL, bypassing every command-side guard."""
    seq, prev_hash = conn.execute("SELECT seq, event_hash FROM ledger_head").fetchone()
    body = canonical.encode(payload)
    fields = {
        "seq": seq + 1,
        "event_id": f"00000000-0000-4000-8000-{900 + seq:012d}",
        "stream_id": stream_id or payload["id"],
        "stream_sequence": conn.execute(
            "SELECT COALESCE(MAX(stream_sequence),0)+1 FROM events WHERE stream_id=?", (stream_id or payload["id"],)
        ).fetchone()[0],
        "kind": kind,
        "schema_version": 1,
        "producer": "forger",
        "recorded_at": "2026-02-01T00:00:00.000000Z",
        "effective_at": None,
        "caused_by": list(caused_by),
        "supersedes": [],
        "payload_digest": canonical.sha256_hex(body),
        "command_key": None,
        "request_digest": None,
        "prev_hash": prev_hash,
    }
    fields.update(overrides)
    event_hash = ledger_module.compute_event_hash(fields)
    conn.execute(
        "INSERT INTO events(seq,event_id,stream_id,stream_sequence,kind,schema_version,producer,recorded_at,effective_at,"
        "caused_by,supersedes,payload,payload_digest,command_key,request_digest,prev_hash,event_hash) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            fields["seq"], fields["event_id"], fields["stream_id"], fields["stream_sequence"], kind, 1, "forger",
            fields["recorded_at"], None, canonical.encode(fields["caused_by"]).decode(), "[]", body,
            fields["payload_digest"], None, None, prev_hash, event_hash,
        ),
    )
    conn.execute("UPDATE ledger_head SET seq=?, event_hash=?", (fields["seq"], event_hash))


def payload_bytes(value):
    return canonical.encode(value)


TAMPERS = {
    "payload_edit": (
        lambda c, l: c.execute("UPDATE events SET payload=? WHERE seq=2",
                               (payload_bytes({"id": "c1", "expected_version": 1, "by": 9}),)),
        {"payload_digest"},
    ),
    "payload_and_digest_edit": (
        lambda c, l: c.execute(
            "UPDATE events SET payload=?, payload_digest=? WHERE seq=2",
            (payload_bytes({"id": "c1", "expected_version": 1, "by": 9}),
             canonical.sha256_hex(payload_bytes({"id": "c1", "expected_version": 1, "by": 9}))),
        ),
        {"event_hash"},
    ),
    "field_edit": (lambda c, l: c.execute("UPDATE events SET recorded_at='2030-01-01T00:00:00.000000Z' WHERE seq=3"), {"event_hash"}),
    "command_key_edit": (lambda c, l: c.execute("UPDATE events SET command_key='forged' WHERE seq=3"), {"event_hash"}),
    "prev_hash_edit": (lambda c, l: c.execute("UPDATE events SET prev_hash=? WHERE seq=4", ("0" * 64,)), {"chain"}),
    "delete_middle": (lambda c, l: c.execute("DELETE FROM events WHERE seq=3"), {"seq_gap"}),
    "delete_tail_keep_head": (lambda c, l: c.execute("DELETE FROM events WHERE seq=5"), {"head"}),
    "head_edit": (lambda c, l: c.execute("UPDATE ledger_head SET event_hash=?", ("f" * 64,)), {"head"}),
    "state_edit": (lambda c, l: c.execute("UPDATE subject_state SET state='closed' WHERE subject_id='c2'"), {"state_divergence"}),
    "state_data_edit": (lambda c, l: c.execute("""UPDATE subject_state SET data='{"n":99}' WHERE subject_id='c1'"""), {"state_divergence"}),
    "state_delete": (lambda c, l: c.execute("DELETE FROM subject_state WHERE subject_id='c2'"), {"state_divergence"}),
    "state_extra": (
        lambda c, l: c.execute("INSERT INTO subject_state VALUES('ghost','counter',1,'open','{}',1,1)"),
        {"state_divergence"},
    ),
    "entity_extra": (lambda c, l: c.execute("INSERT INTO entity_registry VALUES('e9','Thing','{}',1)"), {"state_divergence"}),
    "supersession_extra": (lambda c, l: c.execute("INSERT INTO supersession VALUES('x',1)"), {"supersession"}),
    "meta_edit": (lambda c, l: c.execute("UPDATE ledger_meta SET value='other' WHERE key='store_id'"), {"genesis"}),
    "forged_illegal_event": (
        lambda c, l: forge(c, l, "toy.counter.bumped", {"id": "c1", "expected_version": 4, "by": 1}),
        {"replay_rejected"},
    ),
    "forged_wrong_stream": (
        lambda c, l: forge(c, l, "toy.counter.created", {"id": "c9"}, stream_id="somewhere/else"),
        {"stream_mismatch"},
    ),
    "forged_dangling_cause": (
        lambda c, l: forge(c, l, "toy.counter.created", {"id": "c9"}, caused_by=["00000000-0000-4000-8000-0000000000ff"]),
        {"link"},
    ),
    "forged_unknown_kind": (lambda c, l: forge(c, l, "toy.mystery", {"id": "c9"}), {"unknown_kind"}),
}


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_isolated_tampering_is_detected_even_with_triggers_removed(ledger, name):
    populate(ledger)
    assert ledger.verify().ok
    mutate, expected = TAMPERS[name]
    conn = raw(ledger)
    drop_triggers(conn)
    mutate(conn, ledger)
    report = ledger.verify()
    assert not report.ok
    assert expected <= codes(report), f"{name}: got {sorted(codes(report))}"
    with pytest.raises(LedgerIntegrityError):
        report.raise_if_failed()


def test_removing_triggers_is_itself_reported(ledger):
    populate(ledger)
    drop_triggers(raw(ledger))
    report = ledger.verify()
    assert codes(report) == {"schema"}


def test_pristine_ledger_verifies_and_reports_its_head(ledger):
    populate(ledger)
    report = ledger.verify()
    assert report.ok and report.problems == () and report.events == 5
    assert report.head == ledger.head()
    assert ledger.verify(expected_head=Head(3, ledger.event(3).event_hash)).ok
    assert not ledger.verify(expected_head=Head(3, "0" * 64)).ok
    assert "pinned_head" in codes(ledger.verify(expected_head=Head(9, "0" * 64)))


def test_owner_rewrite_and_rehash_passes_verify_but_not_an_external_pin(ledger):
    """Documented limitation: tamper evidence is not security against the store owner."""
    populate(ledger)
    pinned = ledger.head()
    conn = raw(ledger)
    drop_triggers(conn)
    rewrite_and_rehash(ledger, conn, lambda record: record.update(producer="rewritten-by-owner"))
    report = ledger.verify()
    assert codes(report) == {"schema"}  # only the missing triggers are noticed
    assert "pinned_head" in codes(ledger.verify(expected_head=pinned))
