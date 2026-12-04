"""Engineering requirement amendments: additive, versioned, and never a way to change the science."""

from __future__ import annotations

import sqlite3

import pytest

from cognitive_core import canonical
from cognitive_core.errors import (
    ArtifactNotFound,
    GuardViolation,
    IdempotencyConflict,
    InvalidPayload,
    SubjectNotFound,
    VersionConflict,
)
from cognitive_core.store import ExperimentStore
from world import open_epoch, propose


@pytest.fixture
def store(tmp_path):
    with ExperimentStore.init(tmp_path / "s") as opened:
        yield opened


CRITERIA = [{"id": "AC-1", "text": "A finished run keeps every failed attempt"}]
TESTS = [{"id": "tests/test_lifecycle.py::test_retries", "text": "retries preserve failures"}]


def define(store, requirement_id="REQ-1", key="define-1", **overrides):
    arguments = {"title": "Attempt history", "criteria": CRITERIA, "tests": TESTS, "authorized_by": "tester"}
    arguments.update(overrides)
    return store.plane.define_requirement(requirement_id, idempotency_key=key, **arguments)


def failing_evidence(store, n=1):
    return store.artifacts.put(f"FAILED test {n}: censored attempt lost".encode(), media_type="text/plain")


def amend(store, requirement_id="REQ-1", *, expected_version, key, **overrides):
    arguments = {
        "add_criteria": [{"id": "AC-2", "text": "A censored attempt keeps its partial cost"}],
        "add_tests": [{"id": "tests/test_lifecycle.py::test_censored_cost", "text": "censored cost survives"}],
        "trigger": {"kind": "engineering_defect", "description": "censored attempts dropped their partial cost"},
        "failing_test": {"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": failing_evidence(store)},
        "rationale": "The defect shows AC-1 did not cover cost retention for censored attempts.",
        "authorized_by": "tester",
    }
    arguments.update(overrides)
    return store.plane.amend_requirement(requirement_id, expected_version=expected_version, idempotency_key=key, **arguments)


# --- definition -----------------------------------------------------------------------------------


def test_a_requirement_records_engineering_criteria_and_tests_at_version_one(store):
    result = define(store)
    view = store.plane.requirement("REQ-1")
    assert (result.subject.subject_id, view.state, view.version, view.title) == ("req/REQ-1", "active", 1, "Attempt history")
    assert [(c["id"], c["scope"], c["version"]) for c in view.criteria] == [("AC-1", "engineering", 1)]
    assert [(t["id"], t["version"]) for t in view.tests] == [("tests/test_lifecycle.py::test_retries", 1)]
    assert view.amendments == ()
    assert define(store).replayed
    with pytest.raises(GuardViolation, match="already"):
        define(store, key="define-again")
    with pytest.raises(IdempotencyConflict):
        define(store, title="A different title")


@pytest.mark.parametrize(
    "overrides",
    [
        {"criteria": []},
        {"tests": []},
        {"criteria": CRITERIA + CRITERIA},
        {"criteria": [{"id": "bad id", "text": "x"}]},
        {"criteria": [{"id": "AC-1", "text": ""}]},
        {"title": ""},
    ],
)
def test_requirement_definitions_must_be_well_formed(store, overrides):
    head = store.ledger.head()
    with pytest.raises(InvalidPayload):
        define(store, **overrides)
    assert store.ledger.head() == head


# --- amendment ------------------------------------------------------------------------------------


def test_an_amendment_adds_criteria_and_tests_and_records_trigger_failing_test_and_rationale(store):
    define(store)
    evidence = failing_evidence(store)
    result = amend(
        store, expected_version=1, key="amend-1",
        failing_test={"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": evidence},
    )
    view = store.plane.requirement("REQ-1")
    assert (view.version, view.state) == (2, "active")
    assert [(c["id"], c["version"]) for c in view.criteria] == [("AC-1", 1), ("AC-2", 2)]
    assert [(t["id"], t["version"]) for t in view.tests] == [
        ("tests/test_lifecycle.py::test_retries", 1), ("tests/test_lifecycle.py::test_censored_cost", 2),
    ]
    (amendment,) = view.amendments
    assert amendment["number"] == 1 and amendment["version"] == 2 and amendment["event_id"] == result.event.event_id
    assert amendment["trigger"] == {"kind": "engineering_defect", "description": "censored attempts dropped their partial cost"}
    assert amendment["failing_test"] == {"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": evidence.to_dict()}
    assert amendment["rationale"].startswith("The defect shows AC-1")
    assert amendment["added_criteria"] == ["AC-2"] and amendment["added_tests"] == ["tests/test_lifecycle.py::test_censored_cost"]


def test_earlier_requirement_versions_stay_readable(store):
    define(store)
    amend(store, expected_version=1, key="amend-1")
    view = store.plane.requirement("REQ-1")
    first = view.at_version(1)
    assert [c["id"] for c in first.criteria] == ["AC-1"] and [t["id"] for t in first.tests] == ["tests/test_lifecycle.py::test_retries"]
    assert first.amendments == () and first.version == 1
    assert view.at_version(2) == view
    with pytest.raises(InvalidPayload, match="version"):
        view.at_version(3)


def test_amendments_are_additive_only_so_a_test_cannot_be_weakened_until_it_passes(store):
    define(store)
    head = store.ledger.head()
    with pytest.raises(GuardViolation, match="additive"):
        amend(store, expected_version=1, key="a", add_criteria=[{"id": "AC-1", "text": "A weaker restatement"}], add_tests=[],
              failing_test={"test_id": "tests/test_lifecycle.py::test_retries", "evidence": failing_evidence(store)})
    with pytest.raises(GuardViolation, match="additive"):
        amend(store, expected_version=1, key="b", add_tests=[{"id": "tests/test_lifecycle.py::test_retries", "text": "relaxed"}])
    assert store.ledger.head() == head
    assert store.plane.requirement("REQ-1").version == 1


@pytest.mark.parametrize("forbidden", ["remove_criteria", "replace_tests", "weaken", "components"])
def test_the_amendment_payload_has_no_way_to_remove_replace_or_touch_components(store, forbidden):
    define(store)
    amended = amend(store, expected_version=1, key="ok")
    payload = dict(amended.event.payload, expected_version=2, **{forbidden: ["AC-1"]})
    with pytest.raises(InvalidPayload, match="exactly the keys"):
        store.ledger.append("RequirementAmended", payload, command_key="forced")


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"rationale": ""}, "rationale"),
        ({"trigger": {"kind": "vibes", "description": "x"}}, "trigger"),
        ({"trigger": {"kind": "engineering_defect", "description": ""}}, "trigger"),
        ({"trigger": None}, "trigger"),
        ({"failing_test": None}, "failing_test"),
        ({"failing_test": {"test_id": "tests/never_registered.py::test_x", "evidence": "see CI"}}, "failing_test"),
        ({"add_criteria": [], "add_tests": []}, "at least one"),
        ({"add_criteria": [{"id": "AC-2", "text": "x"}, {"id": "AC-2", "text": "y"}]}, "duplicate"),
    ],
)
def test_an_amendment_needs_a_trigger_a_failing_test_and_a_rationale(store, overrides, expected):
    define(store)
    head = store.ledger.head()
    with pytest.raises(InvalidPayload, match=expected):
        amend(store, expected_version=1, key="bad", **overrides)
    assert store.ledger.head() == head


def test_the_failing_test_must_be_one_the_requirement_will_carry(store):
    define(store)
    head = store.ledger.head()
    with pytest.raises(GuardViolation, match="failing_test"):
        amend(store, expected_version=1, key="x",
              failing_test={"test_id": "tests/elsewhere.py::test_other", "evidence": failing_evidence(store)})
    assert store.ledger.head() == head
    # An existing test that began failing is a legitimate trigger for a new criterion.
    amend(
        store, expected_version=1, key="y", add_tests=[],
        failing_test={"test_id": "tests/test_lifecycle.py::test_retries", "evidence": failing_evidence(store, 2)},
    )
    assert store.plane.requirement("REQ-1").version == 2


def test_failing_test_evidence_must_exist_as_a_verified_artifact(store):
    define(store)
    missing = store.artifacts.put(b"gone", media_type="text/plain")
    store.artifacts.path_for(missing.digest).unlink()
    head = store.ledger.head()
    with pytest.raises(ArtifactNotFound):
        amend(store, expected_version=1, key="z", failing_test={"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": missing})
    assert store.ledger.head() == head


@pytest.mark.parametrize("where", ["amend", "define"])
def test_a_scientific_scope_change_is_rejected_and_pointed_at_a_new_epoch(store, where):
    scientific = {"id": "SC-1", "text": "Relax the oracle tolerance", "scope": "scientific"}
    head = store.ledger.head()
    if where == "define":
        with pytest.raises(GuardViolation, match="new epoch"):
            define(store, criteria=CRITERIA + [scientific])
    else:
        define(store)
        head = store.ledger.head()
        with pytest.raises(GuardViolation, match="new epoch"):
            amend(store, expected_version=1, key="sci", add_criteria=[scientific])
    assert store.ledger.head() == head


def test_amendments_are_compare_and_set_on_the_requirement_version(store):
    define(store)
    amend(store, expected_version=1, key="first")
    head = store.ledger.head()
    with pytest.raises(VersionConflict):
        amend(store, expected_version=1, key="stale", add_criteria=[{"id": "AC-3", "text": "x"}], add_tests=[])
    with pytest.raises(SubjectNotFound):
        amend(store, "REQ-404", expected_version=1, key="unknown")
    assert store.ledger.head() == head
    amend(store, expected_version=2, key="second", add_criteria=[{"id": "AC-3", "text": "x"}], add_tests=[],
          failing_test={"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": failing_evidence(store, 3)})
    view = store.plane.requirement("REQ-1")
    assert view.version == 3 and [a["number"] for a in view.amendments] == [1, 2]


def test_amendment_commands_are_idempotent(store):
    define(store)
    first = amend(store, expected_version=1, key="same")
    assert amend(store, expected_version=1, key="same").replayed
    assert store.plane.requirement("REQ-1").version == 2
    with pytest.raises(IdempotencyConflict):
        amend(store, expected_version=1, key="same", rationale="A different story")
    assert first.event.event_id == store.plane.requirement("REQ-1").amendments[0]["event_id"]


def test_an_engineering_amendment_leaves_epochs_and_runs_bound_to_their_digests(store):
    epoch_id = open_epoch(store).subject.subject_id
    run_id = propose(store, epoch_id).run_id
    epoch, run = store.plane.epoch(epoch_id), store.plane.run(run_id)
    define(store)
    amend(store, expected_version=1, key="amend")
    assert store.plane.epoch(epoch_id) == epoch and store.plane.run(run_id) == run
    assert store.plane.requirements() == [store.plane.requirement("REQ-1")]


def test_replay_verification_catches_a_requirement_whose_history_was_edited(store):
    define(store)
    amend(store, expected_version=1, key="amend")
    assert store.verify().ok
    conn = sqlite3.connect(store.ledger.path, isolation_level=None)
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')
    (raw,) = conn.execute("SELECT data FROM subject_state WHERE subject_id = 'req/REQ-1'").fetchone()
    data = canonical.decode_canonical(raw.encode())
    data["criteria"] = [c for c in data["criteria"] if c["id"] != "AC-2"]
    data["amendments"] = []
    conn.execute("UPDATE subject_state SET data = ? WHERE subject_id = 'req/REQ-1'", (canonical.encode(data).decode(),))
    report = store.verify()
    assert not report.ok and "state_divergence" in {p.code for p in report.ledger.problems}


def test_failing_test_evidence_is_part_of_the_store_audit(store):
    define(store)
    evidence = failing_evidence(store)
    amend(store, expected_version=1, key="amend", failing_test={"test_id": "tests/test_lifecycle.py::test_censored_cost", "evidence": evidence})
    assert store.verify().ok
    store.artifacts.path_for(evidence.digest).write_bytes(b"edited after the fact")
    report = store.verify()
    assert not report.ok and any(evidence.digest in p.detail for p in report.artifact_problems)
