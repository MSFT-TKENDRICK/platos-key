from types import SimpleNamespace

import pytest

from cognitive_core.errors import GuardViolation
from cognitive_core.refine.anchor import AuthorityAnchor


def test_anchor_write_ahead_intent_survives_reopen_and_needs_exact_finish(tmp_path):
    path = tmp_path / "external" / "lineage.sqlite3"
    identity = {"store": "store-a", "repo": "repo-a", "root": "commit-a"}
    head = {"seq": 4, "event_hash": "a" * 64}
    anchor = AuthorityAnchor(path, identity, tmp_path / "lab", initial_head=head)
    pending = {
        "previous": head,
        "event": {
            "event_id": "00000000-0000-4000-8000-000000000001",
            "kind": "RefineAdopted",
            "payload": {"lineage": "lineage-a"},
            "recorded_at": "2026-12-05T00:00:00.000000Z",
            "command_key": "refine:adopt",
            "producer": "local-refinery/2",
        },
    }
    anchor.begin(pending)
    reopened = AuthorityAnchor(path, identity, tmp_path / "lab")
    assert reopened.snapshot()["pending"] == pending
    with pytest.raises(GuardViolation, match="another durable"):
        reopened.begin({**pending, "event": {**pending["event"], "event_id": "other"}})


def test_anchor_rejects_an_archive_copy_and_retired_location(tmp_path):
    path = tmp_path / "anchors" / "lineage.sqlite3"
    identity = {"store": "store-a", "repo": "repo-a"}
    AuthorityAnchor(path, identity, tmp_path / "lab", initial_head={"seq": 0, "event_hash": "a" * 64})
    with pytest.raises(GuardViolation, match="another location"):
        AuthorityAnchor(path, identity, tmp_path / "copied-lab")


def test_anchor_advances_only_after_matching_ledger_event_is_observed(tmp_path):
    path = tmp_path / "anchors" / "lineage.sqlite3"
    identity = {"store": "store-a", "repo": "repo-a"}
    previous = {"seq": 7, "event_hash": "a" * 64}
    anchor = AuthorityAnchor(path, identity, tmp_path / "lab", initial_head=previous)
    record = {
        "event_id": "00000000-0000-4000-8000-000000000001",
        "kind": "RefineAdopted",
        "payload": {"lineage": "lineage-a"},
        "recorded_at": "2026-12-05T00:00:00.000000Z",
        "effective_at": None,
        "caused_by": [],
        "supersedes": [],
        "command_key": "refine:adopt",
        "producer": "local-refinery/2",
    }
    anchor.begin({"previous": previous, "event": record})
    wrong = SimpleNamespace(
        **{**record, "kind": "LabRevoked", "seq": 8, "event_hash": "b" * 64, "prev_hash": "a" * 64}
    )
    with pytest.raises(GuardViolation, match="differs"):
        anchor.finish(wrong)
    assert anchor.snapshot()["pending"] is not None
    committed = SimpleNamespace(
        **{**record, "seq": 8, "event_hash": "c" * 64, "prev_hash": "a" * 64}
    )
    anchor.finish(committed)
    assert anchor.snapshot()["head"] == {"seq": 8, "event_hash": "c" * 64}
    assert anchor.snapshot()["pending"] is None
