import sqlite3
from zipfile import ZipFile

import pytest

from cognitive_core.errors import GuardViolation
from cognitive_core.proposers.l5_journal import (
    _expected_baseline_state,
    import_l5_archive,
    read_finished_journal,
    select_nominee,
)
from cognitive_core.artifacts import ArtifactRef
from cognitive_core import canonical

ARCHIVE = "evidence/l5-installed-run.zip"


def test_adopted_baseline_fence_accounts_for_the_v1_state_version():
    baseline = {"version": 17, "pending": None, "main": "historical-main", "git_refs": {}}
    expected = _expected_baseline_state(baseline, "lineage-1")
    assert expected == {
        "version": 18, "pending": "refine/v2/lineage-1",
        "main": "historical-main", "git_refs": {},
    }
    assert baseline["version"] == 17 and baseline["pending"] is None


def test_engineering_fixture_journal_selects_the_best_search_arm_not_the_static_tie():
    with ZipFile(ARCHIVE) as archive:
        journal_bytes = archive.read("campaign/campaign.sqlite3")
        index = canonical.decode_canonical(archive.read("index.json"))
    journal = read_finished_journal(journal_bytes, index)
    selection = select_nominee(journal["state"], {"stored_parameters": 1825, "affine_rows": 623, "edge_weights": 1202})
    assert journal["identity"] == "b845faf1f560424d97e774ffe92f020c"
    assert selection["arm"] == "2"
    assert selection["candidate"]["id"] == "2/0/2"
    assert selection["candidate"]["package"]["digest"] == "6913a8368147ef0f2a4417b105dbe0b7a965d6299443b42859cdb6c280fb12cb"
    assert selection["ties_static"] is True


def test_engineering_fixture_archive_cannot_masquerade_as_the_restored_l4_l5_lineage():
    with ZipFile(ARCHIVE) as archive:
        index = canonical.decode_canonical(archive.read("index.json"))
    baseline = index["baseline"]
    with pytest.raises(GuardViolation, match="exact restored, confirmed L4 root"):
        import_l5_archive(
            None, ARCHIVE,
            root_package=ArtifactRef.from_dict(baseline["package"]),
            root_ir=ArtifactRef.from_dict(baseline["manifest"]["ir"]),
            comparator="root",
        )


def test_finished_l5_import_rejects_a_modified_journal_event():
    with ZipFile(ARCHIVE) as archive:
        journal_bytes = archive.read("campaign/campaign.sqlite3")
        index = canonical.decode_canonical(archive.read("index.json"))
    conn = sqlite3.connect(":memory:")
    try:
        conn.deserialize(journal_bytes)
        raw, = conn.execute("SELECT bytes FROM events WHERE seq=2").fetchone()
        tampered = bytearray(raw)
        tampered[-2] ^= 1
        conn.execute("UPDATE events SET bytes=? WHERE seq=2", (bytes(tampered),))
        conn.commit()
        invalid = conn.serialize()
    finally:
        conn.close()
    with pytest.raises(GuardViolation, match="chain is invalid"):
        read_finished_journal(invalid, index)
