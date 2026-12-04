import shutil

import pytest

from cognitive_core.artifacts import ArtifactRef
from cognitive_core.broker.service import Lab
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import GuardViolation, IdempotencyConflict

EPISODE = [
    {"operation": "add", "source": 0, "target": 1},
    {"operation": "add", "source": 1, "target": 2},
    {"operation": "query", "source": 0, "target": 2},
]


@pytest.fixture(scope="module")
def confirmed(tmp_path_factory):
    root = tmp_path_factory.mktemp("confirmed") / "lab"
    with Lab.init(root, storage="copy-allowed") as lab:
        package = build(lab.store, binding_ir(), CONFIG, key="compile")
        lab.create_candidate("trial", package, key="candidate")
        lab.create_candidate("sibling", package, key="sibling")
        development = lab.evaluate("trial", key="development")
        assert lab.store.artifacts.read_json(development)["correct"] == 416
        lab.prepare("release", "trial", key="prepare")
        evidence = lab.confirm("release", key="confirmation")
        lab.authorize("release", reason="Explicit local engineering release", key="authorize")
        assert lab.store.artifacts.read_json(evidence)["candidate"]["commit"]
        lab.store.verify().raise_if_failed()
    return root


@pytest.fixture
def lab(confirmed, tmp_path):
    # Protocol fixture clones of the same consumed store, NOT new scientific replications.
    with Lab.open(confirmed) as source:
        source.backup(tmp_path / "snapshot")
    Lab.restore(tmp_path / "snapshot", tmp_path / "lab")
    with Lab.open(tmp_path / "lab") as value:
        yield value


def test_exact_evidence_authority_and_receipt_idempotence(lab):
    result = lab.promote("release", key="promote")
    assert lab.reconcile(result["promotion_id"])["state"] == "completed"
    assert lab.reconcile(result["promotion_id"])["state"] == "completed"
    assert lab.promote("release", key="promote") == result
    assert lab.activate(result["promotion_id"], key="activate")["package"]
    assert lab.execute(EPISODE)["outputs"][-1] == [0, 1, 1]
    with pytest.raises((GuardViolation, IdempotencyConflict)):
        lab.promote("another-request", key="promote")
    with pytest.raises(GuardViolation, match="base"):
        lab.prepare("stale", "sibling", key="stale")
    with pytest.raises(GuardViolation):
        lab.confirm("release", key="second-look")
    lab.store.verify().raise_if_failed()


def test_advanced_main_without_receipt_is_not_success_and_fences(lab):
    intent = lab.intent("release", key="intent")
    foreign = lab.repo.commit({"config.json": b"{}"}, lab.repo.initial, "Unrelated advancement")
    lab.repo.git("update-ref", "refs/heads/main", foreign)
    with pytest.raises(GuardViolation, match="base"):
        lab.reconcile(intent["promotion_id"])
    with pytest.raises(GuardViolation, match="unresolved"):
        lab.intent("release", key="second")


def test_receipt_target_must_match_but_historical_completion_survives(lab):
    intent = lab.intent("release", key="intent")
    lab.repo.git("update-ref", intent["receipt_ref"], lab.repo.initial)
    with pytest.raises(GuardViolation, match="receipt"):
        lab.reconcile(intent["promotion_id"])
    lab.repo.git("update-ref", intent["receipt_ref"], intent["commit"])
    lab.repo.git("update-ref", "refs/heads/main", intent["commit"])
    lab.reconcile(intent["promotion_id"])
    foreign = lab.repo.commit({"config.json": b"{}"}, intent["commit"], "Later main")
    lab.repo.git("update-ref", "refs/heads/main", foreign)
    assert lab.reconcile(intent["promotion_id"])["state"] == "completed"
    with pytest.raises(GuardViolation, match="main"):
        lab.activate(intent["promotion_id"], key="not-current")


def test_revocation_beats_projection_and_no_valid_fallback(lab):
    result = lab.promote("release", key="promote")
    lab.activate(result["promotion_id"], key="activate")
    package = ArtifactRef.from_dict(lab.execute(EPISODE)["package"])
    lab.store.graph.sync()
    lab.revoke(package, reason="Operator invalidated package", key="revoke")
    with pytest.raises(GuardViolation, match="revoked"):
        lab.activate(result["promotion_id"], key="again")
    with pytest.raises(GuardViolation, match="revoked"):
        lab.execute(EPISODE)
    with pytest.raises(GuardViolation, match="no valid fallback"):
        lab.rollback(result["promotion_id"], "rollback", reason="rollback", key="rollback")


def test_evidence_cannot_be_replaced_by_self_reported_score(lab):
    data = lab.record("integration", "release").data
    forged = lab.store.artifacts.put_json({"pass": True, "producer": "trusted-evaluator"}, schema="lab.evidence/1")
    with pytest.raises(GuardViolation):
        lab.store.ledger.append("LabEvidence", {
            "request": "release", "ref": forged.to_dict(), "receipt": forged.to_dict(),
            "run": "fake", "refs": [forged.to_dict()],
        }, producer="trusted-evaluator", command_key="forged")
    assert data["candidate"] == "trial"


def test_missing_artifact_blocks_activation(lab):
    result = lab.promote("release", key="promote")
    package = ArtifactRef.from_dict(lab.record("candidate", "trial").data["package"])
    weights = ArtifactRef.from_dict(lab.store.artifacts.read_json(package)["weights"])
    # Resolve the actual object path from the CAS, not a fake reader.
    matches = [p for p in lab.store.root.rglob("*") if p.is_file() and p.read_bytes() == lab.store.artifacts.read(weights)]
    assert len(matches) == 1
    matches[0].unlink()
    with pytest.raises(Exception, match="not found|missing"):
        lab.activate(result["promotion_id"], key="activate")


def test_verified_restore_executes_after_original_lab_removed(lab, tmp_path):
    result = lab.promote("release", key="promote")
    lab.activate(result["promotion_id"], key="activate")
    expected = lab.execute(EPISODE)
    snapshot = tmp_path / "release-backup"
    lab.backup(snapshot)
    original = lab.root
    lab.close()
    shutil.rmtree(original)
    Lab.restore(snapshot, tmp_path / "restored")
    with Lab.open(tmp_path / "restored") as restored:
        assert restored.execute(EPISODE) == expected
        assert restored.store.graph.verify().ok
        restored.store.verify().raise_if_failed()


def test_mixed_snapshot_is_rejected(lab, tmp_path):
    snapshot = tmp_path / "mixed"
    lab.backup(snapshot)
    (snapshot / "lab" / "identity.json").write_bytes(b"{}")
    with pytest.raises(GuardViolation, match="snapshot"):
        Lab.restore(snapshot, tmp_path / "restored")
