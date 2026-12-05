import pytest
import json
import multiprocessing
import subprocess
import sys

from cognitive_core.artifacts import ArtifactRef, ArtifactNotFound
from cognitive_core.broker.cleanup import remove_lab
from cognitive_core.broker.service import Lab
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import GuardViolation, IdempotencyConflict, SubjectNotFound, IllegalTransition
from _broker_workers import pause_after_git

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
    assert lab.execute(EPISODE)["outputs"][-1] == [1, 1, 1]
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
    with pytest.raises((GuardViolation, SubjectNotFound)):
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
    with pytest.raises(ArtifactNotFound):
        lab.activate(result["promotion_id"], key="activate")


def test_verified_restore_executes_after_original_lab_removed(lab, tmp_path):
    result = lab.promote("release", key="promote")
    lab.activate(result["promotion_id"], key="activate")
    expected = lab.execute(EPISODE)
    snapshot = tmp_path / "release-backup"
    lab.backup(snapshot)
    original = lab.root
    lab.close()
    remove_lab(original, lab.repo.identity["repo_id"])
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


def test_real_process_termination_after_git_before_ledger_completion(lab):
    root = lab.root
    lab.close()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=pause_after_git, args=(str(root), child))
    worker.start()
    child.close()
    try:
        assert parent.poll(90), "child never reached successful Git transaction"
        intent = parent.recv()
        with Lab.open(root) as check:
            assert check.repo.resolve(intent["receipt_ref"]) == intent["commit"]
            assert check.record("promotion", intent["promotion_id"]).state == "pending"
        worker.terminate()
        worker.join(15)
        assert not worker.is_alive() and worker.exitcode != 0
        command = [sys.executable, "-m", "cognitive_core", "--store", str(root / "store"),
                   "lab", "reconcile", intent["promotion_id"]]
        for _ in range(2):
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout)["result"]["state"] == "completed"
        with Lab.open(root) as check:
            assert sum(e.kind == "LabCompleted" for e in check.store.ledger.events()) == 1
            check.store.verify().raise_if_failed()
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(15)
        parent.close()


def test_unchanged_closure_rollback_is_new_authorized_history_not_second_look(lab):
    first = lab.promote("release", key="promote")
    lab.rollback(first["promotion_id"], "reselect", reason="Request rollback selection", key="rollback")
    with pytest.raises(GuardViolation, match="authorization"):
        lab.promote("reselect", key="second")
    lab.authorize("reselect", reason="Explicit local rollback authorization", key="second-auth")
    second = lab.promote("reselect", key="second")
    assert first["commit"] != second["commit"]
    assert lab.repo.tree_oid(first["commit"]) == lab.repo.tree_oid(second["commit"])
    lab.activate(second["promotion_id"], key="activate")
    assert lab.execute(EPISODE)["outputs"][-1] == [1, 1, 1]
    assert lab.reconcile(first["promotion_id"])["state"] == "completed"
    assert sum(e.kind == "RunProposed" and e.command_key == "binding:v1:confirmation:one-look"
               for e in lab.store.ledger.events()) == 1


def test_revoked_authority_blocks_promotion_even_with_valid_score(lab):
    authority = ArtifactRef.from_dict(lab.record("state").data["authority"])
    lab.revoke(authority, reason="Local authority withdrawn", key="withdraw")
    with pytest.raises(GuardViolation, match="revoked"):
        lab.promote("release", key="promote")


def test_censored_confirmation_is_not_retriable(tmp_path):
    with Lab.init(tmp_path / "censored", storage="copy-allowed") as lab:
        package = build(lab.store, binding_ir(), CONFIG, key="compile")
        lab.create_candidate("trial", package, key="candidate")
        lab.prepare("release", "trial", key="prepare")
        lab.backup(tmp_path / "unconsumed")
        def unavailable(*args):
            raise RuntimeError("explicit integration-runner outage")
        lab._predict = unavailable
        with pytest.raises(GuardViolation, match="failed/censored"):
            lab.confirm("release", key="one")
        with pytest.raises(IdempotencyConflict):
            lab.confirm("release", key="retry")
        assert len(lab.store.plane.runs()) == 1
        assert lab.store.plane.runs()[0].state == "censored"
        with pytest.raises(GuardViolation, match="unconsumed"):
            Lab.restore(tmp_path / "unconsumed", tmp_path / "budget-reset")


def test_revoked_authorization_blocks_execution_not_only_activation(lab):
    result = lab.promote("release", key="promote")
    lab.activate(result["promotion_id"], key="activate")
    authorization = ArtifactRef.from_dict(lab.record("authorization", "release").data["ref"])
    lab.revoke(authorization, reason="Selection consent withdrawn", key="withdraw")
    with pytest.raises(GuardViolation, match="revoked"):
        lab.execute(EPISODE)


def test_abandoned_intent_clears_fence_without_resurrecting_old_worker(lab):
    intent = lab.intent("release", key="intent")
    lab.abandon(intent["promotion_id"], reason="Operator cancelled before effect", key="cancel")
    assert lab.record("state").data["pending"] is None
    assert lab.reconcile(intent["promotion_id"])["state"] == "abandoned"
    with pytest.raises(GuardViolation, match="abandoned"):
        lab.promote("release", key="intent")
    result = lab.promote("release", key="fresh")
    assert result["state"] == "completed"
    with pytest.raises(IllegalTransition):
        lab.abandon(result["promotion_id"], reason="Cannot delete history", key="cancel-completed")


def test_imported_candidate_uses_same_ledger_and_closure_guards(lab, tmp_path):
    from cognitive_core.broker.git import GitRepository
    original = lab.record("candidate", "trial").data
    sender = GitRepository.create(tmp_path / "sender")
    c = sender.candidate("return", lab.repo.tree(original["commit"]), sender.initial)
    imported = lab.import_candidate("imported", sender.git_dir, c["commit"],
                                   ArtifactRef.from_dict(original["package"]), key="imported")
    assert imported["source"]["commit"] == c["commit"]
    assert lab._candidate("imported")["commit"] == imported["commit"]
    assert lab.record("candidate", "imported").state == "committed"


def test_real_development_run_cannot_impersonate_confirmation_evidence(lab):
    lab.prepare("fake-release", "trial", key="fake-prepare")
    development, = [r for r in lab.store.plane.runs()
                    if lab.store.artifacts.read_json(r.spec)["partition"] == "development"]
    attempt, = lab.store.plane.attempts(development.run_id)
    evidence = lab.record("evidence", "release").data
    with pytest.raises(GuardViolation, match="one-look"):
        lab.store.ledger.append("LabEvidence", {
            **evidence, "request": "fake-release", "run": development.run_id,
            "receipt": attempt.result.to_dict(),
        }, command_key="development-forgery", producer="trusted-evaluator")


def test_actual_loader_rejects_an_internally_consistent_misrouting_tree(lab):
    from cognitive_core import canonical
    from cognitive_core.broker.git import closure
    original = lab.record("integration", "release").data
    files = lab.repo.tree(original["commit"])
    registry = canonical.decode_canonical(files["registry.json"])
    registry["default"] = "some-other-slot"
    files["registry.json"] = canonical.encode(registry)
    registry_ref = lab.store.artifacts.put_json(registry, schema="lab.registry/1")
    commit = lab.repo.commit(files, original["base"], "Misrouted integration")
    changed = {**original, "commit": commit, "tree": lab.repo.tree_oid(commit),
               "registry": registry_ref.to_dict(), "closure": closure(files)}
    with pytest.raises(GuardViolation, match="routing"):
        lab._load(changed)


def test_epoch_component_revocation_invalidates_affected_release(lab):
    from cognitive_core.binding.epoch import EPOCH
    oracle = lab.store.plane.epoch(EPOCH).components["oracle"]
    lab.revoke(oracle, reason="Frozen oracle invalidated", key="revoke-oracle")
    with pytest.raises(GuardViolation, match="revoked"):
        lab.promote("release", key="promote")
