from concurrent.futures import ThreadPoolExecutor

import pytest

from cognitive_core.broker.service import Lab
from cognitive_core.artifacts import ArtifactRef
from cognitive_core.broker.events import sid as lab_sid
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.broker.git import closure
from cognitive_core.errors import GuardViolation
from cognitive_core.refine.service import Refinery
from cognitive_core.refine.backup import backup, restore


@pytest.fixture
def promoted_root(tmp_path):
    root = tmp_path / "v1-root" / "lab"
    with Lab.init(root, storage="copy-allowed") as lab:
        package = build(lab.store, binding_ir(), CONFIG, key="root-compile")
        lab.create_candidate("baseline", package, key="root-candidate")
        lab.evaluate("baseline", key="root-development")
        lab.prepare("root", "baseline", key="root-integration")
        lab.confirm("root", key="root-confirmation")
        lab.authorize("root", reason="Existing L4 engineering release only", key="root-authorization")
        promotion = lab.promote("root", key="root-promotion")
        lab.activate(promotion["promotion_id"], key="root-activation")
    return root


def _prepare_root_redeployment(refinery, request):
    refinery.create_redeploy_candidate(request, "root")
    refinery.prepare(request, request, mode="redeploy")
    refinery.make_evidence(request)
    refinery.authorize(request, reason="Authorize a tested forward-only root redeployment")


def test_adoption_transfers_ownership_and_fences_already_open_v1_handles(promoted_root, tmp_path):
    anchor_home = tmp_path / "independent-anchors"
    with Lab.open(promoted_root) as legacy:
        with Refinery.open(promoted_root, anchors=anchor_home) as refinery:
            legacy_version = legacy.record("state").version
            adopted = refinery.adopt("root", reason="Opt in to cost-only equivalent refinement")
            assert adopted["comparator"] == "root"
            assert adopted["cycles"] == 0
            assert adopted["main"] == legacy.repo.resolve("refs/heads/main")
            assert legacy.inspect()["pending"] == "refine/v2/" + adopted["lineage"]
            assert legacy.inspect()["version"] == legacy_version + 1
            with pytest.raises(GuardViolation, match="unresolved"):
                legacy.intent("root", key="legacy-after-adoption")
            with pytest.raises(GuardViolation, match="activation"):
                legacy.activate(legacy.record("state").data["active"], key="legacy-activate")
            with pytest.raises(GuardViolation):
                legacy.execute([{"operation": "query", "source": 1, "target": 3}])
            with pytest.raises(GuardViolation):
                legacy.prepare("legacy-after-adoption", "baseline", key="legacy-prepare")
            with pytest.raises(GuardViolation):
                legacy.rollback("root", "legacy-rollback", reason="must remain fenced", key="legacy-rollback")

    with Refinery.open(promoted_root, anchors=anchor_home) as reopened:
        assert reopened.inspect()["lineage"] == adopted["lineage"]
        assert reopened.adopt("root", reason="Idempotent adoption replay")["cycles"] == 0


def test_adopted_root_keeps_v1_loader_for_serving_without_restoring_v1_mutation_authority(
        promoted_root, tmp_path):
    events = [{"operation": "add", "source": 1, "target": 3},
              {"operation": "query", "source": 1, "target": 3}]
    with Lab.open(promoted_root) as legacy:
        expected = legacy.execute(events)
    with Refinery.open(promoted_root, anchors=tmp_path / "anchors") as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        observed = refinery.execute(events)
    assert observed["outputs"] == expected["outputs"]
    assert observed["package"] == expected["package"]


def test_current_anchored_backup_relocates_and_stale_backup_cannot_replace_it(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    snapshot = tmp_path / "snapshot"
    restored_root = tmp_path / "restored-root"
    events = [{"operation": "add", "source": 1, "target": 3},
              {"operation": "query", "source": 1, "target": 3}]
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        expected = refinery.execute(events)
        backup(refinery, snapshot)
    restored = restore(snapshot, restored_root, anchors=anchors, origin=promoted_root)
    assert restored["active"] is True
    assert not promoted_root.exists()
    with Refinery.open(restored_root, anchors=anchors) as refinery:
        assert refinery.inspect()["cycles"] == 0
        assert refinery.execute(events) == expected
        stale_snapshot = tmp_path / "stale-snapshot"
        backup(refinery, stale_snapshot)
        refinery.revoke(
            ArtifactRef.from_dict(refinery.record("state").data["root"]),
            reason="Exercise the anchored stale-restore guard",
        )
        with pytest.raises(GuardViolation, match="revoked"):
            refinery.execute(events)
    with pytest.raises(GuardViolation, match="stale, forked or ambiguous"):
        restore(stale_snapshot, tmp_path / "stale-restore", anchors=anchors, origin=restored_root)
    assert restored_root.exists()


def test_anchor_ledger_gap_replays_the_exact_revocation_once(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        reference = ArtifactRef.from_dict(refinery.record("state").data["root"])
        before = refinery.store.ledger.head()
        finish = refinery.anchor.finish

        def interrupt_after_ledger_append(_event):
            raise RuntimeError("simulated stop after ledger commit, before external anchor advance")

        refinery.anchor.finish = interrupt_after_ledger_append
        with pytest.raises(RuntimeError, match="before external anchor advance"):
            refinery.revoke(reference, reason="Exercise the write-ahead revocation gap")
        refinery.anchor.finish = finish

    with Refinery.open(promoted_root, anchors=anchors) as recovered:
        assert recovered.anchor.snapshot()["pending"] is None
        assert recovered.store.ledger.head().seq == before.seq + 1
        assert recovered.store.ledger.subject(lab_sid("revoked", reference.digest)) is not None
        recovered_head = recovered.store.ledger.head()
    with Refinery.open(promoted_root, anchors=anchors) as replayed:
        assert replayed.store.ledger.head() == recovered_head


def test_post_adoption_controller_evidence_is_anchored_and_proposable(promoted_root, tmp_path):
    from cognitive_core import canonical
    from cognitive_core.compiled.package import measure
    from cognitive_core.proposers.development import development_proposal
    from cognitive_core.search import greedy_baseline

    anchors = tmp_path / "anchors"
    smaller, _ = greedy_baseline(binding_ir())
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        basis = refinery.proposal_basis()
        with refinery.evidence_session() as session:
            outputs = {}
            for name, ir in (("neutral", binding_ir()), ("contender", smaller)):
                package = build(session, ir, CONFIG, key="post-adoption-" + name, regime="supplied-coreir")
                outputs[name] = (package, measure(session, package, partition="development",
                                                  key="post-adoption-" + name))
        head = refinery.store.ledger.head()
        assert refinery.anchor.snapshot()["pending"] is None
        assert refinery.anchor.snapshot()["head"] == {"seq": head.seq, "event_hash": head.event_hash}

    with Refinery.open(promoted_root, anchors=anchors) as reopened:
        keys = {event.command_key for event in reopened.store.ledger.events()}
        assert "binding:v1:development:" + canonical.digest("post-adoption-contender") in keys
        campaign = reopened.store.artifacts.put_json(
            {"schema": "test.controller-generation/1", "generation": 1}, schema="test.controller-generation/1")
        proposals = {
            name: development_proposal(reopened.store, basis, package=package, receipt=receipt,
                                       campaign=campaign, provenance={"campaign_id": "test-controller"})
            for name, (package, receipt) in outputs.items()
        }
        with pytest.raises(GuardViolation, match="strictly improve"):
            reopened.import_proposal(proposals["neutral"])
        imported = reopened.import_proposal(proposals["contender"])
        assert imported["comparator"] == "root"
        assert reopened.execute([{"operation": "add", "source": 1, "target": 3},
                                 {"operation": "query", "source": 1, "target": 3}])["outputs"]


def test_v1_loader_rejects_a_v2_registry_tree(promoted_root):
    with Lab.open(promoted_root) as lab:
        integration = lab.record("integration", "root").data
        files = lab.repo.tree(integration["commit"])
        registry = lab.store.artifacts.read_json(ArtifactRef.from_dict(integration["registry"]))
        v2_registry = {
            **registry,
            "schema": "lab.registry/2",
            "default": "refined",
            "slots": {"refined": integration["package"]},
            "lineage": "test-lineage",
            "policy": {"digest": "policy"},
            "authority": {"digest": "authority"},
        }
        registry_ref = lab.store.artifacts.put_json(v2_registry, schema="lab.registry/2")
        files["registry.json"] = lab.store.artifacts.read(registry_ref)
        commit = lab.repo.commit(files, integration["base"], "Test v2 registry refusal")
        forged = {
            **integration,
            "commit": commit,
            "tree": lab.repo.tree_oid(commit),
            "registry": registry_ref.to_dict(),
            "closure": closure(files),
            "refs": [],
        }
        with pytest.raises(GuardViolation, match="registry routing"):
            lab._load(forged)


def test_forward_redeployment_evidence_replays_after_main_moves(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    events = [{"operation": "add", "source": 1, "target": 3},
              {"operation": "query", "source": 1, "target": 3}]
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        _prepare_root_redeployment(refinery, "restore-root")
        evidence = refinery.record("evidence", "restore-root").data
        operation = refinery.promote("restore-root")
        assert operation["state"] == "completed"
        refinery.activate("release-1")
        assert refinery.execute(events)["outputs"]
        assert refinery.inspect()["cycles"] == 0
        assert refinery.inspect()["main"] == operation["commit"]
        assert refinery.record("evidence", "restore-root").data["evidence"] == evidence["evidence"]
        release = refinery.record("release", "release-1").data
        root_evidence = refinery.record("release", "root").data["evidence"]
        assert release["evidence"] == root_evidence
        redeployment = refinery.create_redeploy_candidate("replay-release", "release-1")
        assert redeployment["proposal"] == root_evidence


def test_revoked_original_root_oracle_blocks_inherited_serving(promoted_root, tmp_path):
    with Refinery.open(promoted_root, anchors=tmp_path / "anchors") as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        oracle = refinery.store.plane.epoch("epoch/binding-task-v1/1").components["oracle"]
        refinery.revoke(oracle, reason="Revoke an inherited original-root oracle dependency")
        with pytest.raises(GuardViolation, match="revoked"):
            refinery.execute([{"operation": "query", "source": 1, "target": 3}])


def test_unanchored_legacy_revocation_fails_closed_after_ownership_transfer(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Lab.open(promoted_root) as legacy:
        with Refinery.open(promoted_root, anchors=anchors) as refinery:
            refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
            root_evidence = ArtifactRef.from_dict(refinery.record("state").data["root"])
        legacy.revoke(root_evidence, reason="Unsupported legacy mutation after v2 ownership transfer",
                      key="legacy-revocation")
    with pytest.raises(GuardViolation, match="unanchored ledger event LabRevoked"):
        Refinery.open(promoted_root, anchors=anchors)


def test_concurrent_idempotent_revocation_commits_one_anchored_event(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        reference = ArtifactRef.from_dict(refinery.record("state").data["root"])

    def revoke_once():
        with Refinery.open(promoted_root, anchors=anchors) as refinery:
            return refinery.revoke(reference, reason="Concurrent exact replay")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: revoke_once(), range(2)))
    assert results[0] == results[1]
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        events = [event for event in refinery.store.ledger.events()
                  if event.kind == "LabRevoked" and event.payload["ref"] == reference.to_dict()]
        assert len(events) == 1
        assert refinery.anchor.snapshot()["head"] == {
            "seq": refinery.store.ledger.head().seq,
            "event_hash": refinery.store.ledger.head().event_hash,
        }


def test_abandoned_intent_remains_fenced(promoted_root, tmp_path):
    with Refinery.open(promoted_root, anchors=tmp_path / "anchors") as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        _prepare_root_redeployment(refinery, "abandoned-root")
        intent = refinery.intent("abandoned-root")
        refinery.abandon(intent["operation"], reason="Test durable abandonment")
        assert refinery.record("operation", intent["operation"]).state == "abandoned"
        assert refinery.reconcile(intent["operation"])["state"] == "abandoned"
        with pytest.raises(GuardViolation, match="fenced abandoned"):
            refinery.promote("abandoned-root")


def test_foreign_main_drift_cannot_complete_a_refinement_intent(promoted_root, tmp_path):
    with Refinery.open(promoted_root, anchors=tmp_path / "anchors") as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        _prepare_root_redeployment(refinery, "foreign-drift")
        intent = refinery.intent("foreign-drift")
        refinery.repo.git(
            "update-ref", "refs/heads/main", intent["commit"], intent["base"])
        with pytest.raises(GuardViolation, match="main changed"):
            refinery.promote("foreign-drift")
        with pytest.raises(GuardViolation, match="without the exact durable receipt"):
            refinery.reconcile(intent["operation"])
