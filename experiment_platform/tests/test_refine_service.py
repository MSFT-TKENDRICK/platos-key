from concurrent.futures import ThreadPoolExecutor

import pytest

from cognitive_core.broker.service import Lab
from cognitive_core.artifacts import ArtifactRef
from cognitive_core.broker.events import sid as lab_sid
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build, measure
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


_KILL_AFTER_EVIDENCE_INTENT = """
import os, sys
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.refine.service import Refinery
from cognitive_core.search import greedy_baseline

smaller, _ = greedy_baseline(binding_ir())
with Refinery.open(sys.argv[1], anchors=sys.argv[2]) as refinery:
    begin = refinery.anchor.begin

    def begin_then_die(intent):
        begin(intent)
        print(intent["event"]["event_id"], intent["event"]["command_key"], flush=True)
        os._exit(41)

    refinery.anchor.begin = begin_then_die
    with refinery.evidence_session() as session:
        build(session, smaller, CONFIG, key="killed-contender", regime="supplied-coreir")
"""


def test_killed_post_adoption_evidence_intent_replays_exactly_once(promoted_root, tmp_path):
    import subprocess
    import sys

    from cognitive_core.search import greedy_baseline

    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        before = refinery.store.ledger.head()
    killed = subprocess.run([sys.executable, "-c", _KILL_AFTER_EVIDENCE_INTENT, str(promoted_root), str(anchors)],
                            capture_output=True, text=True, timeout=120)
    assert killed.returncode == 41, killed.stderr
    event_id, command_key = killed.stdout.split()
    with Refinery.open(promoted_root, anchors=anchors) as recovered:
        assert recovered.store.ledger.head().seq == before.seq + 1
        assert recovered.store.ledger.event_by_id(event_id).command_key == command_key
        assert recovered.anchor.snapshot()["pending"] is None
        smaller, _ = greedy_baseline(binding_ir())
        with recovered.evidence_session() as session:
            first = build(session, smaller, CONFIG, key="killed-contender", regime="supplied-coreir")
        with recovered.evidence_session() as session:
            assert build(session, smaller, CONFIG, key="killed-contender", regime="supplied-coreir") == first
        keys = [event.command_key for event in recovered.store.ledger.events()]
        assert keys.count(command_key) == 1
        assert len(keys) == len(set(keys))
        head = recovered.store.ledger.head()
        assert recovered.anchor.snapshot()["head"] == {"seq": head.seq, "event_hash": head.event_hash}


class _WorkerStopped(BaseException):
    pass


def test_post_adoption_evidence_censors_stopped_runs_and_refuses_authority_writes(
        promoted_root, tmp_path, monkeypatch):
    from cognitive_core import canonical
    from cognitive_core.binding.epoch import EPOCH
    from cognitive_core.binding.protocol import recover_interrupted
    from cognitive_core.compiled import package as compiled_package
    from cognitive_core.proposers.development import development_proposal

    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        basis = refinery.proposal_basis()
        with refinery.evidence_session() as session:
            package = build(session, binding_ir(), CONFIG, key="stopped", regime="supplied-coreir")

            def stopped(*_args):
                raise _WorkerStopped()

            monkeypatch.setattr(compiled_package, "predict", stopped)
            with pytest.raises(_WorkerStopped):
                measure(session, package, partition="development", key="stopped")
            monkeypatch.undo()
            with pytest.raises(GuardViolation, match="explicit censor recovery"):
                measure(session, package, partition="development", key="stopped")
            proposal_key = "binding:v1:development:" + canonical.digest("stopped")
            run_id = next(event.payload["run_id"] for event in session.ledger.events()
                          if event.command_key == proposal_key)
            receipt = recover_interrupted(session, run_id, reason="controller worker stopped")
            assert session.plane.run(run_id).state == "censored"
            assert session.plane.attempts(run_id)[0].outcome == "censored"

            head = session.ledger.head()
            spec = ArtifactRef.from_dict(session.plane.run(run_id).spec.to_dict())
            refused = [
                ("RefineProposed", {"forged": True}, "refine:forged"),
                ("LabRevoked", {"ref": spec.to_dict()}, "forged-revocation"),
                ("EntityDeclared", {"entity_id": "binding/Nomination/" + "0" * 64, "entity_kind": "Nomination"},
                 "binding/Nomination/" + "0" * 64),
                ("RunProposed", {"spec": spec.to_dict(), "epoch_id": EPOCH}, "binding:v1:confirmation:second-look"),
            ]
            for kind, payload, key in refused:
                with pytest.raises(GuardViolation):
                    session.ledger.append(kind, payload, command_key=key)
            assert session.ledger.head() == head
        assert refinery.anchor.snapshot()["pending"] is None

    with Refinery.open(promoted_root, anchors=anchors) as reopened:
        campaign = reopened.store.artifacts.put_json({"schema": "test.controller-generation/1"},
                                                     schema="test.controller-generation/1")
        proposal = development_proposal(reopened.store, basis, package=package, receipt=receipt,
                                        campaign=campaign, provenance={"campaign_id": "test-controller"})
        with pytest.raises(GuardViolation, match="exact passing development receipt"):
            reopened.import_proposal(proposal)


def test_direct_frozen_build_outside_the_evidence_session_still_fails_closed(promoted_root, tmp_path):
    from cognitive_core.search import greedy_baseline

    anchors = tmp_path / "anchors"
    smaller, _ = greedy_baseline(binding_ir())
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        build(refinery.store, smaller, CONFIG, key="unanchored-contender", regime="supplied-coreir")
    with pytest.raises(GuardViolation, match="unanchored ledger event"):
        Refinery.open(promoted_root, anchors=anchors)


def test_failed_refinement_append_leaves_no_pending_anchor_intent(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        head = refinery.store.ledger.head()
        with pytest.raises(Exception):
            refinery._emit("RefineProposed", {"malformed": True}, "malformed-proposal")
        assert refinery.anchor.snapshot()["pending"] is None
        assert refinery.store.ledger.head() == head
        assert refinery.inspect()["lineage"]
    with Refinery.open(promoted_root, anchors=anchors) as reopened:
        assert reopened.store.ledger.head() == head


def test_reconciler_rereads_an_intent_its_owner_settled_while_it_waited(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        reference = ArtifactRef.from_dict(refinery.record("state").data["root"])
        seen, begin = [], refinery.anchor.begin
        refinery.anchor.begin = lambda intent: (seen.append(intent), begin(intent))[1]
        with pytest.raises(Exception):
            refinery._emit("RefineProposed", {"malformed": True}, "abandoned-by-owner")
        refinery.revoke(reference, reason="Committed and finished by its owner")
    abandoned, committed = seen
    with Refinery.open(promoted_root, anchors=anchors) as observer:
        head = observer.anchor.snapshot()["head"]
        assert observer._replay_pending(committed) is True
        assert observer._replay_pending(abandoned) is False
        assert observer.anchor.snapshot()["head"] == head
        assert observer.anchor.snapshot()["pending"] is None
        assert observer.inspect()["lineage"]


def test_promote_refuses_its_git_transaction_while_an_anchored_write_is_unresolved(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        _prepare_root_redeployment(refinery, "contended-root")
        intent = refinery.intent("contended-root")
        check_live, begin = refinery._check_live, refinery.anchor.begin

        def peer_dies_after_its_abandonment_intent(pending):
            begin(pending)
            raise _WorkerStopped()

        def peer_abandons_after_the_last_unlocked_live_check(references):
            refinery._check_live = check_live
            check_live(references)
            refinery.anchor.begin = peer_dies_after_its_abandonment_intent
            try:
                with pytest.raises(_WorkerStopped):
                    refinery.abandon(intent["operation"], reason="Peer stopped before its ledger commit")
            finally:
                refinery.anchor.begin = begin

        refinery._check_live = peer_abandons_after_the_last_unlocked_live_check
        with pytest.raises(GuardViolation, match="unresolved"):
            refinery.promote("contended-root")
        assert refinery.repo.resolve("refs/heads/main") == intent["base"]
        assert refinery.repo.resolve(intent["receipt_ref"], missing=True) is None
    with Refinery.open(promoted_root, anchors=anchors) as recovered:
        assert recovered.record("operation", intent["operation"]).state == "abandoned"
        assert [event.kind for event in recovered.store.ledger.events()].count("RefineAbandoned") == 1
        assert recovered.anchor.snapshot()["pending"] is None


def test_owner_finish_after_a_peer_settled_its_event_and_began_another_is_not_a_failure(
        promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        first, second = (refinery.store.artifacts.put_json({"revocable": n}, schema="test.revocable/1")
                         for n in (1, 2))
        finish = refinery.anchor.finish

        def peer_runs_before_the_owner_finishes(event):
            refinery.anchor.finish = finish
            with Refinery.open(promoted_root, anchors=anchors) as peer:
                peer.anchor.finish = lambda _event: None
                peer.revoke(second, reason="Peer commits but has not finished its anchor yet")
            return finish(event)

        refinery.anchor.finish = peer_runs_before_the_owner_finishes
        assert refinery.revoke(first, reason="Owner finishes after its peer moved on")
        assert refinery.inspect()["lineage"]
        head = refinery.store.ledger.head()
        state = refinery.anchor.snapshot()
        assert state["pending"] is None
        assert state["head"] == {"seq": head.seq, "event_hash": head.event_hash}
        revoked = [event.payload["ref"] for event in refinery.store.ledger.events() if event.kind == "LabRevoked"]
        assert revoked == [first.to_dict(), second.to_dict()]


def test_reader_whose_anchor_snapshot_predates_a_committed_write_rereads_it(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    with Refinery.open(promoted_root, anchors=anchors) as reader:
        reader.adopt("root", reason="Opt in to verified local cost-only refinement")
        revocable = reader.store.artifacts.put_json({"revocable": 3}, schema="test.revocable/1")
        ledger_head = reader.store.ledger.head

        def writer_commits_between_the_anchor_and_ledger_reads():
            reader.store.ledger.head = ledger_head
            with Refinery.open(promoted_root, anchors=anchors) as writer:
                writer.revoke(revocable, reason="Writer commits after the reader's anchor snapshot")
            return ledger_head()

        reader.store.ledger.head = writer_commits_between_the_anchor_and_ledger_reads
        reader._sync_anchor()
        head = reader.store.ledger.head()
        assert reader.anchor.snapshot()["head"] == {"seq": head.seq, "event_hash": head.event_hash}
        assert reader.store.ledger.event(head.seq).kind == "LabRevoked"


def test_evidence_session_refuses_a_foreign_producer_before_its_anchor_intent(promoted_root, tmp_path):
    anchors = tmp_path / "anchors"
    entity = "numeric/CompilerConfig/" + "1" * 64
    with Refinery.open(promoted_root, anchors=anchors) as refinery:
        refinery.adopt("root", reason="Opt in to verified local cost-only refinement")
        head = refinery.store.ledger.head()
        with refinery.evidence_session() as session:
            with pytest.raises(GuardViolation, match="producer"):
                session.ledger.append(
                    "EntityDeclared",
                    {"entity_id": entity, "entity_kind": "CompilerConfig", "artifact": None, "attributes": {}},
                    command_key=entity, producer="foreign-controller/1")
        assert refinery.store.ledger.head() == head
        assert refinery.anchor.snapshot()["pending"] is None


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
