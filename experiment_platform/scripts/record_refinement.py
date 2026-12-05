"""Installed L6 composition proof over the completed same-interpreter L5 archive."""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path


EVENTS = [("add", 0, 1), ("add", 1, 2), ("query", 0, 2),
          ("remove", 1, 2), ("query", 0, 2)]


def _installed():
    import cognitive_core

    location = Path(cognitive_core.__file__).resolve()
    if "site-packages" not in location.parts:
        raise RuntimeError("L6 proof requires a non-editable installed wheel")
    return location


def _crash_child(root, anchors, request):
    from cognitive_core.refine.service import Refinery

    with Refinery.open(root, anchors=anchors) as refinery:
        def pause(intent):
            print(json.dumps(intent, sort_keys=True), flush=True)
            sys.stdin.read(1)

        refinery.promote(request, after_git=pause)


def _run(root, anchors, archive, work, output):
    import psutil
    from cognitive_core import canonical
    from cognitive_core.artifacts import ArtifactRef
    from cognitive_core.broker.service import Lab
    from cognitive_core.errors import GuardViolation
    from cognitive_core.refine.backup import backup, restore
    from cognitive_core.refine.service import Refinery
    from cognitive_core.proposers.l5_journal import import_l5_archive

    _installed()
    baseline = canonical.decode_canonical((work / "baseline.json").read_bytes())
    if Path(baseline["lab"]).resolve() != Path(root).resolve():
        raise RuntimeError("L6 root differs from the exact baseline recorded by this L5 run")
    work.mkdir(parents=True, exist_ok=True)
    child_args = [sys.executable, str(Path(__file__).resolve()), "--promote-child",
                  "--root", str(root), "--anchors", str(anchors), "--request", "l5-best"]
    transcript = []
    with Lab.open(root) as lab:
        if lab.inspect() != baseline["state"]:
            raise RuntimeError("restored v1 root state differs from the completed L5 baseline")
        root_request = lab.record("promotion", baseline["state"]["active"]).data["request"]
        before = lab.execute(EVENTS)
    if before["outputs"] != baseline["before"]["outputs"]:
        raise RuntimeError("restored original root stream differs from the completed L5 baseline")
    with Refinery.open(root, anchors=anchors) as refinery:
        adopted = refinery.adopt(
            root_request, reason="Explicit local authorization for cost-only equivalent refinement")
        adopted_root = refinery.execute(EVENTS)
        if (adopted_root["outputs"] != before["outputs"]
                or adopted_root["package"] != before["package"]):
            raise RuntimeError("authorized v2 serving changed the historical v1 root behavior")

        state = refinery.record("state").data
        raw_proposal = import_l5_archive(
            refinery.store, archive,
            root_package=ArtifactRef.from_dict(state["root_package"]),
            root_ir=ArtifactRef.from_dict(state["root_ir"]),
            comparator=state["comparator"],
            lineage=state["lineage"],
        )
        proposal = raw_proposal["document"]
        root_evidence = refinery.store.artifacts.read_json(
            ArtifactRef.from_dict(state["root"]), schema="lab.evidence/1")

        def reject_forgery(label, forged):
            reference = refinery.store.artifacts.put_json(forged, schema="refine.proposal/1")
            try:
                refinery.import_proposal(reference)
            except GuardViolation as exc:
                return str(exc)
            raise RuntimeError("forged " + label + " unexpectedly passed proposal validation")

        false_proof = refinery.store.artifacts.read_json(ArtifactRef.from_dict(proposal["proof"]))
        false_proof["equivalent"] = False
        forged_proof = {**proposal, "proof": refinery.store.artifacts.put_json(
            false_proof, schema="campaign.equivalence/1").to_dict()}
        controls = {
            "forged_proof": reject_forgery("proof", forged_proof),
            "forged_package": reject_forgery(
                "package", {**proposal, "package": state["root_package"]}),
            "forged_receipt": reject_forgery(
                "receipt", {**proposal, "receipt": root_evidence["receipt"]}),
            "forged_comparator": reject_forgery(
                "comparator", {**proposal, "comparator": {
                    "release": "forged-release", "ir": proposal["comparator"]["ir"]}}),
        }
        imported = refinery.import_l5_archive(archive)
        if (imported["package"]["digest"] !=
                "6913a8368147ef0f2a4417b105dbe0b7a965d6299443b42859cdb6c280fb12cb"
                or imported["objective"] != [1682, 575, 1107] or not imported["static_baseline_tie"]):
            raise RuntimeError("installed L5 journal did not select the pinned best package and static tie")
        candidate = refinery.create_candidate("l5-best", ArtifactRef.from_dict(imported["proposal"]))
        integration = refinery.prepare("l5-best", "l5-best")
        evidence = refinery.make_evidence("l5-best")
        authorization = refinery.authorize(
            "l5-best", reason="Authorize the independently checked L5 best as a cost-only refinement")
        if (integration["base"] != adopted["root_commit"]
                or refinery.record("evidence", "l5-best").state != "ready"
                or refinery.record("authorization", "l5-best").state != "ready"):
            raise RuntimeError("L6 candidate was not integrated, independently evidenced and authorized")

    process = subprocess.Popen(
        child_args, cwd=work, env={k: v for k, v in os.environ.items()
                                   if k not in ("PYTHONPATH", "COGNITIVE_CORE_STORE")},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
    try:
        raw = lines.get(timeout=240)
        if not raw:
            raise RuntimeError("promotion child exited before the post-Git pause: " + process.stderr.read())
        intent = json.loads(raw)
        if not intent.get("operation"):
            raise RuntimeError("promotion child did not report its durable operation identity")
        with Refinery.open(root, anchors=anchors) as refinery:
            if (refinery.repo.resolve("refs/heads/main") != intent["commit"]
                    or refinery.repo.resolve(intent["receipt_ref"]) != intent["commit"]
                    or refinery.record("state").data["pending"] != intent["operation"]):
                raise RuntimeError("child did not stop in the exact Git-committed/ledger-pending window")
        psutil.Process(process.pid).kill()
        stdout, stderr = process.communicate(timeout=30)
        transcript.append({"command": child_args, "intent": intent, "returncode": process.returncode,
                           "stdout": raw + stdout, "stderr": stderr, "killed_after_git_before_completion": True})
        if process.returncode == 0:
            raise RuntimeError("promotion child unexpectedly completed instead of being killed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)

    with Refinery.open(root, anchors=anchors) as refinery:
        first = refinery.reconcile(intent["operation"])
        completed_head = refinery.store.ledger.head()
        second = refinery.reconcile(intent["operation"])
        completions = [event for event in refinery.store.ledger.events()
                       if event.kind == "RefineCompleted"
                       and event.payload["operation"] == intent["operation"]]
        if (first["state"] != "completed" or second["state"] != "completed"
                or len(completions) != 1 or refinery.store.ledger.head() != completed_head):
            raise RuntimeError("double reconciliation did not produce exactly one completion")
        release_id = "release-1"
        refinery.activate(release_id)
        promoted = refinery.execute(EVENTS)
        if promoted["outputs"] != before["outputs"]:
            raise RuntimeError("promoted L5 package changed the validated stream")
        refinery.create_redeploy_candidate("rollback-root", "root")
        refinery.prepare("rollback-root", "rollback-root", mode="redeploy")
        refinery.make_evidence("rollback-root")
        refinery.authorize(
            "rollback-root", reason="Authorize forward-only operational rollback to the verified root")
        rollback = refinery.promote("rollback-root")
        if rollback["state"] != "completed":
            raise RuntimeError("forward-only root redeployment did not complete")
        refinery.activate("release-2")
        rolled_back = refinery.execute(EVENTS)
        if rolled_back["outputs"] != before["outputs"] or refinery.inspect()["cycles"] != 1:
            raise RuntimeError("forward-only rollback changed root behavior or counted as a refinement cycle")
        refinery.revoke(
            ArtifactRef.from_dict(refinery.record("evidence", "rollback-root").data["evidence"]),
            reason="Revoke the non-ancestor rollback decision before re-promoting its comparator ancestor")
        if refinery.inspect()["comparator_ancestry"] != ["root", release_id]:
            raise RuntimeError("rollback changed or lost the independent comparator-authority ancestry")
        refinery.create_redeploy_candidate("repromote-best", release_id)
        refinery.prepare("repromote-best", "repromote-best", mode="redeploy")
        refinery.make_evidence("repromote-best")
        refinery.authorize(
            "repromote-best", reason="Authorize forward-only re-deployment of the verified L5 best")
        repromotion = refinery.promote("repromote-best")
        if repromotion["state"] != "completed":
            raise RuntimeError("forward-only re-promotion did not complete")
        refinery.activate("release-3")
        promoted_again = refinery.execute(EVENTS)
        if (promoted_again["outputs"] != promoted["outputs"]
                or promoted_again["package"] != promoted["package"]
                or refinery.inspect()["cycles"] != 1
                or refinery.inspect()["generation"] != 3):
            raise RuntimeError("forward-only re-promotion changed the verified package or cycle count")
        snapshot = work / "l6-current-snapshot"
        backup(refinery, snapshot)
        consumed = len(refinery.store.ledger.subjects("refine/consumed/"))
        confirmation = refinery.lab.record("state").data["confirmation_run"]
        if (consumed != 1 or confirmation != baseline["state"]["confirmation_run"]
                or refinery.inspect()["cycles"] != 1 or refinery.inspect()["generation"] != 3):
            raise RuntimeError("initial promotion changed the single imported campaign/look or release generation")
        campaign = imported["campaign"]
        final_evidence = refinery.record("evidence", "l5-best").data
        evidence_doc = refinery.store.artifacts.read_json(
            ArtifactRef.from_dict(final_evidence["evidence"]), schema="refine.evidence/2")

    restored_root = work / "l6-restored-lab"
    restored = restore(snapshot, restored_root, anchors=anchors, origin=root)
    with Refinery.open(restored_root, anchors=anchors) as refinery:
        replay = refinery.reconcile(intent["operation"])
        after = refinery.execute(EVENTS)
        state = refinery.inspect()
        if (replay["state"] != "completed" or after["outputs"] != promoted["outputs"]
                or after["package"] != promoted["package"]
                or state["cycles"] != 1 or state["generation"] != 3
                or len(refinery.store.ledger.subjects("refine/consumed/")) != consumed
                or refinery.lab.record("state").data["confirmation_run"] != confirmation):
            raise RuntimeError("active restore changed the consumed campaign, look or release result")
        report = {
            "schema": "refine.installed-proof/2", "baseline_kind": baseline["kind"],
            "lineage": state["lineage"], "repo_id": refinery.repo.identity["repo_id"],
            "store_id": refinery.store.manifest["store_id"], "root_commit": state["root_commit"],
            "root_ir": state["root_ir"], "root_package": state["root_package"],
            "candidate": candidate, "integration": integration, "evidence": evidence_doc,
            "authorization": authorization, "intent": intent, "release": release_id,
            "forward_only_rollback": {
                "release": "release-2", "operation": rollback["operation"],
                "root_outputs_preserved": rolled_back["outputs"] == before["outputs"],
                "counted_as_refinement_cycle": False,
                "non_ancestor_evidence_revoked": True,
                "comparator_ancestor_remained_redeployable": True,
            },
            "forward_only_repromotion": {
                "release": "release-3", "operation": repromotion["operation"],
                "package_unchanged": promoted_again["package"] == promoted["package"],
                "counted_as_refinement_cycle": False,
            },
            "git_crash_recovery": {
                "child_pid": process.pid, "killed_after_git_before_completion": True,
                "completion_count": len(completions), "reconcile_twice_no_new_event": True,
            },
            "restore": {"snapshot": str(snapshot), "root_removed": not Path(root).exists(),
                        "restored_root": restored, "active": True, "replay_completed": True},
            "consumption": {"campaign_count": consumed, "campaign_id": imported["campaign_id"],
                            "confirmation_run": confirmation,
                            "no_new_confirmation": True, "campaign": campaign},
            "forgery_controls": controls,
            "streams": {"root": before, "promoted": promoted, "rolled_back": rolled_back,
                        "repromoted": promoted_again, "restored_replay": after},
            "claim_boundary": {
                "parameter_reduction": "1825 to 1682 (7.84%)",
                "static_baseline": "ties ordinary static greedy optimization",
                "equivalence": "complete on the declared framed binary-state/input domain",
                "search_superiority": False, "complete_cost_advantage": False,
                "general_purpose_llm_compression": False,
            },
            "transcript": transcript,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(canonical.encode(report))
    return {"proof": str(output), "lineage": report["lineage"],
            "root_commit": report["root_commit"], "candidate_parameters": 1682,
            "campaigns_consumed": consumed, "restored_execution_equal": True,
            "killed_after_git_before_completion": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--request")
    parser.add_argument("--promote-child", action="store_true")
    args = parser.parse_args()
    if args.promote_child:
        if not all((args.root, args.anchors, args.request)):
            parser.error("--promote-child requires --root, --anchors and --request")
        _crash_child(args.root, args.anchors, args.request)
        return
    if not all((args.root, args.anchors, args.archive, args.work, args.output)):
        parser.error("proof mode requires --root, --anchors, --archive, --work and --output")
    print(json.dumps(_run(args.root, args.anchors, args.archive, args.work, args.output),
                     sort_keys=True))


if __name__ == "__main__":
    main()
