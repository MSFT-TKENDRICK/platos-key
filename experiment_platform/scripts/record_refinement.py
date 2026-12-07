"""Installed L6 composition proof over the completed same-interpreter L5 archive."""

import argparse
import hashlib
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path


EVENTS = [("add", 0, 1), ("add", 1, 2), ("query", 0, 2),
          ("remove", 1, 2), ("query", 0, 2)]
CANDIDATE_IR = "dd08589294ca95af3002c661d4be53da553a324df2b74ab727b28ec3615b7b1f"
CONTENDER_KEY = "l6-post-adoption-contender"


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


def _contender(refinery):
    """Deterministic static continuation from the exact current champion, not a search claim."""
    from cognitive_core.artifacts import ArtifactRef
    from cognitive_core.search import estimate, greedy_baseline

    basis = refinery.proposal_basis()
    champion = refinery.store.artifacts.read_json(ArtifactRef.from_dict(basis["comparator"]["ir"]))
    contender, _ = greedy_baseline(champion)
    return basis, contender, {"champion": list(estimate(champion)), "contender": list(estimate(contender)),
                              "contender_ir_identical_to_champion": contender == champion}


def _evidence_child(root, anchors):
    from cognitive_core.compiled.package import build
    from cognitive_core.compiled.schema import CONFIG
    from cognitive_core.refine.service import Refinery

    with Refinery.open(root, anchors=anchors) as refinery:
        _, contender, _ = _contender(refinery)
        begin = refinery.anchor.begin

        def pause_after_intent(intent):
            begin(intent)
            print(json.dumps({"event_id": intent["event"]["event_id"],
                              "command_key": intent["event"]["command_key"],
                              "kind": intent["event"].get("kind")}, sort_keys=True), flush=True)
            sys.stdin.read(1)

        refinery.anchor.begin = pause_after_intent
        with refinery.evidence_session() as session:
            build(session, contender, CONFIG, key=CONTENDER_KEY, regime="supplied-coreir")


def _kill_tree(process):
    """Kill the owned child and its descendants; Popen reaps its own child so returncode stays real.

    A Windows venv launcher runs the real interpreter as a descendant whose stdout EOF can arrive
    before its SQLite/WAL handles are released, so every descendant is waited to full exit here.
    """
    import psutil

    root = psutil.Process(process.pid)
    descendants = root.children(recursive=True)
    for item in (root, *descendants):
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    # psutil waiting on the direct child would waitpid-reap it on POSIX and make Popen report 0.
    _, alive = psutil.wait_procs(descendants, timeout=30)
    if alive:
        raise RuntimeError("owned child descendants survived the kill: %r" % [item.pid for item in alive])
    return [root.pid, *(item.pid for item in descendants)]


def _anchor_view(anchors, store_id, location):
    from cognitive_core.refine.anchor import AuthorityAnchor

    path = Path(anchors) / (store_id + ".anchor.sqlite3")
    identity = AuthorityAnchor.read_identity(path)
    return identity, AuthorityAnchor(path, identity, location).snapshot()


def _anchor_parity(refinery):
    head = refinery.store.ledger.head()
    current = refinery.anchor.snapshot()
    if current["pending"] is not None or current["head"] != {"seq": head.seq, "event_hash": head.event_hash}:
        raise RuntimeError("external authority anchor is not at exact parity with the ledger head")
    return current["head"]


def _post_adoption_continuation(root, anchors, store_id, promoted, transcript):
    """Fresh post-adoption build/measure/proof/proposal on the live restored lineage."""
    from cognitive_core import canonical
    from cognitive_core.artifacts import ArtifactRef
    from cognitive_core.compiled.package import build, measure
    from cognitive_core.compiled.schema import CONFIG
    from cognitive_core.errors import GuardViolation
    from cognitive_core.proposers.development import development_proposal
    from cognitive_core.refine.service import Refinery

    with Refinery.open(root, anchors=anchors) as refinery:
        before = _anchor_parity(refinery)
        state = refinery.inspect()
        consumed = len(refinery.store.ledger.subjects("refine/consumed/"))
        confirmation = refinery.lab.record("state").data["confirmation_run"]

    child_args = [sys.executable, str(Path(__file__).resolve()), "--evidence-child",
                  "--root", str(root), "--anchors", str(anchors)]
    process = subprocess.Popen(
        child_args, env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COGNITIVE_CORE_STORE")},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
    try:
        raw = lines.get(timeout=600)
        if not raw:
            raise RuntimeError("evidence child exited before its write-ahead intent: " + process.stderr.read())
        intent = json.loads(raw)
        _, pending_view = _anchor_view(anchors, store_id, root)
        pending = pending_view["pending"]
        if (pending is None or pending["event"]["event_id"] != intent["event_id"]
                or pending["event"]["command_key"] != intent["command_key"]
                or pending["previous"] != before):
            raise RuntimeError("evidence child did not stop after the exact durable anchor intent")
        killed = _kill_tree(process)
        stdout, stderr = process.communicate(timeout=30)
        transcript.append({"command": child_args, "intent": intent, "pending": pending,
                           "killed_pids": killed, "returncode": process.returncode,
                           "stdout": raw + stdout, "stderr": stderr,
                           "killed_after_anchor_intent_before_ledger_commit": True})
        if process.returncode == 0:
            raise RuntimeError("evidence child unexpectedly completed instead of being killed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)

    with Refinery.open(root, anchors=anchors) as refinery:
        replayed = refinery.store.ledger.event_by_id(intent["event_id"])
        keys = [event.command_key for event in refinery.store.ledger.events()]
        if (replayed is None or replayed.command_key != intent["command_key"]
                or keys.count(intent["command_key"]) != 1 or refinery.store.ledger.head().seq != before["seq"] + 1):
            raise RuntimeError("killed evidence intent was not replayed exactly once on reopen")
        recovered = _anchor_parity(refinery)
    with Refinery.open(root, anchors=anchors) as refinery:
        if _anchor_parity(refinery) != recovered:
            raise RuntimeError("second reopen changed the recovered evidence lineage")
        basis, contender, estimates = _contender(refinery)
        if basis["comparator"]["ir"]["digest"] != CANDIDATE_IR or basis["root_ir"] != state["root_ir"]:
            raise RuntimeError("controller basis is not the original root and exact promoted comparator")
        with refinery.evidence_session() as session:
            package = build(session, contender, CONFIG, key=CONTENDER_KEY, regime="supplied-coreir")
        with refinery.evidence_session() as session:
            receipt = measure(session, package, partition="development", key=CONTENDER_KEY)
        measured = _anchor_parity(refinery)

    with Refinery.open(root, anchors=anchors) as refinery:
        if _anchor_parity(refinery) != measured:
            raise RuntimeError("reopen changed the anchored post-adoption evidence")
        with refinery.evidence_session() as session:
            if (build(session, contender, CONFIG, key=CONTENDER_KEY, regime="supplied-coreir") != package
                    or measure(session, package, partition="development", key=CONTENDER_KEY) != receipt):
                raise RuntimeError("post-adoption build/measure replay was not idempotent")
        if _anchor_parity(refinery) != measured:
            raise RuntimeError("idempotent build/measure replay appended new evidence")
        receipt_doc = refinery.store.artifacts.read_json(receipt, schema="binding.receipt/1")
        run = refinery.store.plane.run(receipt_doc["run_id"])
        proposing = refinery.store.ledger.event(run.created_seq)
        if (run.state != "completed" or proposing.command_key
                != "binding:v1:development:" + canonical.digest(CONTENDER_KEY)):
            raise RuntimeError("post-adoption development run is not the exact frozen occurrence")
        campaign = refinery.store.artifacts.put_json({
            "schema": "refine.l6-continuation/1", "generator": "cognitive_core.search.greedy_baseline",
            "start": basis["comparator"], "estimates": estimates, "occurrence": CONTENDER_KEY,
        }, schema="refine.l6-continuation/1")
        proposal = development_proposal(
            refinery.store, basis, package=package, receipt=receipt, campaign=campaign,
            provenance={"campaign_id": "l6-post-adoption-static-continuation",
                        "producer": "scripts/record_refinement.py"})
        try:
            refinery.import_proposal(proposal)
        except GuardViolation as exc:
            rejection = str(exc)
        else:
            raise RuntimeError("static continuation unexpectedly improved the champion; review before promoting")
        if "strictly improve" not in rejection or _anchor_parity(refinery) != measured:
            raise RuntimeError("plateaued contender was not refused only by the strict objective")
        executed = refinery.execute(EVENTS)
        after = refinery.inspect()
        if (executed["outputs"] != promoted["outputs"] or executed["package"] != promoted["package"]
                or after["cycles"] != state["cycles"] or after["generation"] != state["generation"]
                or after["comparator"] != state["comparator"]
                or len(refinery.store.ledger.subjects("refine/consumed/")) != consumed
                or refinery.lab.record("state").data["confirmation_run"] != confirmation):
            raise RuntimeError("post-adoption evidence changed the executable authority or consumed looks")
    return {
        "basis": basis, "estimates": estimates, "package": package.to_dict(), "receipt": receipt.to_dict(),
        "run_id": run.run_id, "run_state": run.state, "proposal_event_key": proposing.command_key,
        "proposal": proposal.to_dict(), "campaign": campaign.to_dict(), "outcome": "plateau",
        "rejection": rejection, "anchor_before": before, "anchor_after_replay": recovered,
        "anchor_after_measure": measured, "killed_evidence_intent": intent,
        "execution_after": executed, "cycles": after["cycles"], "generation": after["generation"],
        "campaigns_consumed": consumed, "confirmation_run": confirmation,
        "claim": "fresh frozen evidence path operates after adoption; the deterministic static "
                 "continuation is a fixed point and is honestly refused, not a new search result",
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment():
    import importlib.metadata

    import cognitive_core

    package = Path(cognitive_core.__file__).resolve().parent
    return {
        "python": sys.version, "implementation": platform.python_implementation(),
        "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(),
        "source_commit": os.environ.get("GITHUB_SHA"), "ci_run": os.environ.get("GITHUB_RUN_ID"),
        "installed_package": str(package),
        "installed_files": {path.relative_to(package).as_posix(): _sha256(path)
                            for path in sorted(package.rglob("*.py"))},
        "distributions": sorted(f"{item.metadata['Name']}=={item.version}"
                                for item in importlib.metadata.distributions()),
    }


def _write_raw_archive(path, *, snapshot, anchor, proof, transcript):
    """Retrievable evidence copy. The anchor is an inspection-only export, never a live authority."""
    from cognitive_core import canonical
    from cognitive_core.refine.backup import _read_manifest

    members = {"l6-installed-proof.json": proof, "transcript.json": canonical.encode(transcript),
               "environment.json": canonical.encode(_environment()),
               "anchor-inspection.json": canonical.encode(anchor)}
    files = {name: data for name, data in members.items()}
    for item in sorted(Path(snapshot).rglob("*")):
        if item.is_file():
            files["snapshot/" + item.relative_to(snapshot).as_posix()] = item.read_bytes()
    manifest = {
        "schema": "refine.raw-evidence/1",
        "authority": ("evidence copy only: the snapshot is the verified current backup at capture time and the "
                      "anchor is a JSON export; active restore requires the independently retained live anchor "
                      "and origin, so this archive cannot reset budgets, looks, releases or revocations"),
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "length": len(data)}
                  for name, data in sorted(files.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data)
        archive.writestr(zipfile.ZipInfo("manifest.json", (1980, 1, 1, 0, 0, 0)), canonical.encode(manifest))
    check = Path(tempfile.mkdtemp(prefix="l6-raw-check-"))
    try:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(check)
            stored = canonical.decode_canonical(archive.read("manifest.json"))
        observed = {item.relative_to(check).as_posix(): {"sha256": _sha256(item), "length": item.stat().st_size}
                    for item in check.rglob("*") if item.is_file() and item.name != "manifest.json"}
        if stored != manifest or observed != manifest["files"]:
            raise RuntimeError("raw L6 archive contents differ from their manifest")
        _read_manifest(check / "snapshot")
        subprocess.run(["git", "bundle", "list-heads", str(check / "snapshot" / "history.bundle")],
                       check=True, capture_output=True)
    finally:
        shutil.rmtree(check)
    return {"path": str(path), "sha256": _sha256(path), "manifest_sha256": canonical.digest(manifest),
            "members": len(files) + 1}


def _run(root, anchors, archive, work, output, raw_archive):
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
        killed = _kill_tree(process)
        stdout, stderr = process.communicate(timeout=30)
        transcript.append({"command": child_args, "intent": intent, "returncode": process.returncode,
                           "killed_pids": killed, "stdout": raw + stdout, "stderr": stderr,
                           "killed_after_git_before_completion": True})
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
        store_id = report["store_id"]
    report["post_adoption_continuation"] = _post_adoption_continuation(
        restored_root, anchors, store_id, promoted, transcript)
    final_snapshot = work / "l6-final-snapshot"
    with Refinery.open(restored_root, anchors=anchors) as refinery:
        final_backup = backup(refinery, final_snapshot)
        identity, anchor_state = _anchor_view(anchors, store_id, restored_root)
        if anchor_state["head"] != final_backup["head"] or anchor_state["pending"] is not None:
            raise RuntimeError("final snapshot is not current with the live authority anchor")
    report["final_snapshot"] = final_backup
    proof = canonical.encode(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(proof)
    anchor_export = {
        "schema": "refine.anchor-inspection/1", "identity": identity, "state": anchor_state,
        "live_anchor_file": Path(anchors).name + "/" + store_id + ".anchor.sqlite3",
        "authority": "inspection-only JSON export; not an AuthorityAnchor database and not continuation authority",
    }
    raw = _write_raw_archive(raw_archive, snapshot=final_snapshot, anchor=anchor_export, proof=proof,
                             transcript={"argv": sys.argv, "children": transcript})
    continuation = report["post_adoption_continuation"]
    return {"proof": str(output), "proof_sha256": _sha256(output), "raw_archive": raw,
            "lineage": report["lineage"], "root_commit": report["root_commit"], "candidate_parameters": 1682,
            "campaigns_consumed": consumed, "restored_execution_equal": True,
            "killed_after_git_before_completion": True,
            "post_adoption": {"outcome": continuation["outcome"], "run_id": continuation["run_id"],
                              "receipt": continuation["receipt"]["digest"],
                              "anchor_after_measure": continuation["anchor_after_measure"]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw-archive", type=Path)
    parser.add_argument("--request")
    parser.add_argument("--promote-child", action="store_true")
    parser.add_argument("--evidence-child", action="store_true")
    args = parser.parse_args()
    if args.promote_child:
        if not all((args.root, args.anchors, args.request)):
            parser.error("--promote-child requires --root, --anchors and --request")
        _crash_child(args.root, args.anchors, args.request)
        return
    if args.evidence_child:
        if not all((args.root, args.anchors)):
            parser.error("--evidence-child requires --root and --anchors")
        _evidence_child(args.root, args.anchors)
        return
    if not all((args.root, args.anchors, args.archive, args.work, args.output, args.raw_archive)):
        parser.error("proof mode requires --root, --anchors, --archive, --work, --output and --raw-archive")
    print(json.dumps(_run(args.root, args.anchors, args.archive, args.work, args.output, args.raw_archive),
                     sort_keys=True))


if __name__ == "__main__":
    main()
