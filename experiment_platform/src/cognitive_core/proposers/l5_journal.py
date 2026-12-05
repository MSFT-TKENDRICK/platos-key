"""Read-only validator/importer for a finished L5 campaign archive.

This producer is deliberately outside the trusted loader closure. It imports evidence;
it never grants promotion authority and never opens or resumes a Campaign.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .. import canonical
from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH
from ..binding.protocol import environment as binding_environment
from ..errors import CanonicalError, GuardViolation
from ..graph import LEVER_SCHEMA, NULL_LEVER_DOCUMENT, NULL_LEVER_ID
from ..compiled.package import _environment, _verify
from ..refine.contract import OBJECTIVE, ROOT_ENVELOPE, objective, validate_proposal

_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_JOURNAL_EVENTS = 10000


def _read_archive(path):
    path = Path(path).resolve(strict=True)
    if path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise GuardViolation("L5 archive exceeds the bounded import size")
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise GuardViolation("L5 archive contains duplicate paths")
            for name in names:
                parts = Path(name).parts
                if Path(name).is_absolute() or any(part in ("..", "") for part in parts):
                    raise GuardViolation("L5 archive contains an unsafe path")
                info = archive.getinfo(name)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise GuardViolation("L5 archive contains a symlink")
                if info.file_size > _MAX_ARCHIVE_BYTES:
                    raise GuardViolation("L5 archive member exceeds the bounded import size")
            required = {"index.json", "campaign/campaign.sqlite3"}
            if not required <= set(names):
                raise GuardViolation("L5 archive is missing the installed index or campaign journal")
            index_bytes = archive.read("index.json")
            journal_bytes = archive.read("campaign/campaign.sqlite3")
    except (BadZipFile, KeyError, OSError) as exc:
        raise GuardViolation(f"cannot read the L5 installed archive: {exc}") from exc
    index = canonical.decode_canonical(index_bytes)
    if type(index) is not dict or index.get("schema") != "campaign.installed-proof/1":
        raise GuardViolation("unsupported L5 installed archive index")
    return journal_bytes, index, canonical.sha256_hex(index_bytes)


def read_finished_journal(journal_bytes, index):
    if type(journal_bytes) is not bytes or len(journal_bytes) > _MAX_ARCHIVE_BYTES:
        raise GuardViolation("campaign journal has an unsupported byte size")
    conn = sqlite3.connect(":memory:")
    try:
        conn.deserialize(journal_bytes)
        conn.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != {"events", "latest"}:
            raise GuardViolation("L5 journal does not have the frozen two-table format")
        latest_rows = conn.execute("SELECT id,seq,hash,state FROM latest").fetchall()
        if len(latest_rows) != 1:
            raise GuardViolation("L5 journal must contain exactly one lineage")
        identity, last_seq, last_hash, raw_state = latest_rows[0]
        if type(identity) is not str or len(identity) != 32:
            raise GuardViolation("L5 campaign identity is malformed")
        state = canonical.decode_canonical(bytes(raw_state))
        if canonical.encode(state) != bytes(raw_state):
            raise GuardViolation("L5 campaign checkpoint is not canonical")
        if type(state) is not dict:
            raise GuardViolation("L5 campaign checkpoint state is malformed")
        required = {"spec", "lab", "checkpoint_path", "store", "allocation", "order", "cursor", "arms",
                    "queue", "units", "active", "finished", "stop", "charges", "preflight_cost",
                    "controller_cpu_us"}
        if set(state) != required:
            raise GuardViolation("L5 campaign state has unsupported fields")
        if (state["finished"] is not True or state["active"] is not None or state["queue"]
                or state["stop"] is not None or state["cursor"] != len(state["order"])):
            raise GuardViolation("L5 campaign is not a completed, drained search")
        rows = conn.execute("SELECT seq,bytes,hash FROM events ORDER BY seq").fetchall()
        if not rows or len(rows) > _MAX_JOURNAL_EVENTS or len(rows) != last_seq:
            raise GuardViolation("L5 campaign event count differs from its final checkpoint")
        previous = "0" * 64
        last_event = None
        for expected_seq, (seq, raw, digest) in enumerate(rows, start=1):
            body = bytes(raw)
            try:
                event = canonical.decode_canonical(body)
            except CanonicalError as exc:
                raise GuardViolation(f"L5 campaign journal chain is invalid at sequence {expected_seq}") from exc
            if (seq != expected_seq or canonical.sha256_hex(body) != digest
                    or type(event) is not dict or set(event) != {"seq", "previous", "state_sha256", "event"}
                    or event["seq"] != seq or event["previous"] != previous
                    or type(event["state_sha256"]) is not str or len(event["state_sha256"]) != 64
                    or type(event["event"]) is not dict or type(event["event"].get("kind")) is not str):
                raise GuardViolation(f"L5 campaign journal chain is invalid at sequence {expected_seq}")
            previous, last_event = digest, event
        if (previous != last_hash or last_event["state_sha256"] != canonical.digest(state)
                or last_event["event"]["kind"] != "Frontier"):
            raise GuardViolation("L5 campaign checkpoint is not the final state of its journal")
        campaign = index.get("campaign")
        if (type(campaign) is not dict or set(campaign) != {"campaign", "checkpoint", "state"}
                or campaign["campaign"] != identity or campaign["state"] != state
                or campaign["checkpoint"] != {"seq": last_seq, "hash": last_hash}):
            raise GuardViolation("L5 installed index differs from the finished journal")
        return {"identity": identity, "seq": last_seq, "hash": last_hash, "state": state,
                "event_count": len(rows)}
    except sqlite3.DatabaseError as exc:
        raise GuardViolation(f"L5 campaign journal is not a readable SQLite database: {exc}") from exc
    finally:
        conn.close()


def select_nominee(state, root_metrics):
    root = objective(root_metrics)
    arms = state["arms"]
    if type(arms) is not dict or "static" not in arms:
        raise GuardViolation("L5 journal is missing its declared static comparison")
    nominees = []
    for arm_id, arm in arms.items():
        if arm_id == "static":
            continue
        if type(arm_id) is not str or not arm_id.isdigit() or type(arm) is not dict:
            raise GuardViolation("L5 arm identity or state is malformed")
        incumbent = arm.get("incumbent")
        if type(incumbent) is not dict or set(incumbent) != {"candidate", "ir", "objective", "package"}:
            raise GuardViolation("L5 arm has no exact terminal incumbent")
        if (type(incumbent["objective"]) is not list or len(incumbent["objective"]) != len(OBJECTIVE)
                or any(type(value) is not int or value < 0 for value in incumbent["objective"])):
            raise GuardViolation("L5 incumbent objective is malformed")
        metrics = tuple(incumbent["objective"])
        if metrics == root and incumbent["candidate"] == "baseline":
            continue
        if metrics >= root:
            raise GuardViolation("L5 final non-baseline incumbent violates the strict root objective")
        candidate = arm.get("archive", {}).get(incumbent["ir"]["digest"])
        if (type(candidate) is not dict or candidate.get("id") != incumbent["candidate"]
                or candidate.get("status") != "verified" or candidate.get("ir") != incumbent["ir"]
                or candidate.get("package") != incumbent["package"]):
            raise GuardViolation("L5 incumbent is not a completed, persisted verified archive candidate")
        metrics = objective(candidate["report"])
        if list(metrics) != incumbent["objective"]:
            raise GuardViolation("L5 incumbent objective differs from its certified report")
        if (candidate["report"]["layers"] > ROOT_ENVELOPE["max_layers"]
                or type(candidate.get("ir_stages")) is not int
                or candidate["ir_stages"] > ROOT_ENVELOPE["max_stages"]):
            raise GuardViolation("L5 candidate exceeds the original root envelope")
        nominees.append((metrics, int(arm_id), candidate))
    if not nominees:
        raise GuardViolation("finished L5 journal has no candidate strictly below the root objective")
    nominees.sort(key=lambda item: (item[0], item[1], item[2]["id"]))
    best = nominees[0]
    static = arms["static"].get("incumbent")
    ties_static = type(static) is dict and static.get("objective") == list(best[0])
    return {"arm": str(best[1]), "candidate": best[2], "objective": list(best[0]),
            "ties_static": ties_static, "strictly_better_than_root": True}


def _source_identity():
    package = Path(__file__).parent.parent
    paths = [*sorted((package / "campaign").glob("*.py")), *sorted((package / "levers").glob("*.py")),
             package / "equiv.py", package / "search.py"]
    return {path.relative_to(package).as_posix(): canonical.sha256_hex(path.read_bytes()) for path in paths}


def _expected_baseline_state(baseline_state, lineage):
    if lineage is None:
        return baseline_state
    if type(lineage) is not str or not lineage or type(baseline_state) is not dict \
            or type(baseline_state.get("version")) is not int:
        raise GuardViolation("adopted refinement baseline identity or version is malformed")
    return {
        **baseline_state,
        "pending": "refine/v2/" + lineage,
        "version": baseline_state["version"] + 1,
    }


def import_l5_archive(store, archive_path, *, root_package, root_ir, comparator, lineage=None):
    journal_bytes, index, index_sha256 = _read_archive(archive_path)
    journal = read_finished_journal(journal_bytes, index)
    baseline = index.get("baseline")
    if (type(baseline) is not dict or baseline.get("kind") != "restored-confirmed-L4"
            or baseline.get("package") != root_package.to_dict()):
        raise GuardViolation("L5 archive did not continue the exact restored, confirmed L4 root")
    if baseline.get("state") is None or baseline.get("environment") is None:
        raise GuardViolation("L5 baseline omits the original root state or environment identity")
    spec_ref = ArtifactRef.from_dict(journal["state"]["spec"])
    spec = store.artifacts.read_json(spec_ref, schema="campaign.spec/1")
    if (spec.get("baseline") != root_package.to_dict() or spec.get("reference") != root_ir.to_dict()
            or spec.get("environment") != baseline["environment"]
            or spec.get("implementation") != _source_identity()
            or spec.get("static_baseline") != "greedy-fusion-sharing-fixed-point"):
        raise GuardViolation("L5 campaign specification differs from its exact root, runtime or frozen source")
    if _environment(store).to_dict() != spec["environment"]:
        raise GuardViolation("L5 source environment differs; historical identity will not be patched")
    from ..broker.service import Lab

    lab = Lab(store.root.parent, store)
    expected_state = _expected_baseline_state(baseline["state"], lineage)
    if lab.inspect() != expected_state:
        raise GuardViolation("restored L4 repository/store state differs from the exact L5 campaign baseline")
    root_doc, _, _ = _verify(store, root_package)
    root_report = store.artifacts.read_json(ArtifactRef.from_dict(root_doc["certificate"]))
    if root_doc["ir"] != root_ir.to_dict():
        raise GuardViolation("L5 reference is not the root package's saved IR")
    selected = select_nominee(journal["state"], root_report)
    candidate = selected["candidate"]
    package = ArtifactRef.from_dict(candidate["package"])
    manifest, candidate_ir, _ = _verify(store, package)
    if (manifest["ir"] != candidate["ir"] or candidate["report"] !=
            store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))):
        raise GuardViolation("L5 nominee package, IR and saved certificate do not correspond")
    report = store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))
    if objective(report) != tuple(selected["objective"]):
        raise GuardViolation("L5 nominee objective does not derive from its numeric package")
    proof_ref = ArtifactRef.from_dict(candidate["proof"])
    proof = store.artifacts.read_json(proof_ref)
    if (proof.get("equivalent") is not True or proof.get("reference") != root_ir.to_dict()
            or proof.get("candidate") != candidate["ir"]):
        raise GuardViolation("L5 proposal proof is not bound to the exact root and selected candidate")
    receipt_ref = ArtifactRef.from_dict(candidate["receipt"])
    receipt = store.artifacts.read_json(receipt_ref, schema="binding.receipt/1")
    if (receipt.get("pass") is not True or receipt.get("partition") != "development"
            or receipt.get("mode") != "trusted-runner" or receipt.get("bindings", {}).get("package") != package.to_dict()):
        raise GuardViolation("L5 nominee has no passing package-bound development receipt")
    run_id = receipt["run_id"]
    run = store.plane.run(run_id)
    attempts = store.plane.attempts(run_id)
    if run.spec.schema != "binding.run/1" or run.epoch_id != EPOCH or run.attempts != 1 or run.state != "completed" \
            or len(attempts) != 1:
        raise GuardViolation("L5 receipt is not a completed single-attempt binding-v1 development run")
    attempt, = attempts
    run_spec = store.artifacts.read_json(run.spec, schema="binding.run/1")
    expected_run = store.plane.run_id_for(
        "binding:v1:development:" + canonical.digest(run_spec["occurrence"]))
    proposal_event = store.ledger.event(store.ledger.subject("run/" + run_id).created_seq)
    if (run_id != expected_run or proposal_event.command_key !=
            "binding:v1:development:" + canonical.digest(run_spec["occurrence"])
            or receipt.get("attempt") != attempt.attempt_id or attempt.result != receipt_ref
            or attempt.outcome != "completed" or receipt["bindings"] != run_spec["bindings"]
            or run_spec.get("partition") != "development" or run_spec.get("mode") != "trusted-runner"):
        raise GuardViolation("L5 attempt/receipt/run proposal bindings do not replay exactly")
    bindings = receipt["bindings"]
    if (bindings["epoch"] != store.plane.epoch(EPOCH).artifact.to_dict()
            or bindings["evaluator"] != store.plane.epoch(EPOCH).components["evaluator"].to_dict()):
        raise GuardViolation("L5 development receipt uses a different evaluator epoch")
    lever_entity = store.ledger.entity(NULL_LEVER_ID)
    if lever_entity is None or bindings["lever_snapshot"] != lever_entity.data["artifact"]:
        raise GuardViolation("L5 receipt does not bind the persisted NullLeverSnapshot")
    lever_ref = ArtifactRef.from_dict(lever_entity.data["artifact"])
    if store.artifacts.read_json(lever_ref, schema=LEVER_SCHEMA) != NULL_LEVER_DOCUMENT:
        raise GuardViolation("L5 NullLeverSnapshot bytes differ from the frozen null treatment")
    if bindings["environment"] != binding_environment(store).to_dict():
        raise GuardViolation("L5 development receipt environment does not match the installed runner")
    adapter = store.artifacts.read_json(ArtifactRef.from_dict(bindings["source"]))
    if (adapter.get("driver") != manifest["compiler"] or adapter.get("runner") != manifest["runner"]
            or adapter.get("engines") != ["vector", "scalar"] or adapter.get("environment") is None):
        raise GuardViolation("L5 development runner/driver provenance differs from the compiled package")
    source_ref = ArtifactRef.from_dict(manifest["compiler"])
    config_ref = ArtifactRef.from_dict(manifest["config"])
    weights_ref = ArtifactRef.from_dict(manifest["weights"])
    ir_ref = ArtifactRef.from_dict(manifest["ir"])
    certificate_ref = ArtifactRef.from_dict(manifest["certificate"])
    journal_ref = store.artifacts.put(
        journal_bytes, "application/vnd.cognitive-core.campaign-journal+sqlite3",
        "refine.l5-journal/1")
    attempt_doc = {
        "schema": "refine.proposal-attempt/1", "run_id": run_id, "attempt_id": attempt.attempt_id,
        "occurrence": run_spec["occurrence"], "spec": run.spec.to_dict(), "receipt": receipt_ref.to_dict(),
        "outcome": attempt.outcome, "partition": "development", "mode": "trusted-runner",
        "bindings": bindings, "proposal_event": proposal_event.event_id,
    }
    attempt_ref = store.artifacts.put_json(attempt_doc, schema="refine.proposal-attempt/1")
    provenance = {
        "schema": "refine.provenance/1", "campaign_id": journal["identity"],
        "journal": journal_ref.to_dict(), "journal_seq": journal["seq"], "journal_hash": journal["hash"],
        "index_sha256": index_sha256, "campaign_spec": spec_ref.to_dict(), "arm": selected["arm"],
        "candidate_id": candidate["id"], "objective": selected["objective"],
        "static_baseline_tie": selected["ties_static"], "censored_units": journal["state"]["charges"]["censored_units"],
        "unknown_cpu_units": journal["state"]["charges"]["unknown_cpu_units"],
        "claim": "structural cost result only; no search-superiority, complete-cost, or new-task claim",
    }
    provenance_ref = store.artifacts.put_json(provenance, schema="refine.provenance/1")
    proposal = {
        "schema": "refine.proposal/1", "root_ir": root_ir.to_dict(),
        "comparator": {"release": comparator, "ir": root_ir.to_dict()},
        "package": package.to_dict(), "proof": proof_ref.to_dict(), "campaign": journal_ref.to_dict(),
        "source": source_ref.to_dict(), "config": config_ref.to_dict(),
        "attempt": attempt_ref.to_dict(), "provenance": provenance_ref.to_dict(),
        "receipt": receipt_ref.to_dict(),
        "outputs": [ir_ref.to_dict(), weights_ref.to_dict(), certificate_ref.to_dict()],
    }
    validate_proposal(proposal)
    proposal_ref = store.artifacts.put_json(proposal, schema="refine.proposal/1")
    return {"proposal": proposal_ref, "document": proposal, "selected": selected,
            "report": report, "receipt": receipt_ref, "journal": journal_ref,
            "attempt": attempt_ref, "provenance": provenance_ref,
            "package": package, "proof": proof_ref, "candidate_ir": ArtifactRef.from_dict(candidate["ir"])}
