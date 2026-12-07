"""Local v2 refinement authority over a historically verified v1 root."""

from __future__ import annotations

import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH
from ..broker.service import Lab
from ..errors import GuardViolation
from ..broker.git import closure
from ..compiled.package import _sources
from ..store import ExperimentStore
from .anchor import AuthorityAnchor
from .contract import (
    OBJECTIVE, POLICY, PROPOSAL_SCHEMA, ROOT_ENVELOPE, ROOT_IR_SHA256,
    objective, require_improvement, validate_proposal, validate_within_root_envelope,
)
from .events import STATE, live, refs as event_refs, sid
from .evidence import EVIDENCE_KINDS, AnchoredLedger, admit_evidence, settle_intent
from .registry import refine_registry

_EMITTED_KINDS = frozenset({
    "RefineAdopted", "RefineProposed", "RefineCandidate", "RefineRedeployCandidate", "RefineIntegration",
    "RefineEvidence", "RefineAuthorized", "RefineIntent", "RefineCompleted", "RefineAbandoned",
    "RefineActivated", "LabRevoked",
})
# Frozen v1 candidate bookkeeping that may follow adoption without its own anchor intent.
_LEGACY_KINDS = frozenset({"LabCandidateRequested", "LabCandidateCommitted"})
_SYNC_ATTEMPTS = 100


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _policy_document() -> dict:
    return {**POLICY, "objective": list(OBJECTIVE), "root_envelope": dict(ROOT_ENVELOPE)}


def _anchor_identity(store, repo, *, lineage, policy, root_commit) -> dict:
    return {"schema": "refine.anchor-identity/1", "store_id": store.manifest["store_id"],
            "repo": repo.identity, "root": root_commit, "lineage": lineage, "policy": policy}


def _event_record(event_id, kind, payload, recorded_at, command_key):
    return {"event_id": event_id, "kind": kind, "payload": payload, "recorded_at": recorded_at,
            "effective_at": None, "caused_by": [], "supersedes": [], "command_key": command_key,
            "producer": "local-refinery/2"}


class Refinery:
    def __init__(self, root, anchors, store, lab, hooks):
        self.root = Path(root).resolve()
        self.anchors = Path(anchors).resolve()
        if self.anchors.is_relative_to(self.root):
            raise GuardViolation("refinement anchor directory must be independently retained outside the lab")
        self.store, self.lab, self.repo, self._hooks = store, lab, lab.repo, hooks
        self.anchor = None

    @classmethod
    def open(cls, root, *, anchors=None):
        root = Path(root).resolve()
        anchor_home = Path(anchors).resolve() if anchors is not None else root.parent / ".refinement-anchors"
        if anchor_home.is_relative_to(root):
            raise GuardViolation("refinement anchor directory must be outside the lab")
        hooks = {}

        def clock():
            return hooks["event"]["recorded_at"] if "event" in hooks else _utc_now()

        def id_factory():
            return hooks["event"]["event_id"] if "event" in hooks else str(uuid.uuid4())

        store = ExperimentStore.open(root / "store", registry=refine_registry(),
                                     clock=clock, id_factory=id_factory)
        try:
            lab = Lab(root, store)
            refinery = cls(root, anchor_home, store, lab, hooks)
            current = store.ledger.subject(STATE)
            anchor_path = refinery._anchor_path()
            if current is not None:
                identity = _anchor_identity(store, lab.repo, lineage=current.data["lineage"],
                                            policy=current.data["policy"], root_commit=current.data["root_commit"])
                refinery.anchor = AuthorityAnchor(anchor_path, identity, root)
                refinery._sync_anchor()
                store.verify().raise_if_failed()
            elif anchor_path.exists():
                identity = AuthorityAnchor.read_identity(anchor_path)
                expected_root = lab.record("state").data["main"]
                if (identity.get("schema") != "refine.anchor-identity/1"
                        or identity.get("store_id") != store.manifest["store_id"]
                        or identity.get("repo") != lab.repo.identity or identity.get("root") != expected_root):
                    raise GuardViolation("unadopted anchor identity differs from this historical root")
                refinery.anchor = AuthorityAnchor(anchor_path, identity, root)
                refinery._sync_anchor()
                if store.ledger.subject(STATE) is None:
                    raise GuardViolation("orphaned refinement anchor has no replayable adoption intent")
                store.verify().raise_if_failed()
            return refinery
        except BaseException:
            store.close()
            raise

    def _anchor_path(self):
        return self.anchors / (self.store.manifest["store_id"] + ".anchor.sqlite3")

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def record(self, kind, identity=""):
        subject = self.store.ledger.subject(sid(kind, identity))
        if subject is None:
            raise GuardViolation(f"missing refinement {kind} {identity}")
        return subject

    def _anchor_legacy_event(self, event):
        anchor_head = self.anchor.snapshot()["head"]
        pending = {
            "previous": anchor_head,
            "event": {
                "event_id": event.event_id, "kind": event.kind, "payload": event.payload,
                "recorded_at": event.recorded_at, "effective_at": event.effective_at,
                "caused_by": list(event.caused_by), "supersedes": list(event.supersedes),
                "command_key": event.command_key, "producer": event.producer,
            },
        }
        self.anchor.begin(pending)
        self.anchor.finish_committed(event, self.store.ledger)

    def _require_anchored_prefix(self, anchor_head, ledger_head):
        if ledger_head.seq < anchor_head["seq"]:
            raise GuardViolation("ledger is behind the independently retained refinement anchor")
        if anchor_head["seq"]:
            anchored = self.store.ledger.event(anchor_head["seq"])
            if anchored is None or anchored.event_hash != anchor_head["event_hash"]:
                raise GuardViolation("ledger prefix differs from the refinement authority anchor")

    def _anchor_legacy_tail(self):
        """Under the ledger lock (where writers begin), anchor only frozen candidate bookkeeping."""
        with self.store.ledger.transact():
            state = self.anchor.snapshot()
            if state["pending"] is not None:
                return
            self._require_anchored_prefix(state["head"], self.store.ledger.head())
            for event in self.store.ledger.events(after=state["head"]["seq"]):
                if event.kind not in _LEGACY_KINDS:
                    raise GuardViolation(f"unanchored ledger event {event.kind} after v2 ownership transfer")
                self._anchor_legacy_event(event)

    def _sync_anchor(self):
        """Reconcile the anchor with the ledger, rereading whenever a concurrent writer moves either.

        Every v2 write begins its anchor intent before its ledger commit, so an anchor snapshot that
        is unchanged after reading the ledger tail proves no anchored writer raced that read.
        """
        if self.anchor is None:
            raise GuardViolation("refinement lineage has no independently retained anchor")
        for _ in range(_SYNC_ATTEMPTS):
            self.anchor.assert_location(self.root)
            state = self.anchor.snapshot()
            pending = state["pending"]
            if pending is not None:
                expected = pending["event"]
                event = self.store.ledger.event_by_id(expected["event_id"])
                if event is None:
                    if not self._replay_pending(pending):
                        continue
                    event = self.store.ledger.event_by_id(expected["event_id"])
                    if event is None:
                        raise GuardViolation("anchored event replay produced no durable ledger event")
                self.anchor.finish_committed(event, self.store.ledger)
                continue
            anchor_head = state["head"]
            self._require_anchored_prefix(anchor_head, self.store.ledger.head())
            tail = list(self.store.ledger.events(after=anchor_head["seq"]))
            if not tail:
                return
            if self.anchor.snapshot() != state:
                continue
            for event in tail:
                if event.kind not in _LEGACY_KINDS:
                    raise GuardViolation(f"unanchored ledger event {event.kind} after v2 ownership transfer")
            self._anchor_legacy_tail()
        raise GuardViolation("refinement lineage kept changing during anchor reconciliation")

    def _require_settled_anchor_locked(self):
        """Under the ledger write lock, refuse Git mutation while any anchored write is unresolved.

        A write-ahead intent with no ledger event belongs to a stopped peer; its replay guards read
        Git, so moving main/receipt first could make that intent unreplayable and wedge the lineage.
        """
        self.anchor.assert_location(self.root)
        state = self.anchor.snapshot()
        committed = None
        if state["pending"] is not None:
            committed = self.store.ledger.event_by_id(state["pending"]["event"]["event_id"])
            if committed is None:
                raise GuardViolation(
                    "an anchored lineage write is unresolved; reopen to reconcile before the Git transaction")
        self._require_anchored_prefix(state["head"], self.store.ledger.head())
        for event in self.store.ledger.events(after=state["head"]["seq"]):
            if event.kind not in _LEGACY_KINDS and (committed is None or event.event_id != committed.event_id):
                raise GuardViolation(f"unanchored ledger event {event.kind} fences the Git transaction")

    def _replay_pending(self, pending):
        """Replay one absent write-ahead event under the ledger lock, only for supported kinds.

        Returns False when the intent's owner settled it while this process waited for the lock,
        so the caller re-reads the anchor instead of replaying or failing on a stale intent.
        """
        expected = pending["event"]
        with self.store.ledger.transact() as txn:
            if self.store.ledger.event_by_id(expected["event_id"]) is not None:
                return True
            if self.anchor.snapshot()["pending"] != pending:
                return False
            head = self.store.ledger.head()
            if {"seq": head.seq, "event_hash": head.event_hash} != pending["previous"]:
                raise GuardViolation("ledger advanced without the anchored event; lineage is ambiguous")
            if (expected["kind"] in _EMITTED_KINDS and expected["producer"] == "local-refinery/2"
                    and str(expected["command_key"]).startswith("refine:")):
                self._require_replayable_emit(expected)
            elif expected["kind"] in EVIDENCE_KINDS and expected["producer"] == self.store.ledger.producer:
                admit_evidence(expected["kind"], expected["payload"], expected["command_key"],
                               caused_by=expected["caused_by"], supersedes=expected["supersedes"],
                               effective_at=expected["effective_at"], view=txn.view,
                               ledger=self.store.ledger, artifacts=self.store.artifacts)
            else:
                raise GuardViolation("anchored intent is not a replayable refinement or evidence event")
            self._hooks["event"] = expected
            try:
                txn.append(expected["kind"], expected["payload"], effective_at=expected["effective_at"],
                           caused_by=expected["caused_by"], supersedes=expected["supersedes"],
                           command_key=expected["command_key"], producer=expected["producer"])
            finally:
                self._hooks.pop("event", None)
        return True

    def _require_replayable_emit(self, expected):
        if expected["kind"] == "RefineAbandoned":
            operation = expected["payload"]["operation"]
            intent = self.record("operation", operation).data
            state = self.record("state").data
            if (state["pending"] != operation
                    or self.repo.resolve(intent["receipt_ref"], missing=True) is not None
                    or self.repo.resolve("refs/heads/main") != intent["base"]):
                raise GuardViolation("abandonment anchor cannot replay after Git state changed")
        elif expected["kind"] == "RefineAdopted":
            payload = expected["payload"]
            old_state = self.lab.record("state").data
            promotion = self.lab.record("promotion", payload["root_promotion"]).data
            if (old_state["pending"] or old_state["active"] != payload["root_promotion"]
                    or old_state["main"] != payload["main"]
                    or self.repo.resolve("refs/heads/main") != payload["main"]
                    or self.repo.resolve(promotion["receipt_ref"], missing=True) != payload["main"]):
                raise GuardViolation("adoption anchor cannot replay after the historical root changed")
        elif expected["kind"] == "RefineCompleted":
            operation = expected["payload"]["operation"]
            intent = self.record("operation", operation).data
            state = self.record("state").data
            if (state["pending"] != operation
                    or self.repo.resolve(intent["receipt_ref"], missing=True) != intent["commit"]
                    or self.repo.resolve("refs/heads/main") != intent["commit"]):
                raise GuardViolation("completion anchor cannot replay without the exact Git receipt/main")

    def abandon_uncommitted_anchor_write(self, *, reason):
        if self.anchor is None:
            raise GuardViolation("refinement lineage has no authority anchor")
        with self.store.ledger.transact():
            state = self.anchor.snapshot()
            pending = state["pending"]
            if pending is None:
                raise GuardViolation("no uncommitted anchor event is pending")
            if self.store.ledger.event_by_id(pending["event"]["event_id"]) is not None:
                raise GuardViolation("anchored event already exists; reconcile instead of abandoning")
            head = self.store.ledger.head()
            observed = {"seq": head.seq, "event_hash": head.event_hash}
            if observed != pending["previous"]:
                raise GuardViolation("ledger advanced after the uncommitted anchor intent")
            self.anchor.abandon_uncommitted(reason, observed_head=observed)

    def adopt(self, root_request, *, reason):
        if type(reason) is not str or not reason.strip():
            raise GuardViolation("v2 refinement requires explicit local opt-in and a written reason")
        existing = self.store.ledger.subject(STATE)
        if existing is not None:
            if existing.data["root_request"] != root_request:
                raise GuardViolation("v2 lineage was already adopted from another root")
            self._sync_anchor()
            return self.inspect()
        old_state = self.lab.record("state")
        if old_state.data["pending"] or old_state.data["main"] != self.repo.resolve("refs/heads/main"):
            raise GuardViolation("adoption requires a quiescent v1 lab at its exact current main")
        promotion = self.lab.record("promotion", old_state.data["active"])
        integration = self.lab.record("integration", root_request)
        if (promotion.state != "completed" or promotion.data["request"] != root_request
                or promotion.data["commit"] != old_state.data["main"]
                or integration.state != "prepared" or integration.data["commit"] != old_state.data["main"]
                or self.repo.resolve(promotion.data["receipt_ref"]) != old_state.data["main"]):
            raise GuardViolation("adoption requires the intact completed root promotion, integration and receipt")
        root_ref, evidence = self.lab._evidence(root_request)
        if evidence["integration"] != integration.data:
            raise GuardViolation("historical root evidence does not bind the exact current integration")
        from ..compiled.package import _verify

        root_package = ArtifactRef.from_dict(integration.data["package"])
        root_manifest, root_ir, _ = _verify(self.store, root_package)
        root_certificate = self.store.artifacts.read_json(ArtifactRef.from_dict(root_manifest["certificate"]))
        if (root_manifest["ir"]["digest"] != ROOT_IR_SHA256 or root_certificate["layers"] != 9
                or len(root_ir["stages"]) != 5
                or tuple(root_certificate[key] for key in OBJECTIVE) != (1825, 623, 1202)):
            raise GuardViolation("v1 root does not match the pinned original IR and immutable objective envelope")
        self.store.verify().raise_if_failed()
        policy_ref = self.store.artifacts.put_json(_policy_document(), schema="refine.policy/2")
        lineage = canonical.digest({
            "store": self.store.manifest["store_id"], "repo": self.repo.identity,
            "root_commit": old_state.data["main"], "root_evidence": root_ref.to_dict(),
            "policy": policy_ref.to_dict(),
        })
        authority_doc = {
            "schema": "refine.authority/2", "lineage": lineage, "role": "cost-only-local-refinement",
            "principal": "explicit-local-operator", "reason": reason, "authentication": "none",
            "scope": "equivalent cost-only promotion in this local store and repository",
            "remote_activation": False, "containment": "none",
            "prior_l4_grant": "engineering verification only; not refinement authority",
        }
        authority_ref = self.store.artifacts.put_json(authority_doc, schema="refine.authority/2")
        from .. import equiv

        source_ref = _sources(self.store, ["cognitive_core.equiv"])
        checker_ref = self.store.artifacts.put_json(
            {"identity": equiv._identity(), "source": source_ref.to_dict()}, schema="refine.checker/1")
        root_refs = [root_ref.to_dict(), *evidence["refs"], *integration.data["refs"],
                     *promotion.data["refs"], policy_ref.to_dict(), authority_ref.to_dict(),
                     checker_ref.to_dict(), source_ref.to_dict()]
        unique_refs = {item["digest"]: item for item in root_refs}
        refs_list = [unique_refs[key] for key in sorted(unique_refs)]
        identity = _anchor_identity(self.store, self.repo, lineage=lineage,
                                    policy=policy_ref.to_dict(), root_commit=old_state.data["main"])
        head = self.store.ledger.head()
        self.anchor = AuthorityAnchor(
            self._anchor_path(), identity, self.root,
            initial_head={"seq": head.seq, "event_hash": head.event_hash},
        )
        self._emit("RefineAdopted", {
            "lineage": lineage, "policy": policy_ref.to_dict(), "authority": authority_ref.to_dict(),
            "root_request": root_request, "root_promotion": old_state.data["active"],
            "root": root_ref.to_dict(), "root_package": root_package.to_dict(),
            "root_ir": root_manifest["ir"],
            "main": old_state.data["main"],
            "checker": checker_ref.to_dict(), "envelope": dict(ROOT_ENVELOPE),
            "objective": {"fields": list(OBJECTIVE), "ordering": "lexicographic-strict"},
            "refs": refs_list,
        }, "adopt:" + lineage)
        return self.inspect()

    def _emit(self, kind, payload, key, *, guard=None):
        self._sync_anchor()
        command_key = "refine:" + key
        replay = None
        begun = None
        try:
            with self.store.ledger.transact() as txn:
                replay = next((event for event in self.store.ledger.events()
                               if event.command_key == command_key), None)
                if replay is not None:
                    if (replay.kind != kind or replay.payload != payload
                            or replay.producer != "local-refinery/2" or replay.effective_at is not None
                            or replay.caused_by or replay.supersedes):
                        raise GuardViolation("refinement idempotency key was already used for different content")
                else:
                    if guard is not None:
                        guard(txn.view)
                    head = self.store.ledger.head()
                    previous = {"seq": head.seq, "event_hash": head.event_hash}
                    if self.anchor.snapshot()["head"] != previous:
                        raise GuardViolation("ledger advanced after the anchored event preflight")
                    event_id = str(uuid.uuid4())
                    recorded_at = _utc_now()
                    if head.seq:
                        last = self.store.ledger.event(head.seq)
                        if recorded_at < last.recorded_at:
                            recorded_at = last.recorded_at
                    event_data = _event_record(event_id, kind, payload, recorded_at, command_key)
                    intent = {"previous": previous, "event": event_data}
                    self.anchor.begin(intent)
                    begun = intent
                    self._hooks["event"] = event_data
                    try:
                        result = txn.append(kind, payload, command_key=command_key, producer="local-refinery/2")
                    except BaseException:
                        self.anchor.abandon_uncommitted("refinement event append failed before commit",
                                                        observed_head=previous)
                        begun = None
                        raise
                    finally:
                        self._hooks.pop("event", None)
        except BaseException:
            if begun is not None:
                settle_intent(self.store.ledger, self.store.ledger.transact, self.anchor, begun)
            raise
        if replay is not None:
            self._sync_anchor()
            return replay
        self.anchor.finish_committed(self.store.ledger.event_by_id(result.event.event_id), self.store.ledger)
        return result.event

    def proposal_basis(self):
        """Snapshot the pinned root and exact current comparator a controller must propose against."""
        self._sync_anchor()
        state = self.record("state").data
        comparator = self.record("release", state["comparator"])
        return {"schema": "refine.proposal-basis/1", "lineage": state["lineage"], "root_ir": state["root_ir"],
                "comparator": {"release": state["comparator"], "ir": self._current_ir(comparator).to_dict()}}

    @contextmanager
    def evidence_session(self):
        """Yield a store for frozen development compile/measure writes after adoption.

        Each new ledger event is write-ahead anchored with its original frozen kind, payload and
        command key; only development compile/evaluation evidence is admitted. The session grants
        no proposal, release or confirmation authority: every result must still pass
        ``import_proposal`` and the later authority stages.
        """
        self._sync_anchor()
        self.record("state")
        ledger = AnchoredLedger.attach(self.store, self.anchor)
        try:
            yield ExperimentStore(self.store.root, self.store.manifest, ledger, self.store.artifacts,
                                  self.store.registry, self.store.schema)
        finally:
            ledger.close()
        self._sync_anchor()

    def inspect(self):
        state = self.record("state")
        self._sync_anchor()
        return {**state.data, "version": state.version, "repo_id": self.repo.identity["repo_id"],
                "ledger_head": {"seq": self.store.ledger.head().seq,
                                "event_hash": self.store.ledger.head().event_hash},
                "anchor": str(self.anchor.path)}

    def _installed_loader(self):
        modules = (
            "cognitive_core.canonical", "cognitive_core.errors", "cognitive_core.payloads",
            "cognitive_core.artifacts", "cognitive_core.kinds", "cognitive_core.ledger",
            "cognitive_core.projection", "cognitive_core.store", "cognitive_core.registry",
            "cognitive_core.binding.epoch", "cognitive_core.binding.protocol", "cognitive_core.graph",
            "cognitive_core.broker.git", "cognitive_core.broker.events", "cognitive_core.broker.service",
            "cognitive_core.compiled.package", "cognitive_core.equiv", "cognitive_core.refine.anchor",
            "cognitive_core.refine.backup", "cognitive_core.refine.contract", "cognitive_core.refine.events",
            "cognitive_core.refine.evidence", "cognitive_core.refine.registry", "cognitive_core.refine.service",
        )
        return _sources(self.store, list(modules))

    def _package_files(self, package):
        return self.lab._package_files(package)

    def _current_ir(self, release):
        package = ArtifactRef.from_dict(release.data["ref"])
        manifest = self.store.artifacts.read_json(package)
        ir = ArtifactRef.from_dict(manifest["ir"])
        self.store.artifacts.verify(ir)
        return ir

    def _validate_trial_evidence(self, proposal, package, manifest):
        attempt_ref = ArtifactRef.from_dict(proposal["attempt"])
        receipt_ref = ArtifactRef.from_dict(proposal["receipt"])
        attempt = self.store.artifacts.read_json(attempt_ref, schema="refine.proposal-attempt/1")
        receipt = self.store.artifacts.read_json(receipt_ref, schema="binding.receipt/1")
        if type(receipt) is not dict or type(receipt.get("bindings")) is not dict:
            raise GuardViolation("proposal development receipt has malformed bindings")
        required_attempt = {"schema", "run_id", "attempt_id", "occurrence", "spec", "receipt",
                            "outcome", "partition", "mode", "bindings", "proposal_event"}
        if (set(attempt) != required_attempt or attempt["schema"] != "refine.proposal-attempt/1"
                or attempt["receipt"] != receipt_ref.to_dict() or attempt["partition"] != "development"
                or attempt["mode"] != "trusted-runner" or attempt["outcome"] != "completed"
                or receipt.get("pass") is not True or receipt.get("partition") != "development"
                or receipt.get("mode") != "trusted-runner"
                or receipt.get("bindings", {}).get("package") != package.to_dict()):
            raise GuardViolation("proposal does not bind an exact passing development receipt and attempt")
        run = self.store.plane.run(attempt["run_id"])
        attempts = self.store.plane.attempts(attempt["run_id"])
        if (run.spec.schema != "binding.run/1" or run.epoch_id != EPOCH or run.attempts != 1
                or run.state != "completed" or len(attempts) != 1):
            raise GuardViolation("proposal attempt is not the exact completed single-attempt binding run")
        saved_attempt, = attempts
        run_spec = self.store.artifacts.read_json(run.spec, schema="binding.run/1")
        event = self.store.ledger.event_by_id(attempt["proposal_event"])
        bindings = receipt["bindings"]
        if (attempt["run_id"] != run.run_id or attempt["spec"] != run.spec.to_dict()
                or attempt["attempt_id"] != saved_attempt.attempt_id
                or saved_attempt.attempt_id != receipt.get("attempt")
                or saved_attempt.result != receipt_ref or saved_attempt.outcome != "completed"
                or attempt["bindings"] != bindings or attempt["occurrence"] != run_spec.get("occurrence")
                or run_spec.get("bindings") != bindings
                or run_spec.get("partition") != "development" or run_spec.get("mode") != "trusted-runner"
                or event is None or event.kind != "RunProposed"
                or event.command_key != "binding:v1:development:" + canonical.digest(run_spec["occurrence"])):
            raise GuardViolation("proposal run, occurrence, attempt and receipt do not replay exactly")
        epoch = self.store.plane.epoch(EPOCH)
        if (bindings.get("epoch") != epoch.artifact.to_dict()
                or bindings.get("evaluator") != epoch.components["evaluator"].to_dict()):
            raise GuardViolation("proposal development receipt is bound to another evaluator epoch")
        from ..graph import NULL_LEVER_ID

        lever_entity = self.store.ledger.entity(NULL_LEVER_ID)
        if lever_entity is None or bindings.get("lever_snapshot") != lever_entity.data.get("artifact"):
            raise GuardViolation("proposal does not bind the persisted NullLeverSnapshot")
        from ..graph import LEVER_SCHEMA, NULL_LEVER_DOCUMENT

        lever_ref = ArtifactRef.from_dict(lever_entity.data["artifact"])
        if self.store.artifacts.read_json(lever_ref, schema=LEVER_SCHEMA) != NULL_LEVER_DOCUMENT:
            raise GuardViolation("proposal NullLeverSnapshot differs from the frozen null treatment")
        from ..binding.protocol import environment as binding_environment
        from ..compiled.package import _environment

        if bindings.get("environment") != binding_environment(self.store).to_dict():
            raise GuardViolation("proposal receipt uses a different installed runner environment")
        if (proposal["source"] != manifest["compiler"] or proposal["config"] != manifest["config"]
                or {item["digest"] for item in proposal["outputs"]} !=
                {manifest[key]["digest"] for key in ("ir", "weights", "certificate")}):
            raise GuardViolation("proposal source, config or outputs differ from the verified numeric package")
        adapter = self.store.artifacts.read_json(ArtifactRef.from_dict(bindings["source"]))
        if (adapter.get("driver") != manifest["compiler"] or adapter.get("runner") != manifest["runner"]
                or adapter.get("engines") != ["vector", "scalar"]
                or adapter.get("environment") != _environment(self.store).to_dict()):
            raise GuardViolation("development receipt runner/compiler provenance differs from the package")
        provenance = self.store.artifacts.read_json(
            ArtifactRef.from_dict(proposal["provenance"]), schema="refine.provenance/1")
        if (provenance.get("schema") != "refine.provenance/1"
                or type(provenance.get("campaign_id")) is not str
                or not provenance["campaign_id"]):
            raise GuardViolation("proposal lacks the versioned campaign provenance contract")

    @staticmethod
    def _unique_refs(values):
        unique = {}
        for value in values:
            reference = value if isinstance(value, ArtifactRef) else ArtifactRef.from_dict(value)
            unique[reference.digest] = reference.to_dict()
        return [unique[key] for key in sorted(unique)]

    def import_proposal(self, proposal_ref):
        """Consume one finished campaign proposal under the currently pinned comparator."""
        proposal_ref = proposal_ref if isinstance(proposal_ref, ArtifactRef) else ArtifactRef.from_dict(proposal_ref)
        proposal = self.store.artifacts.read_json(proposal_ref, schema=PROPOSAL_SCHEMA)
        validate_proposal(proposal)
        state = self.record("state").data
        if proposal["root_ir"] != state["root_ir"]:
            raise GuardViolation("proposal does not bind the adopted original root IR")
        comparator = self.record("release", state["comparator"])
        expected = {"release": state["comparator"], "ir": self._current_ir(comparator).to_dict()}
        if proposal["comparator"] != expected:
            raise GuardViolation("proposal is stale against the exact current comparator release")
        references = [proposal_ref, *[
            ArtifactRef.from_dict(proposal[key]) for key in
            ("package", "proof", "campaign", "source", "config", "attempt", "provenance", "receipt")
        ], *(ArtifactRef.from_dict(value) for value in proposal["outputs"])]
        for reference in references:
            self.store.artifacts.verify(reference)
        self._validate_proposal_document(proposal_ref, proposal, comparator_id=state["comparator"])
        campaign = ArtifactRef.from_dict(proposal["campaign"])
        existing = self.store.ledger.subject(sid("proposal", proposal_ref.digest))
        if existing is not None:
            if existing.data["proposal"] != proposal_ref.to_dict():
                raise GuardViolation("proposal digest is already bound to different imported evidence")
            return existing.data
        payload = {"campaign": campaign.to_dict(), "proposal": proposal_ref.to_dict(),
                   "comparator": state["comparator"],
                   "refs": self._unique_refs(references)}
        result = self._emit("RefineProposed", payload, "proposal:" + proposal_ref.digest)
        return self.record("proposal", proposal_ref.digest).data

    def import_l5_archive(self, archive_path):
        state = self.record("state").data
        from ..proposers.l5_journal import import_l5_archive

        imported = import_l5_archive(
            self.store, archive_path,
            root_package=ArtifactRef.from_dict(state["root_package"]),
            root_ir=ArtifactRef.from_dict(state["root_ir"]),
            comparator=state["comparator"],
            lineage=state["lineage"],
        )
        self.import_proposal(imported["proposal"])
        provenance = self.store.artifacts.read_json(imported["provenance"])
        return {
            "proposal": imported["proposal"].to_dict(), "campaign": imported["journal"].to_dict(),
            "package": imported["package"].to_dict(), "arm": imported["selected"]["arm"],
            "objective": imported["selected"]["objective"],
            "campaign_id": provenance["campaign_id"],
            "static_baseline_tie": imported["selected"]["ties_static"],
            "censored_units": provenance["censored_units"],
            "unknown_cpu_units": provenance["unknown_cpu_units"],
        }

    def _validate_proposal_document(self, proposal_ref, proposal, *, comparator_id):
        package = ArtifactRef.from_dict(proposal["package"])
        from ..compiled.package import _verify

        manifest, ir, _ = _verify(self.store, package)
        self._validate_trial_evidence(proposal, package, manifest)
        root_ir = self.store.artifacts.read(ArtifactRef.from_dict(self.record("state").data["root_ir"]))
        candidate_ir = self.store.artifacts.read(ArtifactRef.from_dict(manifest["ir"]))
        proof = self.store.artifacts.read_json(ArtifactRef.from_dict(proposal["proof"]))
        from .. import equiv

        computed = equiv.compare(root_ir, candidate_ir)
        if proof != computed or not computed["equivalent"]:
            raise GuardViolation("proposal proof differs from fresh complete root-to-candidate recomputation")
        certificate = self.store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))
        metrics = objective(certificate)
        state = self.record("state").data
        comparator_release = self.record("release", comparator_id)
        current_ir = self._current_ir(comparator_release)
        if proposal["comparator"] != {
            "release": comparator_id, "ir": current_ir.to_dict()}:
            raise GuardViolation("proposal is not bound to the exact declared comparator release")
        comparator_manifest = self.store.artifacts.read_json(ArtifactRef.from_dict(comparator_release.data["ref"]))
        comparator_certificate = self.store.artifacts.read_json(
            ArtifactRef.from_dict(comparator_manifest["certificate"]))
        require_improvement(metrics, objective(comparator_certificate))
        validate_within_root_envelope({"layers": certificate["layers"], "stages": len(ir["stages"])})
        return proposal_ref, proposal, package, manifest, metrics

    def _validate_proposal_for_candidate(self, proposal_ref, *, comparator_id=None):
        proposal_ref = proposal_ref if isinstance(proposal_ref, ArtifactRef) else ArtifactRef.from_dict(proposal_ref)
        imported = self.record("proposal", proposal_ref.digest)
        if imported.state != "ready":
            raise GuardViolation("proposal is not a consumed, ready refinement input")
        proposal = self.store.artifacts.read_json(proposal_ref, schema=PROPOSAL_SCHEMA)
        validate_proposal(proposal)
        state = self.record("state").data
        return self._validate_proposal_document(
            proposal_ref, proposal, comparator_id=comparator_id or state["comparator"])

    def create_candidate(self, name, proposal_ref, *, source=None):
        """Create an owned candidate branch from a package already bound by a consumed proposal."""
        if (type(name) is not str or len(name) > 60
                or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,58}[a-z0-9])?", name)):
            raise GuardViolation("candidate name must be a portable lower-case slug")
        proposal_ref, proposal, package, _, _ = self._validate_proposal_for_candidate(proposal_ref)
        state = self.record("state").data
        old = self.store.ledger.subject(sid("candidate", name))
        if old is not None:
            if old.data["proposal"] != proposal_ref.to_dict():
                raise GuardViolation("candidate name is already bound to another proposal")
            self._candidate(name)
            return old.data
        base = state["main"]
        branch = "refs/heads/experiments/r2-" + name
        files = self._package_files(package)
        commit = self.repo.resolve(branch, missing=True)
        if commit is None:
            data = self.repo.candidate("r2-" + name, files, base)
            commit = data["commit"]
        else:
            parents = self.repo.git("rev-list", "--parents", "-n", "1", commit).decode().split()
            if len(parents) != 2 or parents[1] != base or self.repo.tree(commit) != files:
                raise GuardViolation("orphaned candidate branch does not match the proposal and exact expected base")
            worktree = self.root / "worktrees" / ("r2-" + name)
            listing = self.repo.git("worktree", "list", "--porcelain").decode()
            if str(worktree) not in listing:
                if worktree.exists():
                    raise GuardViolation("candidate worktree path is occupied by a foreign directory")
                worktree.parent.mkdir(exist_ok=True)
                self.repo.git("worktree", "add", "--no-checkout", str(worktree), branch)
        source_data = source or {"kind": "compiled-proposal", "source": proposal["source"]}
        refs = self._unique_refs([
            *self.record("proposal", proposal_ref.digest).data["refs"],
            ArtifactRef.from_dict(proposal["package"]), ArtifactRef.from_dict(proposal["proof"]),
            ArtifactRef.from_dict(proposal["receipt"]), *[
                ArtifactRef.from_dict(value) for value in proposal["outputs"]
            ],
        ])
        payload = {"name": name, "proposal": proposal_ref.to_dict(), "branch": branch,
                   "commit": commit, "tree": self.repo.tree_oid(commit), "base": base,
                   "package": package.to_dict(), "source": source_data, "refs": refs}
        self._emit("RefineCandidate", payload, "candidate:" + name)
        return self.record("candidate", name).data

    def import_candidate(self, name, proposal_ref, source_repo, source_commit):
        proposal_ref, proposal, package, _, _ = self._validate_proposal_for_candidate(proposal_ref)
        files = self.repo.quarantine_tree(Path(source_repo), source_commit)
        if files != self._package_files(package):
            raise GuardViolation("quarantined raw tree differs from the verified numeric package closure")
        return self.create_candidate(
            name, proposal_ref,
            source={"kind": "quarantined-git-tree", "commit": source_commit,
                    "proposal_source": proposal["source"]},
        )

    def create_redeploy_candidate(self, name, target_release):
        """Create a forward-only candidate for re-serving an already completed release."""
        if (type(name) is not str or len(name) > 60
                or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,58}[a-z0-9])?", name)):
            raise GuardViolation("candidate name must be a portable lower-case slug")
        if (type(target_release) is not str
                or not re.fullmatch(r"(?:root|release-[1-9][0-9]*)", target_release)):
            raise GuardViolation("redeployment target must be an existing versioned release identity")
        state = self.record("state").data
        target = self.record("release", target_release)
        if target.state != "completed" or state["pending"]:
            raise GuardViolation("redeployment requires a completed target and no pending operation")
        old = self.store.ledger.subject(sid("candidate", name))
        if old is not None:
            if old.data.get("target_release") != target_release:
                raise GuardViolation("candidate name is already bound to another redeployment target")
            return self._candidate(name)
        package = ArtifactRef.from_dict(target.data["ref"])
        files = self._package_files(package)
        self._check_live([
            package, *(ArtifactRef.from_dict(value) for value in target.data["refs"]),
            *(ArtifactRef.from_dict(value) for value in state["comparator_refs"]),
        ])
        base = state["main"]
        branch = "refs/heads/experiments/r2-" + name
        commit = self.repo.resolve(branch, missing=True)
        if commit is None:
            data = self.repo.candidate("r2-" + name, files, base)
            commit = data["commit"]
        else:
            parents = self.repo.git("rev-list", "--parents", "-n", "1", commit).decode().split()
            if len(parents) != 2 or parents[1] != base or self.repo.tree(commit) != files:
                raise GuardViolation("orphaned redeployment branch differs from its forward-only base")
            worktree = self.root / "worktrees" / ("r2-" + name)
            if str(worktree) not in self.repo.git("worktree", "list", "--porcelain").decode():
                if worktree.exists():
                    raise GuardViolation("redeployment worktree path is occupied by a foreign directory")
                worktree.parent.mkdir(exist_ok=True)
                self.repo.git("worktree", "add", "--no-checkout", str(worktree), branch)
        refs = self._unique_refs([
            *state["root_refs"], *state["comparator_refs"], *target.data["refs"], package,
            ArtifactRef.from_dict(target.data["evidence"]),
        ])
        payload = {
            "name": name, "target_release": target_release, "proposal": target.data["evidence"],
            "branch": branch, "commit": commit, "tree": self.repo.tree_oid(commit), "base": base,
            "package": package.to_dict(),
            "source": {"kind": "forward-only-redeployment", "target_release": target_release},
            "refs": refs,
        }
        self._emit("RefineRedeployCandidate", payload, "redeploy-candidate:" + name)
        return self.record("candidate", name).data

    def _candidate(self, name):
        candidate = self.record("candidate", name)
        if candidate.state != "committed":
            raise GuardViolation("uncommitted refinement candidate cannot be integrated")
        data = candidate.data
        if (self.repo.resolve(data["branch"], missing=True) != data["commit"]
                or self.repo.tree(data["commit"]) != self._package_files(ArtifactRef.from_dict(data["package"]))
                or self.repo.tree_oid(data["commit"]) != data["tree"]):
            raise GuardViolation("candidate branch or complete package tree differs from its recorded evidence")
        return data

    def export_candidate(self, name, destination):
        candidate = self._candidate(name)
        return self.repo.export(candidate["commit"], Path(destination), self.lab.record("state").data["storage"])

    def prepare(self, request, candidate_name, *, mode="promotion"):
        """Commit an exact v2 registry integration on the current main base."""
        if mode not in ("promotion", "redeploy"):
            raise GuardViolation("unsupported refinement integration mode")
        if type(request) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", request):
            raise GuardViolation("integration request must be a portable identifier")
        state = self.record("state").data
        candidate = self._candidate(candidate_name)
        if state["pending"] or state["main"] != self.repo.resolve("refs/heads/main") \
                or candidate["base"] != state["main"]:
            raise GuardViolation("integration requires the exact current main and no pending operation")
        proposal = None
        if mode == "promotion":
            proposal_ref = ArtifactRef.from_dict(candidate["proposal"])
            proposal = self.store.artifacts.read_json(proposal_ref, schema=PROPOSAL_SCHEMA)
        elif mode == "redeploy":
            target_release = candidate.get("target_release")
            target = self.record("release", target_release)
            if target.data["ref"] != candidate["package"]:
                raise GuardViolation("redeployment candidate package differs from the exact selected target release")
        else:
            raise GuardViolation("unsupported refinement integration mode")
        package = ArtifactRef.from_dict(candidate["package"])
        files = self.repo.tree(candidate["commit"])
        loader = self._installed_loader()
        registry_doc = {
            "schema": "lab.registry/2", "default": "refined",
            "slots": {"refined": package.to_dict()}, "loader": loader.to_dict(),
            "runtime": canonical.decode_canonical(files["runtime.ref.json"]),
            "epoch": canonical.decode_canonical(files["epoch.ref.json"]),
            "treatment": canonical.decode_canonical(files["treatment.ref.json"]),
            "lineage": state["lineage"], "policy": state["policy"], "authority": state["authority"],
        }
        registry = self.store.artifacts.put_json(registry_doc, schema="lab.registry/2")
        files["registry.json"] = self.store.artifacts.read(registry)
        base = state["main"]
        branch = "refs/heads/integrations/" + request
        commit = self.repo.resolve(branch, missing=True)
        if commit is None:
            commit = self.repo.commit(files, base, "Refinement integration " + request)
            self.repo.git("update-ref", "--stdin", data=f"create {branch} {commit}\n".encode("ascii"))
        else:
            parents = self.repo.git("rev-list", "--parents", "-n", "1", commit).decode().split()
            if len(parents) != 2 or parents[1] != base or self.repo.tree(commit) != files:
                raise GuardViolation("orphaned integration branch differs from the exact current proposal tree")
        refs = self._unique_refs([
            *state["root_refs"], *state["comparator_refs"], *candidate["refs"],
            ArtifactRef.from_dict(candidate["package"]), registry, loader,
            *([] if proposal is None else [
                ArtifactRef.from_dict(candidate["proposal"]),
                *(ArtifactRef.from_dict(value) for value in proposal["outputs"]),
                ArtifactRef.from_dict(proposal["proof"]), ArtifactRef.from_dict(proposal["receipt"]),
            ]),
        ])
        payload = {
            "request": request, "candidate": candidate_name, "mode": mode, "commit": commit,
            "tree": self.repo.tree_oid(commit), "base": base, "comparator": state["comparator"],
            "generation": state["generation"], "package": package.to_dict(),
            "registry": registry.to_dict(), "loader": loader.to_dict(),
            "closure": closure(files), "refs": refs,
        }
        existing = self.store.ledger.subject(sid("integration", request))
        if existing is not None:
            if existing.data != payload:
                raise GuardViolation("integration request is already bound to different immutable evidence")
            return existing.data
        self._emit("RefineIntegration", payload, "integration:" + request)
        return self.record("integration", request).data

    def _load2(self, integration):
        files = self.repo.tree(integration["commit"])
        if (closure(files) != integration["closure"]
                or self.repo.tree_oid(integration["commit"]) != integration["tree"]):
            raise GuardViolation("whole v2 integration tree or source closure changed")
        if files.get("registry.json") != self.store.artifacts.read(ArtifactRef.from_dict(integration["registry"])):
            raise GuardViolation("v2 Git registry differs from its immutable registry artifact")
        registry = canonical.decode_canonical(files["registry.json"])
        required = {"schema", "default", "slots", "loader", "runtime", "epoch", "treatment",
                    "lineage", "policy", "authority"}
        state = self.record("state").data
        if (set(registry) != required or registry["schema"] != "lab.registry/2"
                or registry["default"] != "refined"
                or registry["slots"] != {"refined": integration["package"]}
                or registry["loader"] != self._installed_loader().to_dict()
                or registry["lineage"] != state["lineage"] or registry["policy"] != state["policy"]
                or registry["authority"] != state["authority"]
                or integration["loader"] != registry["loader"]):
            raise GuardViolation("v2 registry routes to an untrusted package or loader")
        if any(registry[key] != canonical.decode_canonical(files[f"{key}.ref.json"])
               for key in ("runtime", "epoch", "treatment")):
            raise GuardViolation("v2 registry runtime, epoch or treatment differs from Git tree")
        package = ArtifactRef.from_dict(registry["slots"][registry["default"]])
        if {key: value for key, value in files.items() if key != "registry.json"} != self._package_files(package):
            raise GuardViolation("v2 materialized source/runtime/config/epoch/treatment closure differs")
        for value in integration["refs"]:
            self.store.artifacts.verify(ArtifactRef.from_dict(value))
        return package, registry

    def _check_policy_and_checker(self):
        state = self.record("state").data
        policy_ref = ArtifactRef.from_dict(state["policy"])
        if self.store.artifacts.read_json(policy_ref, schema="refine.policy/2") != _policy_document():
            raise GuardViolation("pinned refinement policy bytes differ from the adopted cost-only policy")
        from .. import equiv

        source_ref = _sources(self.store, ["cognitive_core.equiv"])
        checker = self.store.artifacts.read_json(ArtifactRef.from_dict(state["checker"]),
                                                 schema="refine.checker/1")
        if checker != {"identity": equiv._identity(), "source": source_ref.to_dict()}:
            raise GuardViolation("trusted equivalence checker identity or source differs from the adopted root")

    def _verify_historical_root(self):
        state = self.record("state").data
        root_release = self.record("release", "root")
        root_ref, evidence = self.lab._evidence(state["root_request"])
        if (root_ref.to_dict() != state["root"] or evidence["integration"]["commit"] != state["root_commit"]
                or root_release.data["commit"] != state["root_commit"]
                or evidence["integration"]["package"] != state["root_package"]):
            raise GuardViolation("historical root evidence no longer binds the adopted v1 integration")
        from ..compiled.package import _verify

        root_package = ArtifactRef.from_dict(state["root_package"])
        manifest, root_ir, _ = _verify(self.store, root_package)
        certificate = self.store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))
        if (manifest["ir"] != state["root_ir"] or canonical.digest(root_ir) != ROOT_IR_SHA256
                or tuple(certificate[key] for key in OBJECTIVE) != (1825, 623, 1202)
                or certificate["layers"] != ROOT_ENVELOPE["max_layers"]
                or len(root_ir["stages"]) != ROOT_ENVELOPE["max_stages"]):
            raise GuardViolation("historical root package differs from the immutable refinement baseline")

    def _evidence_material(self, request):
        self._check_policy_and_checker()
        self._verify_historical_root()
        integration = self.record("integration", request)
        if integration.state != "prepared":
            raise GuardViolation("evidence requires an exact prepared integration")
        integration_data = integration.data
        candidate = self._candidate(integration_data["candidate"])
        integration_branch = self.repo.resolve("refs/heads/integrations/" + request, missing=True)
        parents = self.repo.git("rev-list", "--parents", "-n", "1", integration_data["commit"]).decode().split()
        if (integration_branch != integration_data["commit"] or len(parents) != 2
                or parents[1] != integration_data["base"]):
            raise GuardViolation("integration branch is not the exact one-parent child of its historical base")
        if (candidate["base"] != integration_data["base"]
                or candidate["package"] != integration_data["package"]):
            raise GuardViolation("integration differs from its owned candidate package or base")
        proposal_ref = None
        proposal = None
        if integration_data["mode"] == "promotion":
            proposal_ref, proposal, package, manifest, metrics = self._validate_proposal_for_candidate(
                ArtifactRef.from_dict(candidate["proposal"]), comparator_id=integration_data["comparator"])
        else:
            target = self.record("release", candidate["target_release"])
            if target.data["ref"] != candidate["package"]:
                raise GuardViolation("redeployment candidate is not the selected historical release")
            package = ArtifactRef.from_dict(candidate["package"])
            from ..compiled.package import _verify

            manifest, _, _ = _verify(self.store, package)
            metrics = objective(self.store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"])))
        loaded_package, registry = self._load2(integration_data)
        if loaded_package != package:
            raise GuardViolation("integration loader selected a different package than the candidate")
        state = self.record("state").data
        comparator_release = self.record("release", integration_data["comparator"])
        comparator_manifest = self.store.artifacts.read_json(ArtifactRef.from_dict(comparator_release.data["ref"]))
        comparator_certificate = self.store.artifacts.read_json(
            ArtifactRef.from_dict(comparator_manifest["certificate"]))
        comparator_metrics = objective(comparator_certificate)
        if integration_data["mode"] == "promotion":
            require_improvement(metrics, comparator_metrics)
        elif integration_data["mode"] == "redeploy":
            if (candidate.get("target_release") is None
                    or self.record("release", candidate["target_release"]).data["ref"] != package.to_dict()):
                raise GuardViolation("redeployment evidence is not bound to an existing completed release")
        else:
            raise GuardViolation("unsupported integration authority mode")
        root_ir_ref = ArtifactRef.from_dict(state["root_ir"])
        root_ir_bytes = self.store.artifacts.read(root_ir_ref)
        candidate_ir_ref = ArtifactRef.from_dict(manifest["ir"])
        candidate_ir_bytes = self.store.artifacts.read(candidate_ir_ref)
        from .. import equiv

        recomputed = equiv.compare(root_ir_bytes, candidate_ir_bytes)
        if proposal is not None:
            proposed_proof = self.store.artifacts.read_json(ArtifactRef.from_dict(proposal["proof"]))
            if recomputed != proposed_proof:
                raise GuardViolation("proposal proof differs from fresh complete equivalence against the original root")
        if not recomputed["equivalent"]:
            raise GuardViolation("release is not completely equivalent to the original root")
        proof_ref = self.store.artifacts.put_json(recomputed, schema="refine.equivalence-proof/2")
        evidence_refs = self._unique_refs([
            *integration_data["refs"],
            *candidate["refs"],
            *([] if proposal_ref is None else self.record("proposal", proposal_ref.digest).data["refs"]),
            ArtifactRef.from_dict(state["policy"]), ArtifactRef.from_dict(state["authority"]),
            ArtifactRef.from_dict(state["checker"]), root_ir_ref, candidate_ir_ref, package,
            ArtifactRef.from_dict(manifest["config"]), ArtifactRef.from_dict(manifest["compiler"]),
            ArtifactRef.from_dict(manifest["runner"]), ArtifactRef.from_dict(manifest["weights"]),
            ArtifactRef.from_dict(manifest["certificate"]), proof_ref,
            ArtifactRef.from_dict(integration_data["registry"]),
            ArtifactRef.from_dict(integration_data["loader"]),
        ])
        package_bytes = self._package_files(package)
        loader_bytes = self.store.artifacts.read(ArtifactRef.from_dict(integration_data["loader"]))
        registry_bytes = self.store.artifacts.read(ArtifactRef.from_dict(integration_data["registry"]))
        package_refs = [
            package, *(ArtifactRef.from_dict(manifest[key]) for key in
                       ("ir", "config", "compiler", "runner", "weights", "certificate")),
        ]
        package_cas_bytes = sum(reference.length for reference in {
            item.digest: item for item in package_refs
        }.values())
        evidence = {
            "schema": "refine.evidence/2", "lineage": state["lineage"], "request": request,
            "repo": self.repo.identity, "main": integration_data["base"],
            "comparator": integration_data["comparator"],
            "comparator_ir": self._current_ir(comparator_release).to_dict(),
            "root_ir": root_ir_ref.to_dict(), "candidate_ir": candidate_ir_ref.to_dict(),
            "proposal": None if proposal_ref is None else proposal_ref.to_dict(),
            "target_release": candidate.get("target_release"), "package": package.to_dict(),
            "proof": proof_ref.to_dict(), "integration": integration_data,
            "registry": integration_data["registry"], "loader": integration_data["loader"],
            "objective": {"fields": list(OBJECTIVE), "candidate": list(metrics),
                          "comparator": list(comparator_metrics),
                          "improvement": [left - right for left, right in zip(comparator_metrics, metrics)]},
            "envelope": {"layers": self.store.artifacts.read_json(
                             ArtifactRef.from_dict(manifest["certificate"]))["layers"],
                         "stages": len(self.store.artifacts.read_json(candidate_ir_ref)["stages"]),
                         "root": dict(ROOT_ENVELOPE)},
            "cost_bytes": {
                "weights": ArtifactRef.from_dict(manifest["weights"]).length,
                "numeric_package_cas_closure": package_cas_bytes,
                "numeric_package_git_tree": sum(len(value) for value in package_bytes.values()),
                "registry_artifact": len(registry_bytes), "trusted_loader_bundle": len(loader_bytes),
                "registry_plus_loader": len(registry_bytes) + len(loader_bytes),
                "inference_time_claim": False,
            },
            "receipt": None if proposal is None else proposal["receipt"],
            "attempt": None if proposal is None else proposal["attempt"],
            "campaign": (candidate["proposal"] if proposal is None else proposal["campaign"]),
            "provenance": None if proposal is None else proposal["provenance"],
            "environment": (None if proposal is None else self.store.artifacts.read_json(
                ArtifactRef.from_dict(proposal["attempt"]))["bindings"]["environment"]),
            "refs": evidence_refs,
            "claims": {
                "equivalence": "complete equality on the declared framed binary-state/input domain",
                "operation": "forward-only redeployment; no new search campaign or confirmation"
                if proposal is None else "cost-only refinement promotion",
                "search_superiority": False, "complete_cost_advantage": False,
                "novel_behavior": False, "generalization": False,
            },
        }
        validate_within_root_envelope(
            {"layers": evidence["envelope"]["layers"], "stages": evidence["envelope"]["stages"]})
        return evidence, recomputed, proof_ref, evidence_refs

    def make_evidence(self, request):
        state = self.record("state").data
        integration = self.record("integration", request).data
        if (integration["comparator"] != state["comparator"]
                or integration["generation"] != state["generation"]
                or integration["base"] != state["main"]
                or self.repo.resolve("refs/heads/main") != state["main"]):
            raise GuardViolation("fresh evidence requires the exact current comparator and main")
        existing = self.store.ledger.subject(sid("evidence", request))
        if existing is not None:
            self._verify_evidence(request)
            return existing.data
        evidence, _, proof_ref, references = self._evidence_material(request)
        evidence_ref = self.store.artifacts.put_json(evidence, schema="refine.evidence/2")
        payload = {"request": request, "evidence": evidence_ref.to_dict(),
                   "proof": proof_ref.to_dict(), "objective": evidence["objective"],
                   "refs": references}
        self._emit("RefineEvidence", payload, "evidence:" + request)
        return self.record("evidence", request).data

    def _verify_evidence(self, request):
        subject = self.record("evidence", request)
        evidence_ref = ArtifactRef.from_dict(subject.data["evidence"])
        saved = self.store.artifacts.read_json(evidence_ref, schema="refine.evidence/2")
        recomputed, proof, proof_ref, refs = self._evidence_material(request)
        if (saved != recomputed or subject.data["proof"] != proof_ref.to_dict()
                or self.store.artifacts.read_json(proof_ref) != proof
                or subject.data["refs"] != refs):
            raise GuardViolation("stored refinement evidence or proof differs from fresh independent replay")
        for value in [evidence_ref.to_dict(), proof_ref.to_dict(), *refs]:
            self.store.artifacts.verify(ArtifactRef.from_dict(value))
        self._check_live([evidence_ref, proof_ref, *(ArtifactRef.from_dict(v) for v in refs)])
        return evidence_ref, saved

    def _check_live(self, references):
        self._sync_anchor()
        with self.store.ledger.transact() as txn:
            live(txn.view, references)

    def authorize(self, request, *, reason):
        if type(reason) is not str or not reason.strip():
            raise GuardViolation("each v2 promotion or redeployment requires explicit local authorization")
        evidence_ref, evidence = self._verify_evidence(request)
        state = self.record("state").data
        integration = self.record("integration", request).data
        if (integration["comparator"] != state["comparator"]
                or integration["generation"] != state["generation"]
                or integration["base"] != state["main"]
                or self.repo.resolve("refs/heads/main") != state["main"]):
            raise GuardViolation("authorization requires the exact current comparator and main")
        authorization = {
            "schema": "refine.authorization/2", "lineage": state["lineage"],
            "request": request, "evidence": evidence_ref.to_dict(),
            "comparator": state["comparator"], "generation": state["generation"],
            "mode": self.record("integration", request).data["mode"],
            "reason": reason, "principal": "explicit-local-operator",
            "authentication": "none", "remote_activation": False,
        }
        auth_ref = self.store.artifacts.put_json(authorization, schema="refine.authorization/2")
        references = self._unique_refs([
            evidence_ref, ArtifactRef.from_dict(state["authority"]),
            ArtifactRef.from_dict(state["policy"]), *evidence["refs"],
        ])
        payload = {"request": request, "evidence": evidence_ref.to_dict(),
                   "authority": state["authority"], "authorization": auth_ref.to_dict(),
                   "refs": references}
        existing = self.store.ledger.subject(sid("authorization", request))
        if existing is not None:
            if existing.data != payload:
                raise GuardViolation("authorization already exists with different local terms")
            return existing.data
        self._emit("RefineAuthorized", payload, "authorize:" + request)
        return self.record("authorization", request).data

    def intent(self, request):
        for operation in self.store.ledger.subjects(sid("operation") + "/"):
            if operation.data["request"] == request:
                if operation.state == "abandoned":
                    raise GuardViolation("this request has a fenced abandoned operation")
                if operation.state not in ("pending", "completed"):
                    raise GuardViolation("this request has an unsupported operation state")
                return operation.data
        evidence_ref, evidence = self._verify_evidence(request)
        authorization = self.record("authorization", request)
        if authorization.state != "ready":
            raise GuardViolation("promotion requires a ready explicit local authorization")
        state_subject = self.record("state")
        state = state_subject.data
        if state["pending"]:
            raise GuardViolation("unresolved v2 operation fences a new intent")
        integration = self.record("integration", request).data
        if (integration["base"] != state["main"]
                or self.repo.resolve("refs/heads/main") != state["main"]):
            raise GuardViolation("promotion intent requires the exact current Git base")
        operation = canonical.digest({
            "lineage": state["lineage"], "request": request, "evidence": evidence_ref.to_dict(),
            "authorization": authorization.data["authorization"], "commit": integration["commit"],
            "base": state["main"], "version": state_subject.version,
        })
        receipt_ref = "refs/receipts/" + operation
        references = self._unique_refs([
            *integration["refs"], *evidence["refs"], evidence_ref,
            ArtifactRef.from_dict(authorization.data["authorization"]),
            ArtifactRef.from_dict(state["policy"]), ArtifactRef.from_dict(state["authority"]),
        ])
        payload = {
            "operation": operation, "request": request, "evidence": evidence_ref.to_dict(),
            "authorization": authorization.data["authorization"], "commit": integration["commit"],
            "base": state["main"], "receipt_ref": receipt_ref, "version": state_subject.version,
            "generation": state["generation"], "comparator": state["comparator"], "refs": references,
        }
        existing = self.store.ledger.subject(sid("operation", operation))
        if existing is not None:
            if existing.data != payload:
                raise GuardViolation("operation identity is bound to another promotion intent")
            return existing.data
        self._emit("RefineIntent", payload, "intent:" + operation)
        return self.record("operation", operation).data

    def promote(self, request, *, after_git=None):
        intent = self.intent(request)
        operation = intent["operation"]
        promotion = self.record("operation", operation)
        if promotion.state == "completed":
            return self.reconcile(operation)
        if promotion.state != "pending":
            raise GuardViolation("abandoned or fenced refinement intent cannot be promoted")
        self._verify_evidence(request)
        self._load2(self.record("integration", request).data)
        with self.store.ledger.transact() as txn:
            current = txn.view.require_subject(sid("operation", operation), states=("pending",))
            state = txn.view.require_subject(STATE)
            if (state.data["pending"] != operation or current.data["commit"] != intent["commit"]
                    or state.data["main"] != intent["base"] or state.version != intent["version"] + 1):
                raise GuardViolation("refinement operation lost its current-state fence")
            live(txn.view, [ArtifactRef.from_dict(value) for value in intent["refs"]]
                 + [ArtifactRef.from_dict(intent["evidence"])])
            receipt = self.repo.resolve(intent["receipt_ref"], missing=True)
            main = self.repo.resolve("refs/heads/main")
            if receipt is None:
                if main != intent["base"]:
                    raise GuardViolation("main changed before the receipt/main Git transaction")
                self._require_settled_anchor_locked()
                self.repo.promote(intent["commit"], intent["base"], intent["receipt_ref"])
            elif receipt != intent["commit"] or main != intent["commit"]:
                raise GuardViolation("Git receipt/main differ from the exact intent")
        if after_git is not None:
            after_git(intent)
        return self.reconcile(operation)

    def reconcile(self, operation):
        self._sync_anchor()
        record = self.record("operation", operation)
        intent = record.data
        target = self.repo.resolve(intent["receipt_ref"], missing=True)
        main = self.repo.resolve("refs/heads/main")
        if record.state == "abandoned":
            if target is not None:
                raise GuardViolation("abandoned refinement unexpectedly has a Git receipt")
            return {**intent, "state": "abandoned"}
        if record.state not in ("pending", "completed"):
            raise GuardViolation("unsupported refinement operation state")
        if target is None:
            if main != intent["base"] or record.state == "completed":
                raise GuardViolation("main advanced or completion exists without the exact durable receipt")
            return {**intent, "state": "pending"}
        if target != intent["commit"]:
            raise GuardViolation("receipt does not identify the exact intended integration")
        state = self.record("state").data
        if record.state == "pending":
            if (state["pending"] != operation or state["main"] != intent["base"]
                    or main != intent["commit"]):
                raise GuardViolation("pending operation receipt differs from its fenced base or exact target")
        elif state["main"] != main:
            raise GuardViolation("Git main differs from the replayed v2 lineage state")
        self._verify_evidence(intent["request"])
        self._load2(self.record("integration", intent["request"]).data)
        self._check_live([ArtifactRef.from_dict(value) for value in intent["refs"]]
                         + [ArtifactRef.from_dict(intent["evidence"])])
        if record.state == "pending":
            self._emit("RefineCompleted", {"operation": operation}, "complete:" + operation)
        return {**intent, "state": "completed", "current": self.record("state").data["main"] == intent["commit"]}

    def abandon(self, operation, *, reason):
        if type(reason) is not str or not reason.strip():
            raise GuardViolation("abandoning an unapplied v2 intent requires a reason")
        intent = self.record("operation", operation).data
        def guard(view):
            pending = view.require_subject(sid("operation", operation), states=("pending",)).data
            state = view.require_subject(STATE)
            if (state.data["pending"] != operation or pending != intent
                    or self.repo.resolve(intent["receipt_ref"], missing=True) is not None
                    or self.repo.resolve("refs/heads/main") != intent["base"]):
                raise GuardViolation("cannot abandon an applied, changed or foreign Git intent")

        self._emit("RefineAbandoned", {"operation": operation, "reason": reason},
                   "abandon:" + operation, guard=guard)
        return self.record("operation", operation).data

    def activate(self, release):
        result = self.reconcile(self.record("release", release).data["operation"])
        if result["state"] != "completed":
            raise GuardViolation("activation requires a completed release")
        release_record = self.record("release", release)
        if (self.repo.resolve("refs/heads/main") != release_record.data["commit"]
                or self.repo.resolve(release_record.data["receipt_ref"]) != release_record.data["commit"]):
            raise GuardViolation("activation requires the exact current main and receipt")
        payload = {"release": release, "package": release_record.data["ref"],
                   "refs": release_record.data["refs"]}
        self._emit("RefineActivated", payload, "activate:" + release)
        return {"release": release, "package": release_record.data["ref"]}

    def activate_root(self):
        root = self.record("release", "root")
        state = self.record("state").data
        if (state["pending"] or state["main"] != root.data["commit"]
                or self.repo.resolve("refs/heads/main") != root.data["commit"]
                or self.repo.resolve(root.data["receipt_ref"]) != root.data["commit"]):
            raise GuardViolation("historical root activation requires its current exact v1 main and receipt")
        payload = {"release": "root", "package": root.data["ref"], "refs": root.data["refs"]}
        self._emit("RefineActivated", payload, "activate:root:" + str(state["generation"]))
        return {"release": "root", "package": root.data["ref"]}

    def execute(self, events):
        self._sync_anchor()
        events = list(events)
        state = self.record("state").data
        if state["pending"]:
            raise GuardViolation("unresolved refinement intent fences execution")
        release_id = state["active"]
        release = self.record("release", release_id)
        if (state["main"] != self.repo.resolve("refs/heads/main")
                or release.data["commit"] != state["main"]):
            raise GuardViolation("active refinement release differs from the exact current main")
        if release_id == "root":
            if self.repo.resolve(release.data["receipt_ref"]) != release.data["commit"]:
                raise GuardViolation("historical root receipt changed")
            integration = self.lab.record("integration", release.data["request"]).data
            package, _ = self.lab._load(integration)
            refs = [ArtifactRef.from_dict(value) for value in release.data["refs"]]
        else:
            self.reconcile(release.data["operation"])
            if self.repo.resolve(release.data["receipt_ref"]) != release.data["commit"]:
                raise GuardViolation("active v2 release receipt changed")
            integration = self.record("integration", release.data["request"]).data
            package, _ = self._load2(integration)
            refs = [ArtifactRef.from_dict(value) for value in release.data["refs"]]
        self.store.artifacts.verify(package)
        from ..compiled.package import open_core

        episode = open_core(self.store, package)
        with self.store.ledger.transact() as txn:
            live(txn.view, refs)
            current = txn.view.require_subject(STATE)
            if (current.data["active"] != release_id or current.data["pending"]
                    or current.data["main"] != release.data["commit"]
                    or self.repo.resolve("refs/heads/main") != release.data["commit"]
                    or self.repo.resolve(release.data["receipt_ref"]) != release.data["commit"]):
                raise GuardViolation("release, main, receipt or active selection changed before execution")
            outputs = [list(episode.step(event)) for event in events]
        return {"release": release_id, "package": package.to_dict(), "integration": release.data["commit"],
                "outputs": outputs, "output_sha256": canonical.digest(outputs)}

    def revoke(self, reference, *, reason):
        reference = reference if isinstance(reference, ArtifactRef) else ArtifactRef.from_dict(reference)
        if type(reason) is not str or not reason.strip():
            raise GuardViolation("revocation requires an explicit reason")
        self.store.artifacts.verify(reference)
        self._emit("LabRevoked", {"ref": reference.to_dict(), "reason": reason},
                   "revoke:" + reference.digest + ":" + canonical.digest(reason))
        return {"revoked": reference.to_dict()}
