"""Local v2 refinement authority over a historically verified v1 root."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef
from ..broker.service import Lab
from ..errors import GuardViolation
from ..store import ExperimentStore
from .anchor import AuthorityAnchor
from .contract import OBJECTIVE, POLICY, ROOT_ENVELOPE, ROOT_IR_SHA256
from .events import STATE, sid
from .registry import refine_registry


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
        self.anchor.finish(event)

    def _sync_anchor(self):
        if self.anchor is None:
            raise GuardViolation("refinement lineage has no independently retained anchor")
        self.anchor.assert_location(self.root)
        state = self.anchor.snapshot()
        pending = state["pending"]
        if pending is not None:
            expected = pending["event"]
            event = self.store.ledger.event_by_id(expected["event_id"])
            if event is None:
                if self.store.ledger.head().seq != pending["previous"]["seq"] \
                        or self.store.ledger.head().event_hash != pending["previous"]["event_hash"]:
                    raise GuardViolation("ledger advanced without the anchored event; lineage is ambiguous")
                self._hooks["event"] = expected
                try:
                    self.store.ledger.append(expected["kind"], expected["payload"],
                                             effective_at=expected["effective_at"],
                                             caused_by=expected["caused_by"],
                                             supersedes=expected["supersedes"],
                                             command_key=expected["command_key"],
                                             producer=expected["producer"])
                finally:
                    self._hooks.pop("event", None)
                event = self.store.ledger.event_by_id(expected["event_id"])
                if event is None:
                    raise GuardViolation("anchored event replay produced no durable ledger event")
            self.anchor.finish(event)
            state = self.anchor.snapshot()
        anchor_head = state["head"]
        ledger_head = self.store.ledger.head()
        if ledger_head.seq < anchor_head["seq"]:
            raise GuardViolation("ledger is behind the independently retained refinement anchor")
        if anchor_head["seq"]:
            anchored = self.store.ledger.event(anchor_head["seq"])
            if anchored is None or anchored.event_hash != anchor_head["event_hash"]:
                raise GuardViolation("ledger prefix differs from the refinement authority anchor")
        for event in self.store.ledger.events(after=anchor_head["seq"]):
            if event.kind in ("LabCandidateRequested", "LabCandidateCommitted"):
                self._anchor_legacy_event(event)
                continue
            raise GuardViolation(f"unanchored ledger event {event.kind} after v2 ownership transfer")
        if self.store.ledger.head() != ledger_head:
            raise GuardViolation("ledger changed during refinement anchor reconciliation")

    def abandon_uncommitted_anchor_write(self, *, reason):
        if self.anchor is None:
            raise GuardViolation("refinement lineage has no authority anchor")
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
        from ..compiled.package import _sources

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
            "main": old_state.data["main"],
            "checker": checker_ref.to_dict(), "envelope": dict(ROOT_ENVELOPE),
            "objective": {"fields": list(OBJECTIVE), "ordering": "lexicographic-strict"},
            "refs": refs_list,
        }, "adopt:" + lineage)
        return self.inspect()

    def _emit(self, kind, payload, key):
        self._sync_anchor()
        head = self.store.ledger.head()
        previous = {"seq": head.seq, "event_hash": head.event_hash}
        event_id = str(uuid.uuid4())
        recorded_at = _utc_now()
        if head.seq:
            last = self.store.ledger.event(head.seq)
            if recorded_at < last.recorded_at:
                recorded_at = last.recorded_at
        command_key = "refine:" + key
        event_data = _event_record(event_id, kind, payload, recorded_at, command_key)
        self.anchor.begin({"previous": previous, "event": event_data})
        self._hooks["event"] = event_data
        try:
            result = self.store.ledger.append(kind, payload, command_key=command_key, producer="local-refinery/2")
        finally:
            self._hooks.pop("event", None)
        self.anchor.finish(result.event)
        return result.event

    def inspect(self):
        state = self.record("state")
        self._sync_anchor()
        return {**state.data, "version": state.version, "repo_id": self.repo.identity["repo_id"],
                "ledger_head": {"seq": self.store.ledger.head().seq,
                                "event_hash": self.store.ledger.head().event_hash},
                "anchor": str(self.anchor.path)}
