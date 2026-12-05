"""Anchored post-adoption development evidence for untrusted refinement controllers.

After v2 adoption every ledger event must be pre-registered in the independent authority anchor.
The frozen compiler/evaluator write through ``store.graph`` and ``store.plane``; this module gives
them a store whose ledger write-ahead anchors each *new* event, preserving the frozen event kind,
payload, command key and default producer. It admits only the closed set of development compile
and evaluation events. Confirmation, epoch, lab, refinement, lever, assertion, retraction,
cancellation and invalidation writes are refused, so controller code cannot gain release authority
or a confirmation look through it.
"""

from __future__ import annotations

import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from .. import canonical
from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH
from ..errors import GuardViolation
from ..ledger import Ledger

_HEX = "[0-9a-f]{64}"
_ENTITY = re.compile(
    rf"^(?:binding/(Package|MeasurementInput|Dataset|Environment|Evaluator|Output)"
    rf"|numeric/(CoreIR|CompilerConfig|CompilerSource|RuntimeSource|CompileEnvironment|NumericWeights"
    rf"|LoweringCertificate))/{_HEX}$"
)
_COMPILE = re.compile(rf"^numeric/compile/{_HEX}$")
_EVALUATE = re.compile(r"^binding/evaluate/([0-9a-f-]{36})$")
_DEVELOPMENT = re.compile(rf"^binding:v1:development:({_HEX})$")
_LIFECYCLE = {"RunAllocated": ":alloc", "AttemptStarted": ":start",
              "AttemptFinished": ":result", "RunFinished": ":finish"}
EVIDENCE_KINDS = frozenset({"EntityDeclared", "RelationAsserted", "RunProposed", *_LIFECYCLE})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _development_run(run_id, *, view, ledger) -> None:
    if type(run_id) is not str:
        raise GuardViolation("evidence run identity is malformed")
    subject = view.subject("run/" + run_id)
    proposed = None if subject is None else ledger.event(subject.created_seq)
    if proposed is None or proposed.kind != "RunProposed" or not _DEVELOPMENT.match(proposed.command_key or ""):
        raise GuardViolation("post-adoption evidence may only advance development binding runs")


def admit_evidence(kind, payload, command_key, *, caused_by=(), supersedes=(), effective_at=None,
                   view, ledger, artifacts) -> None:
    """Raise unless one new event is frozen development compile/evaluation evidence."""
    if kind not in EVIDENCE_KINDS or type(payload) is not dict or type(command_key) is not str:
        raise GuardViolation(f"{kind} is not admissible post-adoption development evidence")
    if tuple(caused_by) or tuple(supersedes) or effective_at is not None:
        raise GuardViolation("post-adoption evidence cannot carry causal, superseding or effective-time links")
    if kind == "EntityDeclared":
        match = _ENTITY.match(str(payload.get("entity_id")))
        if (match is None or command_key != payload["entity_id"]
                or payload.get("entity_kind") != (match.group(1) or match.group(2))):
            raise GuardViolation("post-adoption entity is not a frozen compile/evaluation identity")
        return
    if kind == "RelationAsserted":
        relation, relation_kind = str(payload.get("relation_id")), payload.get("relation_kind")
        if command_key != relation:
            raise GuardViolation("post-adoption relation key must equal its frozen relation identity")
        if _COMPILE.match(relation) and relation_kind == "Derive":
            return
        evaluated = _EVALUATE.match(relation)
        if evaluated and relation_kind == "Evaluate":
            _development_run(evaluated.group(1), view=view, ledger=ledger)
            return
        raise GuardViolation("post-adoption relation is not a frozen compile or development evaluation")
    if kind == "RunProposed":
        development = _DEVELOPMENT.match(command_key)
        if development is None or payload.get("epoch_id") != EPOCH:
            raise GuardViolation("post-adoption runs must be binding-v1 development occurrences")
        spec = artifacts.read_json(ArtifactRef.from_dict(payload["spec"]), schema="binding.run/1")
        if spec.get("partition") != "development" or canonical.digest(spec.get("occurrence")) != development.group(1):
            raise GuardViolation("post-adoption run spec is not the keyed development occurrence")
        return
    run_id = payload.get("run_id")
    if command_key != f"{run_id}{_LIFECYCLE[kind]}":
        raise GuardViolation("post-adoption run lifecycle key differs from the frozen evaluator key")
    _development_run(run_id, view=view, ledger=ledger)


def replay_record(kind, payload, *, caused_by, supersedes, effective_at, command_key, producer):
    """Return the exact anchor record a ledger append with these arguments must reproduce."""
    return {"kind": kind, "payload": canonical.decode_canonical(canonical.encode(payload)),
            "effective_at": effective_at, "caused_by": list(caused_by), "supersedes": list(supersedes),
            "command_key": command_key, "producer": producer}


class _AnchoredTxn:
    def __init__(self, ledger, txn):
        self._ledger, self._txn = ledger, txn
        self.intent = None
        self.written = None

    @property
    def view(self):
        return self._txn.view

    @property
    def poisoned(self):
        return self._txn.poisoned

    def append(self, kind, payload, *, caused_by=(), supersedes=(), effective_at=None,
               command_key=None, producer=None):
        ledger = self._ledger
        if command_key is None:
            raise GuardViolation("post-adoption evidence requires a replayable idempotency key")
        connection = ledger._connection()
        if connection.execute("SELECT 1 FROM events WHERE command_key = ?", (command_key,)).fetchone():
            return self._txn.append(kind, payload, caused_by=caused_by, supersedes=supersedes,
                                    effective_at=effective_at, command_key=command_key, producer=producer)
        if self.intent is not None:
            raise GuardViolation("an anchored evidence transaction commits at most one new event")
        if producer is not None and producer != ledger.producer:
            raise GuardViolation("post-adoption evidence must use the ledger's replayable producer")
        admit_evidence(kind, payload, command_key, caused_by=caused_by, supersedes=supersedes,
                       effective_at=effective_at, view=self._txn.view, ledger=ledger,
                       artifacts=ledger.evidence_artifacts)
        anchor = ledger.evidence_anchor
        state = anchor.snapshot()
        head = ledger.head()
        previous = {"seq": head.seq, "event_hash": head.event_hash}
        if state["pending"] is not None:
            raise GuardViolation("another anchored lineage event is pending; reopen the refinery to reconcile")
        if state["head"] != previous:
            raise GuardViolation("ledger differs from the refinement anchor; reopen to reconcile")
        recorded_at = _utc_now()
        if head.seq:
            recorded_at = max(recorded_at, ledger.event(head.seq).recorded_at)
        record = {"event_id": str(uuid.uuid4()), "recorded_at": recorded_at, **replay_record(
            kind, payload, caused_by=caused_by, supersedes=supersedes, effective_at=effective_at,
            command_key=command_key, producer=ledger.producer if producer is None else producer)}
        intent = {"previous": previous, "event": record}
        anchor.begin(intent)
        self.intent = intent
        ledger.evidence_hook["event"] = record
        try:
            result = self._txn.append(kind, payload, caused_by=caused_by, supersedes=supersedes,
                                      effective_at=effective_at, command_key=command_key, producer=producer)
            if result.replayed or result.event.event_id != record["event_id"]:
                raise GuardViolation("anchored evidence append did not create its pre-registered event")
        except BaseException:
            anchor.abandon_uncommitted("anchored evidence append failed before commit", observed_head=previous)
            self.intent = None
            raise
        finally:
            ledger.evidence_hook.pop("event", None)
        self.written = result.event
        return result


class AnchoredLedger(Ledger):
    """A second connection to the adopted ledger whose new writes are anchor write-ahead events."""

    @classmethod
    def attach(cls, store, anchor):
        hook = {}

        def hooked(field):
            def value():
                if "event" not in hook:
                    raise GuardViolation("anchored evidence ledger writes only pre-anchored events")
                return hook["event"][field]
            return value

        ledger = cls.open(store.ledger.path, registry=store.registry,
                          clock=hooked("recorded_at"), id_factory=hooked("event_id"),
                          producer=store.ledger.producer)
        ledger.evidence_hook, ledger.evidence_anchor, ledger.evidence_artifacts = hook, anchor, store.artifacts
        return ledger

    @contextmanager
    def transact(self):
        anchored = None
        try:
            with super().transact() as txn:
                anchored = _AnchoredTxn(self, txn)
                yield anchored
        except BaseException:
            if anchored is not None and anchored.intent is not None:
                self._settle(anchored.intent)
            raise
        if anchored.intent is not None:
            event = self.event_by_id(anchored.intent["event"]["event_id"])
            if event is None:
                raise GuardViolation("committed anchored evidence event is missing from the ledger")
            self.evidence_anchor.finish_committed(event, self)

    def _settle(self, intent):
        settle_intent(self, super().transact, self.evidence_anchor, intent)


def settle_intent(ledger, transact, anchor, intent) -> None:
    """After an aborted or failed commit, finish, abandon or (if ambiguous) keep an anchor intent.

    Runs under a fresh ledger write lock. Any failure leaves the durable intent in place, which
    the next ``Refinery.open`` reconciles exactly once or refuses as ambiguous.
    """
    try:
        with transact():
            event = ledger.event_by_id(intent["event"]["event_id"])
            head = ledger.head()
            if event is not None:
                anchor.finish_committed(event, ledger)
            elif {"seq": head.seq, "event_hash": head.event_hash} == intent["previous"]:
                anchor.abandon_uncommitted("anchored transaction rolled back before commit",
                                           observed_head=intent["previous"])
    except Exception:
        pass
