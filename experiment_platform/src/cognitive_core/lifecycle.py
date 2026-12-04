"""Epoch, run and attempt lifecycle: guarded event kinds and the ControlPlane command API.

State machines (every transition is one ledger event whose ``decide`` runs inside the
same ``BEGIN IMMEDIATE`` transaction that appends it; ``expected_version`` is a
compare-and-set against the authoritative ``subject_state`` row, never a projection)::

    run:      proposed -> allocated -> running -> attempt_finished -> completed | failed | censored
                  \\-> cancelled   \\-> cancelled      ^------ retry (start_attempt) ------'
              completed | failed | censored -> invalidated   (supersedes the finish event)
    attempt:  running -> finished(outcome)
    epoch:    active -> superseded   (EpochSucceeded: opens ordinal n+1 and supersedes n in one event)

A *run occurrence* (``run/<uuid>``) is distinct from its *attempts* (``attempt/<run>/<n>``)
and from the immutable spec/epoch artifacts it is bound to; proposing the same spec twice
creates two independent runs. Failed, timed-out, killed and censored attempts are kept.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

from . import canonical
from .artifacts import ArtifactRef, ArtifactStore
from .errors import GuardViolation, IllegalTransition, InvalidPayload, SubjectNotFound
from .kinds import EventKind, EventMeta, KindRegistry, PutEntity, PutSubject, StateView, SubjectState
from .ledger import AppendResult, Ledger
from .payloads import exact as _exact
from .payloads import identifier as _identifier
from .payloads import mapping as _mapping
from .payloads import plain as _plain
from .payloads import positive_int as _positive_int
from .payloads import ref as _ref
from .payloads import text as _text
from .requirements import RequirementCommands
from .trust import require_supported

COMPONENTS = ("spec", "oracle", "evaluator", "generator", "decision_rule")
OUTCOMES = ("completed", "failed", "timed_out", "killed", "censored")
FINISHED_RUN_STATES = ("completed", "failed", "censored")
EPOCH_SCHEMA = "cognitive_core.epoch/1"

_RUN_NAMESPACE = uuid.UUID("7c0e5a1e-4b6f-4f0e-9a52-6d0a1c0a11ce")
_LINEAGE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_COST_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_COST_KEYS = 32


# --- payload validation helpers ------------------------------------------------------------------


def validate_cost(cost: Any) -> dict[str, int]:
    """Costs are integer resource counters (for example ``wall_ms``, ``tokens``); never floats."""
    if type(cost) is not dict or len(cost) > _MAX_COST_KEYS:
        raise InvalidPayload(f"cost must be an object of at most {_MAX_COST_KEYS} counters")
    for key, value in cost.items():
        if type(key) is not str or not _COST_KEY_RE.match(key):
            raise InvalidPayload(f"cost key {key!r} must match {_COST_KEY_RE.pattern}")
        if type(value) is not int or not 0 <= value <= canonical.MAX_SAFE_INT:
            raise InvalidPayload(f"cost[{key!r}] must be an integer between 0 and {canonical.MAX_SAFE_INT}")
    return dict(cost)


def _failure(value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    _exact(value, ("code", "message"), "failure")
    _identifier(value["code"], "failure code")
    _text(value["message"], "failure message")
    return dict(value)


# --- views ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochView:
    epoch_id: str
    lineage: str
    ordinal: int
    state: str
    version: int
    artifact: ArtifactRef
    components: dict[str, ArtifactRef]
    predecessor: dict[str, Any] | None
    authorized_by: str
    superseded_by: str | None

    @classmethod
    def from_subject(cls, subject: SubjectState) -> "EpochView":
        d = subject.data
        return cls(
            d["epoch_id"], d["lineage"], d["ordinal"], subject.state, subject.version,
            ArtifactRef.from_dict(d["artifact"]),
            {name: ArtifactRef.from_dict(ref) for name, ref in d["components"].items()},
            d["predecessor"], d["authorized_by"], d["superseded_by"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class RunView:
    run_id: str
    state: str
    version: int
    spec: ArtifactRef
    epoch_id: str
    epoch_digest: str
    trust_profile: dict[str, Any]
    campaign_id: str | None
    iteration: int | None
    attempts: int
    live_attempt: str | None
    last_outcome: str | None
    final_outcome: str | None
    total_cost: dict[str, int]
    allocation: dict[str, Any] | None
    cancellation: dict[str, Any] | None
    previous_state: str | None
    invalidation: dict[str, Any] | None
    finish_event_id: str | None
    created_seq: int

    @classmethod
    def from_subject(cls, subject: SubjectState) -> "RunView":
        d = subject.data
        return cls(
            d["run_id"], subject.state, subject.version, ArtifactRef.from_dict(d["spec"]), d["epoch_id"],
            d["epoch_digest"], d["trust_profile"], d["campaign_id"], d["iteration"], d["attempts"], d["live_attempt"],
            d["last_outcome"], d["final_outcome"], d["total_cost"], d["allocation"], d["cancellation"],
            d["previous_state"], d["invalidation"], d["finish_event_id"], subject.created_seq,
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class AttemptView:
    attempt_id: str
    run_id: str
    number: int
    state: str
    version: int
    retry_reason: str | None
    started_at: str
    outcome: str | None
    cost: dict[str, int]
    result: ArtifactRef | None
    failure: dict[str, str] | None

    @classmethod
    def from_subject(cls, subject: SubjectState) -> "AttemptView":
        d = subject.data
        return cls(
            subject.subject_id, d["run_id"], d["number"], subject.state, subject.version, d["retry_reason"],
            d["started_at"], d["outcome"], d["cost"],
            None if d["result"] is None else ArtifactRef.from_dict(d["result"]), d["failure"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class CommandResult:
    """``event`` is the original event (also on a replay); ``subject`` is the authoritative state of its stream
    read inside the same transaction, so after a replay it may be newer than the event that created it."""

    event: Any
    replayed: bool
    subject: SubjectState | None

    @property
    def run_id(self) -> str | None:
        return self.event.payload.get("run_id")


# --- epoch ---------------------------------------------------------------------------------------


def epoch_document(lineage: str, ordinal: int, predecessor: Mapping[str, Any] | None, components: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "cognitive_core.epoch", "version": 1, "lineage": lineage, "ordinal": ordinal,
        "predecessor": None if predecessor is None else dict(predecessor),
        "components": {name: _plain(components[name]) for name in COMPONENTS},
    }


def _epoch_fields(payload: Any) -> None:
    _text(payload["epoch_id"], "epoch_id", 256)
    _identifier(payload["lineage"], "lineage")
    if not _LINEAGE_RE.match(payload["lineage"]):
        raise InvalidPayload(f"lineage must match {_LINEAGE_RE.pattern}")
    _positive_int(payload["ordinal"], "ordinal")
    _ref(payload["artifact"], "artifact")
    comps = payload["components"]
    if type(comps) is not dict or set(comps) != set(COMPONENTS):
        raise InvalidPayload(f"components must have exactly the keys {sorted(COMPONENTS)}")
    for name in COMPONENTS:
        _ref(comps[name], f"components.{name}")
    _text(payload["authorized_by"], "authorized_by", 128)


def _epoch_opened_validate(payload: Any) -> None:
    _exact(payload, ("epoch_id", "lineage", "ordinal", "artifact", "components", "predecessor", "authorized_by"), "EpochOpened")
    _epoch_fields(payload)
    if payload["ordinal"] != 1 or payload["predecessor"] is not None:
        raise InvalidPayload("EpochOpened starts a lineage: ordinal must be 1 and predecessor null")


def _epoch_id(lineage: str, ordinal: int) -> str:
    return f"epoch/{lineage}/{ordinal}"


_EPOCH_DATA_KEYS = ("epoch_id", "lineage", "ordinal", "artifact", "components", "predecessor", "authorized_by")


def _epoch_opened_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    epoch_id = _epoch_id(payload["lineage"], payload["ordinal"])
    if payload["epoch_id"] != epoch_id:
        raise GuardViolation(f"epoch_id must be {epoch_id!r}")
    view.require_absent(epoch_id)
    data = {key: payload[key] for key in _EPOCH_DATA_KEYS} | {"superseded_by": None}
    return [
        PutSubject(epoch_id, "epoch", "active", data, expected_version=0),
        PutEntity(epoch_id, "Epoch", {"artifact_digest": payload["artifact"]["digest"]}),
    ]


def _epoch_succeeded_validate(payload: Any) -> None:
    _exact(
        payload,
        ("epoch_id", "lineage", "ordinal", "artifact", "components", "predecessor", "expected_version", "authorized_by", "reason"),
        "EpochSucceeded",
    )
    _epoch_fields(payload)
    if payload["ordinal"] < 2:
        raise InvalidPayload("EpochSucceeded continues a lineage: ordinal must be at least 2")
    _exact(payload["predecessor"], ("epoch_id", "digest"), "EpochSucceeded predecessor")
    _text(payload["predecessor"]["epoch_id"], "predecessor.epoch_id", 256)
    if type(payload["predecessor"]["digest"]) is not str or not _DIGEST_RE.match(payload["predecessor"]["digest"]):
        raise InvalidPayload("predecessor.digest must be 64 lowercase hex characters")
    _positive_int(payload["expected_version"], "expected_version")
    _text(payload["reason"], "reason")


def _epoch_succeeded_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    """One event, two guarded writes: the predecessor leaves ``active`` (compare-and-set) as the successor
    becomes ``active``, so a lineage can never have zero or two active epochs."""
    lineage, ordinal = payload["lineage"], payload["ordinal"]
    epoch_id = _epoch_id(lineage, ordinal)
    if payload["epoch_id"] != epoch_id:
        raise GuardViolation(f"epoch_id must be {epoch_id!r}")
    predecessor_id = _epoch_id(lineage, ordinal - 1)
    if payload["predecessor"]["epoch_id"] != predecessor_id:
        raise GuardViolation(
            f"predecessor must be {predecessor_id!r}, the epoch before ordinal {ordinal} of lineage {lineage!r}"
        )
    previous = view.require_subject(
        predecessor_id, expected_version=payload["expected_version"], states=("active",), subject_kind="epoch"
    )
    if previous.data["artifact"]["digest"] != payload["predecessor"]["digest"]:
        raise GuardViolation(
            f"predecessor digest {payload['predecessor']['digest']} does not match the digest "
            f"{previous.data['artifact']['digest']} of {predecessor_id}"
        )
    if all(previous.data["components"][name]["digest"] == payload["components"][name]["digest"] for name in COMPONENTS):
        raise GuardViolation("a successor epoch must change at least one component; nothing scientific changed")
    view.require_absent(epoch_id)
    data = {key: payload[key] for key in _EPOCH_DATA_KEYS} | {"superseded_by": None}
    return [
        PutSubject(predecessor_id, "epoch", "superseded", previous.data | {"superseded_by": epoch_id}, previous.version),
        PutSubject(epoch_id, "epoch", "active", data, expected_version=0),
        PutEntity(epoch_id, "Epoch", {"artifact_digest": payload["artifact"]["digest"]}),
    ]


def _epoch_refs(payload: Any) -> list[ArtifactRef]:
    return [_ref(payload["artifact"], "artifact"), *(_ref(payload["components"][n], n) for n in COMPONENTS)]


# --- run -----------------------------------------------------------------------------------------


def _run_subject(run_id: str) -> str:
    return f"run/{run_id}"


def _attempt_subject(run_id: str, number: int) -> str:
    return f"attempt/{run_id}/{number}"


def _run_stream(payload: Any) -> str:
    return _run_subject(payload["run_id"])


def _require_run(view: StateView, payload: Any, states: Sequence[str]) -> SubjectState:
    return view.require_subject(
        _run_subject(payload["run_id"]), expected_version=payload["expected_version"], states=states, subject_kind="run"
    )


def _with(data: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
    updated = dict(data)
    updated.update(changes)
    return updated


def _run_proposed_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "spec", "epoch_id", "epoch_digest", "trust_profile", "campaign_id", "iteration"), "RunProposed")
    _identifier(payload["run_id"], "run_id")
    _ref(payload["spec"], "spec")
    _text(payload["epoch_id"], "epoch_id", 256)
    if type(payload["epoch_digest"]) is not str or not _DIGEST_RE.match(payload["epoch_digest"]):
        raise InvalidPayload("epoch_digest must be 64 lowercase hex characters")
    require_supported(payload["trust_profile"])
    campaign, iteration = payload["campaign_id"], payload["iteration"]
    if campaign is not None:
        _identifier(campaign, "campaign_id")
        if type(iteration) is not int or iteration < 0:
            raise InvalidPayload("iteration must be a non-negative integer when campaign_id is set")
    elif iteration is not None:
        raise InvalidPayload("campaign_id is required when iteration is set")


def _run_proposed_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    epoch = view.require_subject(payload["epoch_id"], states=("active",), subject_kind="epoch")
    if epoch.data["artifact"]["digest"] != payload["epoch_digest"]:
        raise GuardViolation(
            f"epoch_digest {payload['epoch_digest']} does not match the digest {epoch.data['artifact']['digest']} of {epoch.subject_id}"
        )
    subject_id = _run_subject(payload["run_id"])
    view.require_absent(subject_id)
    data = {
        "run_id": payload["run_id"], "spec": payload["spec"], "epoch_id": payload["epoch_id"],
        "epoch_digest": payload["epoch_digest"], "trust_profile": payload["trust_profile"],
        "campaign_id": payload["campaign_id"], "iteration": payload["iteration"],
        "attempts": 0, "live_attempt": None, "last_outcome": None, "final_outcome": None, "total_cost": {},
        "allocation": None, "cancellation": None, "previous_state": None, "invalidation": None,
        "finish_event_id": None,
    }
    return [
        PutSubject(subject_id, "run", "proposed", data, expected_version=0),
        PutEntity(subject_id, "Run", {"epoch_id": payload["epoch_id"], "epoch_digest": payload["epoch_digest"]}),
    ]


def _run_allocated_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version", "allocation"), "RunAllocated")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")
    if type(payload["allocation"]) is not dict:
        raise InvalidPayload("allocation must be an object")


def _run_allocated_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, ("proposed",))
    return [PutSubject(run.subject_id, "run", "allocated", _with(run.data, allocation=payload["allocation"]), run.version)]


def _attempt_started_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version", "retry_reason"), "AttemptStarted")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")
    if payload["retry_reason"] is not None:
        _text(payload["retry_reason"], "retry_reason")


def _attempt_started_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, ("allocated", "attempt_finished"))
    if run.data["last_outcome"] == "completed":
        raise IllegalTransition(f"run {payload['run_id']} already has a completed attempt; finish the run instead of retrying")
    number = run.data["attempts"] + 1
    if number > 1 and payload["retry_reason"] is None:
        raise InvalidPayload(f"retry_reason is required to start attempt {number}")
    if number == 1 and payload["retry_reason"] is not None:
        raise InvalidPayload("retry_reason is only valid for attempts after the first")
    attempt_id = _attempt_subject(payload["run_id"], number)
    attempt = {
        "run_id": payload["run_id"], "number": number, "retry_reason": payload["retry_reason"],
        "started_at": meta.recorded_at, "started_event_id": meta.event_id, "outcome": None, "cost": {},
        "result": None, "failure": None, "finished_event_id": None,
    }
    return [
        PutSubject(run.subject_id, "run", "running", _with(run.data, attempts=number, live_attempt=attempt_id), run.version),
        PutSubject(attempt_id, "attempt", "running", attempt, expected_version=0),
        # Registered so graph relations (Evaluate.attempt) can bind it and be checked against its epoch.
        PutEntity(attempt_id, "Attempt", {"run_id": payload["run_id"], "epoch_id": run.data["epoch_id"], "number": number}),
    ]


def _attempt_finished_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version", "attempt_number", "outcome", "cost", "result", "failure"), "AttemptFinished")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")
    _positive_int(payload["attempt_number"], "attempt_number")
    if payload["outcome"] not in OUTCOMES:
        raise InvalidPayload(f"outcome must be one of {list(OUTCOMES)}")
    validate_cost(payload["cost"])
    if payload["result"] is not None:
        _ref(payload["result"], "result")
    failure = _failure(payload["failure"])
    if payload["outcome"] == "completed" and failure is not None:
        raise InvalidPayload("a completed attempt must not carry a failure record")
    if payload["outcome"] != "completed" and failure is None:
        raise InvalidPayload(f"a {payload['outcome']} attempt requires a failure record (code and message)")


def _add_costs(left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, int]:
    total = dict(left)
    for key, value in right.items():
        total[key] = total.get(key, 0) + value
        if total[key] > canonical.MAX_SAFE_INT:
            raise GuardViolation(f"total cost {key!r} would exceed {canonical.MAX_SAFE_INT}")
    return dict(sorted(total.items()))


def _attempt_finished_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, ("running",))
    attempt_id = _attempt_subject(payload["run_id"], payload["attempt_number"])
    if run.data["live_attempt"] != attempt_id:
        raise GuardViolation(f"attempt {payload['attempt_number']} is not the live attempt of run {payload['run_id']} ({run.data['live_attempt']})")
    attempt = view.require_subject(attempt_id, states=("running",), subject_kind="attempt")
    finished = _with(
        attempt.data, outcome=payload["outcome"], cost=payload["cost"], result=payload["result"],
        failure=payload["failure"], finished_event_id=meta.event_id,
    )
    run_data = _with(
        run.data, live_attempt=None, last_outcome=payload["outcome"], total_cost=_add_costs(run.data["total_cost"], payload["cost"])
    )
    return [
        PutSubject(run.subject_id, "run", "attempt_finished", run_data, run.version),
        PutSubject(attempt_id, "attempt", "finished", finished, attempt.version),
    ]


def final_run_state(outcome: str) -> str:
    """The terminal run state implied by the last attempt's outcome; timeouts and kills are failures."""
    return outcome if outcome in ("completed", "censored") else "failed"


def _run_finished_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version"), "RunFinished")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")


def _run_finished_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, ("attempt_finished",))
    outcome = run.data["last_outcome"]
    state = final_run_state(outcome)
    data = _with(run.data, final_outcome=outcome, finish_event_id=meta.event_id)
    return [PutSubject(run.subject_id, "run", state, data, run.version)]


def _run_cancelled_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version", "reason"), "RunCancelled")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")
    _text(payload["reason"], "reason")


def _run_cancelled_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, ("proposed", "allocated"))
    data = _with(run.data, cancellation={"reason": payload["reason"], "event_id": meta.event_id})
    return [PutSubject(run.subject_id, "run", "cancelled", data, run.version)]


def _run_invalidated_validate(payload: Any) -> None:
    _exact(payload, ("run_id", "expected_version", "reason", "authority"), "RunInvalidated")
    _identifier(payload["run_id"], "run_id")
    _positive_int(payload["expected_version"], "expected_version")
    _text(payload["reason"], "reason")
    _text(payload["authority"], "authority", 256)


def _run_invalidated_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    run = _require_run(view, payload, FINISHED_RUN_STATES)
    if meta.supersedes != (run.data["finish_event_id"],):
        raise GuardViolation(f"RunInvalidated must supersede exactly the run's finish event {run.data['finish_event_id']}")
    data = _with(
        run.data, previous_state=run.state, invalidation={"reason": payload["reason"], "authority": payload["authority"]}
    )
    return [PutSubject(run.subject_id, "run", "invalidated", data, run.version)]


def _spec_refs(payload: Any) -> list[ArtifactRef]:
    return [_ref(payload["spec"], "spec")]


def _result_refs(payload: Any) -> list[ArtifactRef]:
    return [] if payload["result"] is None else [_ref(payload["result"], "result")]


def register(registry: KindRegistry) -> None:
    registry.register(EventKind("EpochOpened", 1, _epoch_opened_validate, lambda p: p["epoch_id"], _epoch_opened_decide, _epoch_refs))
    registry.register(EventKind("EpochSucceeded", 1, _epoch_succeeded_validate, lambda p: p["epoch_id"], _epoch_succeeded_decide, _epoch_refs))
    registry.register(EventKind("RunProposed", 1, _run_proposed_validate, _run_stream, _run_proposed_decide, _spec_refs))
    registry.register(EventKind("RunAllocated", 1, _run_allocated_validate, _run_stream, _run_allocated_decide))
    registry.register(EventKind("AttemptStarted", 1, _attempt_started_validate, _run_stream, _attempt_started_decide))
    registry.register(EventKind("AttemptFinished", 1, _attempt_finished_validate, _run_stream, _attempt_finished_decide, _result_refs))
    registry.register(EventKind("RunFinished", 1, _run_finished_validate, _run_stream, _run_finished_decide))
    registry.register(EventKind("RunCancelled", 1, _run_cancelled_validate, _run_stream, _run_cancelled_decide))
    registry.register(EventKind("RunInvalidated", 1, _run_invalidated_validate, _run_stream, _run_invalidated_decide))


# --- ControlPlane --------------------------------------------------------------------------------


class ControlPlane(RequirementCommands):
    """Commands and authoritative reads. Every command requires an idempotency key; ``expected_version``
    is a compare-and-set against the guarded subject, evaluated in the appending transaction."""

    def __init__(self, ledger: Ledger, artifacts: ArtifactStore) -> None:
        self.ledger = ledger
        self.artifacts = artifacts

    # -- helpers --

    def _command(
        self, kind: str, payload: dict[str, Any], key: str | None, *, caused_by: Sequence[str] = (), supersedes: Sequence[str] = ()
    ) -> CommandResult:
        if key is None:
            raise InvalidPayload("idempotency_key is required for every command")
        with self.ledger.transact() as txn:
            result: AppendResult = txn.append(kind, payload, caused_by=caused_by, supersedes=supersedes, command_key=key)
            subject = txn.view.subject(result.event.stream_id)
        return CommandResult(result.event, result.replayed, subject)

    def _require_artifact(self, ref: Any, name: str) -> ArtifactRef:
        if not isinstance(ref, ArtifactRef):
            raise InvalidPayload(f"{name} must be an ArtifactRef")
        self.artifacts.verify(ref)
        return ref

    def run_id_for(self, idempotency_key: str) -> str:
        """Run occurrence ids derive from (store, idempotency key): a retried proposal is the same run,
        a new key is a new, independent occurrence even for an identical spec."""
        return str(uuid.uuid5(_RUN_NAMESPACE, f"{self.ledger.meta()['store_id']}\n{idempotency_key}"))

    # -- epochs --

    def _check_components(self, components: Mapping[str, ArtifactRef]) -> None:
        if type(components) is not dict and not isinstance(components, Mapping):
            raise InvalidPayload("components must be a mapping")
        if set(components) != set(COMPONENTS):
            raise InvalidPayload(f"components must have exactly the keys {sorted(COMPONENTS)}")
        for name in COMPONENTS:
            self._require_artifact(components[name], f"components.{name}")

    def open_epoch(
        self, lineage: str, components: Mapping[str, ArtifactRef], *, authorized_by: str, idempotency_key: str
    ) -> CommandResult:
        _identifier(lineage, "lineage")
        if not _LINEAGE_RE.match(lineage):
            raise InvalidPayload(f"lineage must match {_LINEAGE_RE.pattern}")
        self._check_components(components)
        document = self.artifacts.put_json(epoch_document(lineage, 1, None, components), schema=EPOCH_SCHEMA)
        payload = {
            "epoch_id": _epoch_id(lineage, 1), "lineage": lineage, "ordinal": 1, "artifact": document.to_dict(),
            "components": {name: components[name].to_dict() for name in COMPONENTS}, "predecessor": None,
            "authorized_by": authorized_by,
        }
        return self._command("EpochOpened", payload, idempotency_key)

    def succeed_epoch(
        self,
        epoch_id: str,
        components: Mapping[str, ArtifactRef],
        *,
        expected_version: int,
        authorized_by: str,
        reason: str,
        idempotency_key: str,
    ) -> CommandResult:
        """Scientific change: freeze ``components`` as the next immutable epoch and supersede ``epoch_id``.
        The predecessor's digest, its runs and every result bound to it are left exactly as they were."""
        previous = self.epoch(epoch_id)
        self._check_components(components)
        predecessor = {"epoch_id": previous.epoch_id, "digest": previous.artifact.digest}
        ordinal = previous.ordinal + 1
        document = self.artifacts.put_json(epoch_document(previous.lineage, ordinal, predecessor, components), schema=EPOCH_SCHEMA)
        payload = {
            "epoch_id": _epoch_id(previous.lineage, ordinal), "lineage": previous.lineage, "ordinal": ordinal,
            "artifact": document.to_dict(), "components": {name: components[name].to_dict() for name in COMPONENTS},
            "predecessor": predecessor, "expected_version": expected_version, "authorized_by": authorized_by, "reason": reason,
        }
        return self._command("EpochSucceeded", payload, idempotency_key)

    def epoch(self, epoch_id: str) -> EpochView:
        subject = self.ledger.subject(epoch_id)
        if subject is None or subject.subject_kind != "epoch":
            raise SubjectNotFound(f"epoch {epoch_id!r} does not exist")
        return EpochView.from_subject(subject)

    def epochs(self) -> list[EpochView]:
        return [EpochView.from_subject(s) for s in self.ledger.subjects("epoch/")]

    # -- runs --

    def propose_run(
        self, spec: ArtifactRef, epoch_id: str, *, idempotency_key: str, campaign_id: str | None = None, iteration: int | None = None
    ) -> CommandResult:
        epoch = self.epoch(epoch_id)
        self._require_artifact(spec, "spec")
        payload = {
            "run_id": self.run_id_for(idempotency_key), "spec": spec.to_dict(), "epoch_id": epoch_id,
            "epoch_digest": epoch.artifact.digest, "trust_profile": require_supported(self.ledger.meta()["trust_profile"]),
            "campaign_id": campaign_id, "iteration": iteration,
        }
        return self._command("RunProposed", payload, idempotency_key)

    def allocate_run(self, run_id: str, *, expected_version: int, allocation: Mapping[str, Any], idempotency_key: str) -> CommandResult:
        return self._command(
            "RunAllocated",
            {"run_id": run_id, "expected_version": expected_version, "allocation": _mapping(allocation, "allocation")},
            idempotency_key,
        )

    def start_attempt(
        self, run_id: str, *, expected_version: int, idempotency_key: str, retry_reason: str | None = None
    ) -> CommandResult:
        payload = {"run_id": run_id, "expected_version": expected_version, "retry_reason": retry_reason}
        return self._command("AttemptStarted", payload, idempotency_key)

    def finish_attempt(
        self,
        run_id: str,
        *,
        expected_version: int,
        attempt_number: int,
        outcome: str,
        cost: Mapping[str, int],
        idempotency_key: str,
        result: ArtifactRef | None = None,
        failure: Mapping[str, str] | None = None,
    ) -> CommandResult:
        checked_cost = validate_cost(_mapping(cost, "cost"))
        if result is not None:
            self._require_artifact(result, "result")
        payload = {
            "run_id": run_id, "expected_version": expected_version, "attempt_number": attempt_number, "outcome": outcome,
            "cost": checked_cost, "result": None if result is None else result.to_dict(),
            "failure": None if failure is None else _mapping(failure, "failure"),
        }
        return self._command("AttemptFinished", payload, idempotency_key)

    def finish_run(self, run_id: str, *, expected_version: int, idempotency_key: str) -> CommandResult:
        return self._command("RunFinished", {"run_id": run_id, "expected_version": expected_version}, idempotency_key)

    def cancel_run(self, run_id: str, *, expected_version: int, reason: str, idempotency_key: str) -> CommandResult:
        return self._command(
            "RunCancelled", {"run_id": run_id, "expected_version": expected_version, "reason": reason}, idempotency_key
        )

    def invalidate_run(
        self, run_id: str, *, expected_version: int, reason: str, authority: str, idempotency_key: str
    ) -> CommandResult:
        run = self.run(run_id)
        links = [] if run.finish_event_id is None else [run.finish_event_id]
        payload = {"run_id": run_id, "expected_version": expected_version, "reason": reason, "authority": authority}
        return self._command("RunInvalidated", payload, idempotency_key, caused_by=links, supersedes=links)

    # -- reads (authoritative subject_state, not a projection) --

    def run(self, run_id: str) -> RunView:
        subject = self.ledger.subject(_run_subject(run_id))
        if subject is None or subject.subject_kind != "run":
            raise SubjectNotFound(f"run {run_id!r} does not exist")
        return RunView.from_subject(subject)

    def runs(self, *, campaign_id: str | None = None) -> list[RunView]:
        views = [RunView.from_subject(s) for s in self.ledger.subjects("run/")]
        if campaign_id is not None:
            views = [v for v in views if v.campaign_id == campaign_id]
        return sorted(views, key=lambda v: v.created_seq)

    def attempts(self, run_id: str) -> list[AttemptView]:
        self.run(run_id)
        views = [AttemptView.from_subject(s) for s in self.ledger.subjects(f"attempt/{run_id}/")]
        return sorted(views, key=lambda v: v.number)

    def campaign(self, campaign_id: str) -> dict[str, Any]:
        runs = sorted(self.runs(campaign_id=campaign_id), key=lambda v: (v.iteration, v.created_seq))
        known = {run.run_id for run in runs}
        outcomes: dict[str, int] = {}
        for subject in self.ledger.subjects("attempt/"):
            if subject.data["run_id"] in known and subject.data["outcome"] is not None:
                outcomes[subject.data["outcome"]] = outcomes.get(subject.data["outcome"], 0) + 1
        total: dict[str, int] = {}
        for run in runs:
            total = _add_costs(total, run.total_cost)
        return {
            "campaign_id": campaign_id,
            "next_iteration": 0 if not runs else max(run.iteration for run in runs) + 1,
            "runs": [
                {"iteration": r.iteration, "run_id": r.run_id, "state": r.state, "attempts": r.attempts,
                 "spec_digest": r.spec.digest, "epoch_digest": r.epoch_digest, "total_cost": r.total_cost}
                for r in runs
            ],
            "total_cost": total,
            "attempt_outcomes": dict(sorted(outcomes.items())),
            "failed_attempts": sum(outcomes.get(o, 0) for o in ("failed", "timed_out", "killed")),
            "censored_attempts": outcomes.get("censored", 0),
        }
