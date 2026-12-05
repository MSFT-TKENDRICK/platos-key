"""Trusted local evaluation entry points. Never load code named by a candidate or submission."""

import time
from collections.abc import Callable

from .. import canonical
from ..artifacts import ArtifactRef
from ..errors import ArtifactError, CanonicalError, GuardViolation, InvalidPayload
from . import controls
from .datasets import PLAN, dataset
from .epoch import DATA_SCHEMA, EPOCH, components, environment, register_epoch
from .events import Event
from .scoring import Unavailable, score

PREDICTIONS = "binding.predictions/1"
RECEIPT = "binding.receipt/1"
RUN = "binding.run/1"
Runner = Callable[[bytes, tuple[Event, ...]], object]


class TaskFailure(Exception):
    """A trusted adapter's explicit declaration of a task failure (zero, not missing)."""


def _entity(store, kind, ref):
    identity = f"binding/{kind}/{canonical.digest(ref.to_dict())}"
    store.graph.declare_entity(identity, kind, artifact=ref, idempotency_key=identity)
    return identity


def _slot(store, name, kind, ref, attrs):
    identity = "binding/v1/" + name
    store.graph.declare_entity(identity, kind, artifact=ref, attributes=attrs, idempotency_key=identity)


def _access(store, epoch, partition, nominee):
    if partition not in PLAN:
        raise InvalidPayload(f"unknown binding partition {partition!r}")
    generator = store.artifacts.read_json(epoch.components["generator"])
    expected = generator["dataset_ccj1_sha256"][partition]
    if partition == "confirmation":
        if nominee is None:
            raise GuardViolation("protocol-withheld confirmation requires a frozen nominee package")
        # A conflicting nominee loses at the ledger's unique command key, even across processes.
        _slot(store, "nomination", "FrozenNominee", nominee, {"epoch": epoch.artifact.to_dict()})
        _slot(store, "exposure", "ConfirmationExposure", epoch.components["generator"], {
            "nominee": nominee.to_dict(), "epoch": epoch.artifact.to_dict(), "dataset_digest": expected,
            "accessible": ["fixed episodes", "derivable labels", "result and counterexamples once scored"],
            "budget_used": 1, "budget_total": 1, "principal": "trusted-local-operator",
        })
    ref = store.artifacts.put_json(dataset(partition), schema=DATA_SCHEMA)
    if ref.digest != expected:
        raise GuardViolation("generated dataset differs from frozen partition commitment")
    _entity(store, "Dataset", ref)
    return ref


def access_dataset(store, partition: str, nominee: ArtifactRef | None = None) -> ArtifactRef:
    return _access(store, register_epoch(store), partition, nominee)


def _submission(store, source, bindings, episodes):
    try:
        doc = store.artifacts.read_json(source, schema=PREDICTIONS)
    except (ArtifactError, CanonicalError) as exc:
        return Unavailable("malformed", str(exc))
    if type(doc) is not dict or set(doc) != {"package", "epoch", "dataset", "episodes"}:
        return Unavailable("malformed", "expected package, epoch, dataset and episodes")
    if any(canonical.encode(doc[k]) != canonical.encode(bindings[k]) for k in ("package", "epoch", "dataset")):
        return Unavailable("binding_error", "submission does not match the authorized package, epoch and dataset")
    if type(doc["episodes"]) is not list:
        return Unavailable("malformed", "episodes must be an array")
    if len(doc["episodes"]) > episodes:
        return Unavailable("surplus", "more prediction episodes than planned")
    return doc["episodes"]


def _finalize(store, run_id):
    """Resume graph publication from the committed attempt, never by re-executing the package."""
    run = store.plane.run(run_id)
    if run.spec.schema != RUN or run.epoch_id != EPOCH or run.attempts != 1 or run.state == "invalidated":
        raise GuardViolation("not a live or finalized binding-v1 evaluation")
    attempt, = store.plane.attempts(run_id)
    ref = attempt.result
    if ref is None or ref.schema != RECEIPT:
        raise GuardViolation("attempt has no binding receipt")
    spec = store.artifacts.read_json(run.spec, schema=RUN)
    doc = store.artifacts.read_json(ref, schema=RECEIPT)
    if doc["run_id"] != run_id or doc["attempt"] != attempt.attempt_id or doc["bindings"] != spec["bindings"]:
        raise GuardViolation("receipt does not bind this run, attempt and exact input references")
    b = {k: ArtifactRef.from_dict(v) for k, v in spec["bindings"].items()}
    epoch = store.plane.epoch(EPOCH)
    lever, lever_ref = store.graph.ensure_null_lever_snapshot()
    if b["epoch"] != epoch.artifact or b["evaluator"] != epoch.components["evaluator"] or b["lever_snapshot"] != lever_ref:
        raise GuardViolation("receipt has an incompatible epoch, evaluator or lever snapshot")
    incidences = [
        ("in", "package", _entity(store, "Package", b["package"])),
        ("in", "evaluator", _entity(store, "Evaluator", b["evaluator"])), ("in", "evaluator_epoch", EPOCH),
        ("in", "dataset", _entity(store, "Dataset", b["dataset"])), ("in", "lever_snapshot", lever),
        ("in", "environment", _entity(store, "Environment", b["environment"])), ("in", "attempt", attempt.attempt_id),
        ("out", "output", _entity(store, "Output", ref)),
    ]
    identity = f"binding/evaluate/{run_id}"
    store.graph.assert_relation(identity, "Evaluate", incidences, attributes={"mode": spec["mode"]}, idempotency_key=identity)
    store.plane.finish_run(run_id, expected_version=4, idempotency_key=run_id + ":finish")
    return ref


def _finish(store, run_id, spec, report, cost):
    attempt, = store.plane.attempts(run_id)
    report.update({"schema": RECEIPT, "run_id": run_id, "attempt": attempt.attempt_id,
                   "bindings": spec["bindings"], "partition": spec["partition"], "mode": spec["mode"], "cost": cost})
    ref = store.artifacts.put_json(report, schema=RECEIPT)
    statuses = set(report["counts"])
    if report["pass"]:
        outcome, failure = "completed", None
    elif statuses == {"censored"}:
        outcome, failure = "censored", {"code": "interrupted", "message": report["diagnostics"][0]["message"][:1000]}
    elif statuses == {"infrastructure_error"}:
        outcome, failure = "censored", {"code": "infrastructure-unavailable", "message": str(report["counts"])}
    else:
        outcome, failure = "failed", {"code": "incomplete-observations" if report["scored"] < report["total"]
                                      else "binding-gate", "message": str(report["counts"])}
    store.plane.finish_attempt(run_id, expected_version=3, attempt_number=1, outcome=outcome, result=ref, cost=cost,
                               failure=failure, idempotency_key=run_id + ":result")
    return _finalize(store, run_id)


def recover_interrupted(store, run_id: str, *, reason: str) -> ArtifactRef:
    """Operator has established the worker stopped. Never issue it another look at confirmation."""
    if type(reason) is not str or not reason.strip():
        raise InvalidPayload("interruption recovery requires a nonempty reason")
    run = store.plane.run(run_id)
    if run.spec.schema != RUN or run.epoch_id != EPOCH or run.attempts > 1:
        raise GuardViolation("not a binding-v1 evaluation")
    if run.state not in ("running", "allocated", "proposed"):
        return _finalize(store, run_id)
    if components(store) != store.plane.epoch(EPOCH).components:
        raise GuardViolation("recovery requires the evaluator implementation frozen for this run")
    spec = store.artifacts.read_json(run.spec, schema=RUN)
    ds = store.artifacts.read_json(ArtifactRef.from_dict(spec["bindings"]["dataset"]), schema=DATA_SCHEMA)
    result = score(ds["episodes"], ds["capacity"], lambda *_: Unavailable("censored", reason))
    cost = {"planned_events": result["total"]}
    if run.state == "running":
        result["unobserved_cost"] = ["measurement_wall_ns", "provider_episode_calls"]
    else:
        # A proposal can survive a crash before allocation/start. This attempt records *only*
        # administrative closure; it neither claims nor charges any package execution.
        if run.state == "proposed":
            store.plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local"}, idempotency_key=run_id + ":alloc")
        store.plane.start_attempt(run_id, expected_version=2, idempotency_key=run_id + ":start")
        result["accounting_only"] = True
        cost["provider_episode_calls"] = 0
    return _finish(store, run_id, spec, result, cost)


def _evaluate(store, package, source, *, partition, key, mode, runner=None, control=None):
    if type(key) is not str or not key.strip():
        raise InvalidPayload("evaluation occurrence key must be a nonempty string")
    epoch = register_epoch(store)
    data = store.artifacts.read(package)
    _entity(store, "Package", package)
    _entity(store, "MeasurementInput", source)
    ds_ref = _access(store, epoch, partition, package)
    ds = store.artifacts.read_json(ds_ref, schema=DATA_SCHEMA)
    _, lever = store.graph.ensure_null_lever_snapshot()
    refs = {"package": package, "source": source, "dataset": ds_ref, "lever_snapshot": lever,
            "epoch": epoch.artifact, "evaluator": epoch.components["evaluator"], "environment": environment(store)}
    bindings = {k: ref.to_dict() for k, ref in refs.items()}
    _entity(store, "Environment", refs["environment"])
    spec = {"bindings": bindings, "mode": mode, "partition": partition, "occurrence": key}
    spec_ref = store.artifacts.put_json(spec, schema=RUN)
    # The budget reservation IS the durable run proposal. No crash window between the two.
    proposal = ("binding:v1:confirmation:one-look" if partition == "confirmation"
                else "binding:v1:development:" + canonical.digest(key))
    run_id = store.plane.propose_run(spec_ref, EPOCH, idempotency_key=proposal).run_id
    store.plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local"}, idempotency_key=run_id + ":alloc")
    started = store.plane.start_attempt(run_id, expected_version=2, idempotency_key=run_id + ":start")
    if started.replayed:
        if started.subject.state == "running":
            raise GuardViolation(f"attempt {run_id} already started; if its worker stopped use explicit censor recovery")
        return _finalize(store, run_id)

    start = time.monotonic_ns()
    episodes = ds["episodes"]
    submitted = _submission(store, source, bindings, len(episodes)) if mode == "prediction-artifact" else None
    calls = 0

    def predict(i, events):
        nonlocal calls
        calls += 1
        if mode == "prediction-artifact":
            if isinstance(submitted, Unavailable):
                return submitted
            return submitted[i] if i < len(submitted) else Unavailable("missing", "no episode predictions")
        if mode == "test-control":
            return controls.predictions(control, events)
        try:
            raw = runner(data, events)
        except TaskFailure as exc:
            return Unavailable("task_failure", str(exc))
        except Exception as exc:
            # Only the injected external call is inside this boundary. Do not lose failed attempts or
            # accidentally interpret an unclassified adapter/infrastructure error as a task score.
            return Unavailable("infrastructure_error", f"{type(exc).__name__}: {exc}")
        return raw if type(raw) in (list, tuple) else Unavailable("malformed", "adapter must return prediction rows")

    report = score(episodes, ds["capacity"], predict)
    return _finish(store, run_id, spec, report, {
        "planned_events": report["total"], "provider_episode_calls": calls, "measurement_wall_ns": time.monotonic_ns() - start,
    })


def evaluate_runner(store, package: ArtifactRef, adapter: ArtifactRef, runner: Runner, *, partition: str, key: str) -> ArtifactRef:
    """Trusted integrator supplies the identified adapter; one fresh episode per call, no task labels."""
    return _evaluate(store, package, adapter, partition=partition, key=key, mode="trusted-runner", runner=runner)


def evaluate_predictions(store, package: ArtifactRef, predictions: ArtifactRef, *, partition: str, key: str) -> ArtifactRef:
    """A prediction-file check, never evidence that the identified package produced those predictions."""
    if partition != "development":
        raise GuardViolation("prediction artifacts are development-only; confirmation requires a trusted execution adapter")
    return _evaluate(store, package, predictions, partition=partition, key=key, mode="prediction-artifact")


def evaluate_control(store, name: str, *, key: str) -> ArtifactRef:
    if name not in controls.NAMES:
        raise InvalidPayload(f"unknown binding test control {name!r}")
    ref = store.artifacts.put_json({"test_control": name}, schema="binding.control/1")
    return _evaluate(store, ref, ref, partition="development", key=key, mode="test-control", control=name)
