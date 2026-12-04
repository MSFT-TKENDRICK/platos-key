"""Scientific components are immutable artifacts, not pointers into the candidate checkout."""

import hashlib
import json
import platform
import sqlite3
from importlib.resources import files

from .. import canonical
from ..errors import GuardViolation
from ..lifecycle import epoch_document
from .datasets import PLAN, dataset
from .scoring import RULE

LINEAGE = "binding-task-v1"
EPOCH = "epoch/binding-task-v1/1"
DATA_SCHEMA = "binding.dataset/1"
PACKAGE = "cognitive_core.binding"
PLATFORM_SOURCES = (
    "__init__", "artifacts", "atlas", "canonical", "errors", "graph", "graph_schema", "kinds", "ledger", "lifecycle",
    "payloads", "projection", "registry", "requirements", "store", "trust",
)


def sources(names, package=PACKAGE):
    root = files(package)
    return {name: root.joinpath(name + ".py").read_text(encoding="utf-8").replace("\r\n", "\n") for name in names}


def environment(store):
    return store.artifacts.put_json({
        "implementation": platform.python_implementation(), "python": platform.python_version(),
        "system": platform.system(), "machine": platform.machine(), "sqlite": sqlite3.sqlite_version,
        "trust": store.ledger.meta()["trust_profile"],
        "platform_source_lf_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                                      sources(PLATFORM_SOURCES, "cognitive_core").items()},
    }, schema="binding.environment/1")


def components(store):
    a = store.artifacts
    spec = a.put(files(PACKAGE).joinpath("contract-v1.json").read_bytes(), "application/json", "binding.contract/1")
    oracle = a.put_json(sources(("events", "oracles", "audit", "datasets")), schema="binding.oracles/1")
    generator = a.put_json({
        "source": sources(("datasets", "events")), "plan": PLAN, "capacity": 8,
        "dataset_ccj1_sha256": {p: canonical.digest(dataset(p)) for p in PLAN},
        "confirmation_budget": "one nominee and one evaluation occurrence per store and epoch, including failures",
        "withholding": "protocol only; the trusted local machine owner can inspect seeds/bytes",
    }, schema="binding.generator/1")
    decision = a.put_json({"rule": RULE, "source": sources(("scoring",))}, schema="binding.decision/1")
    evaluator = a.put_json({
        "source": sources(("__init__", "events", "oracles", "audit", "datasets", "scoring", "protocol", "epoch", "controls")),
        "identity_and_bytes_source": sources(("canonical", "artifacts", "errors"), "cognitive_core"),
        "dependencies": {"spec": spec.digest, "generator": generator.digest, "decision_rule": decision.digest,
                         "oracle": oracle.digest},
        "platform_boundary": "injected L1 ledger/graph/store, interpreter and SQLite identified per environment; "
                             "candidate bytes and execution adapter are separately identified inputs, not scoring code",
    }, schema="binding.evaluator/1")
    return {"spec": spec, "oracle": oracle, "generator": generator, "decision_rule": decision, "evaluator": evaluator}


def register_epoch(store):
    current = components(store)
    lock = json.loads(files(PACKAGE).joinpath("freeze-v1.json").read_bytes())
    manifest = epoch_document(LINEAGE, 1, None, current)
    if lock != {"schema": "binding.freeze/1", "epoch_sha256": canonical.digest(manifest), "manifest": manifest}:
        raise GuardViolation("scientific sources do not match the released v1 epoch; require a new epoch and bridge")
    if store.ledger.subject(EPOCH) is None:
        store.plane.open_epoch(LINEAGE, current, authorized_by="binding-v1-freeze", idempotency_key="binding-v1:register")
    epoch = store.plane.epoch(EPOCH)
    if epoch.state != "active" or current != epoch.components:
        raise GuardViolation("binding evaluator differs from active frozen epoch; require a new epoch and bridge")
    return epoch


def succeed_with_bridge(store, next_components, *, bridge, authorized_by: str, reason: str):
    """Retire v1; this implementation never evaluates against a successor or carries its scores forward."""
    old = store.plane.epoch(EPOCH)
    if bridge is None or bridge.schema != "binding.bridge/1":
        raise GuardViolation("scientific amendment requires an explicit bridge artifact")
    doc = store.artifacts.read_json(bridge)
    target = {k: ref.to_dict() for k, ref in next_components.items()}
    if (type(doc) is not dict or set(doc) != {"predecessor", "successor_components", "disposition", "comparison_plan"}
            or doc["predecessor"] != old.artifact.to_dict() or doc["successor_components"] != target
            or doc["disposition"] != "no-carry-forward" or type(doc["comparison_plan"]) is not str
            or not doc["comparison_plan"].strip()):
        raise GuardViolation("bridge must bind both component generations and a no-carry-forward comparison plan")
    identity = f"binding/bridge/{bridge.digest}"
    store.graph.declare_entity(identity, "EpochBridgePlan", artifact=bridge, idempotency_key=identity)
    result = store.plane.succeed_epoch(EPOCH, next_components, expected_version=1, authorized_by=authorized_by,
                                       reason=f"{reason} (bridge {bridge.digest})", idempotency_key=identity + ":succeed")
    return store.plane.epoch(result.subject.subject_id)
