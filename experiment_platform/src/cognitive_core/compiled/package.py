"""Actual compilation and execution provenance over the unmodified L1 store and L2 evaluator."""

import hashlib
import platform
import sys
from functools import partial
from importlib.resources import files
from pathlib import Path

import numpy
from numpy._core import _multiarray_umath

from .. import canonical
from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH, register_epoch
from ..binding.protocol import evaluate_runner
from ..errors import GuardViolation, InvalidPayload
from ..trust import trust_profile
from .adapter import materials, predict
from .certificate import certify
from .compiler import compile_ir
from .ir import binding_ir
from .runtime import Episode
from .schema import CONFIG

EPOCH_DIGEST = "b05fbb6e61c59933c9c517dda2d467c4ca106ede0b754c29c8a0aea6a94ff00f"
PACKAGE = "numeric.package/1"
BINDING = "directed-relation-two-hop/v1"
PARENTS = {"ir": "CoreIR", "config": "CompilerConfig", "compiler": "CompilerSource",
           "runner": "RuntimeSource", "environment": "CompileEnvironment"}
CHILDREN = {"weights": "NumericWeights", "certificate": "LoweringCertificate", "package": "Package"}


def _sources(store, modules):
    bundle = {}
    for module in modules:
        package, _, name = module.rpartition(".")
        bundle[module] = files(package).joinpath(name+".py").read_text(encoding="utf-8").replace("\r\n", "\n")
    return store.artifacts.put_json(bundle, schema="numeric.sources/1")


def _closures(store):
    common = ["cognitive_core.__init__", "cognitive_core.canonical", "cognitive_core.errors",
              "cognitive_core.compiled.__init__", "cognitive_core.compiled.schema"]
    runner = _sources(store, common + ["cognitive_core.artifacts", "cognitive_core.compiled.runtime",
                                       "cognitive_core.compiled.adapter", "cognitive_core.compiled.certificate",
                                       "cognitive_core.compiled.stream"])
    compiler = _sources(store, common + ["cognitive_core.compiled.ir", "cognitive_core.compiled.compiler",
                                         "cognitive_core.compiled.package", "cognitive_core.compiled.commands"])
    return compiler, runner


def _environment(store):
    def file_digest(path):
        with Path(path).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    return store.artifacts.put_json({
        "implementation": platform.python_implementation(), "python": platform.python_version(),
        "python_executable_sha256": file_digest(sys.executable), "os": platform.system(), "machine": platform.machine(),
        "numpy": numpy.__version__, "numpy_core_binary_sha256": file_digest(_multiarray_umath.__file__),
        "trust": trust_profile(),
    }, schema="numeric.environment/1")


def binding_size_gate(n, report):
    limit = 32*n*n + 32*n + 64
    if report["stored_parameters"] > limit or report["tensor_bytes"] > 8*limit + 1024:
        raise GuardViolation("binding circuit exceeds the quadratic weight/image budget")


def _target(store, task, regime, ir, report):
    if regime not in ("known-program", "supplied-coreir"):
        raise InvalidPayload("unsupported program origin")
    if regime == "known-program" and (task != BINDING or canonical.digest(ir) != canonical.digest(binding_ir(8))):
        raise GuardViolation("known-program origin requires the exact published construction")
    if task == "generic-stream":
        return None, None
    if task != BINDING:
        raise InvalidPayload("unknown compiler task")
    fields = [{"name": "operation", "type": "str", "labels": ["add", "remove", "query"]},
              *({"name": k, "type": "int", "labels": list(range(8))} for k in ("source", "target"))]
    if ir["fields"] != fields or ir["state_bits"] != 64 or len(ir["outputs"]) != 3:
        raise GuardViolation("binding-v1 requires the frozen eight-entity token and state interface")
    binding_size_gate(8, report)
    epoch = register_epoch(store)
    if epoch.artifact.digest != EPOCH_DIGEST:
        raise GuardViolation("binding evaluator epoch changed")
    return epoch.artifact.digest, epoch.components["generator"].to_dict()


def _entity_id(kind, ref):
    # Share L2's exact Package entity so Compile -> Evaluate is a traversable path, not two labels.
    prefix = "binding" if kind == "Package" else "numeric"
    return f"{prefix}/{kind}/{canonical.digest(ref.to_dict())}"


def _incidences(doc, pkg, env):
    refs = {**doc, "package": pkg.to_dict(), "environment": env.to_dict()}
    return [(direction, role, kind, ArtifactRef.from_dict(refs[key]))
            for direction, role, kinds in (("in", "parent", PARENTS), ("out", "child", CHILDREN))
            for key, kind in kinds.items()]


def build(store, ir, config, *, key, task=BINDING, regime="known-program"):
    if type(key) is not str or not key.strip():
        raise InvalidPayload("compile occurrence key must be nonempty")
    a = store.artifacts
    ir_ref = a.put_json(ir, schema="numeric.coreir/1")
    cfg_ref = a.put_json(config, schema="numeric.config/1")
    saved_ir = a.read_json(ir_ref)
    weights = a.put(compile_ir(saved_ir, a.read_json(cfg_ref)), "application/octet-stream", "numeric.tensors/1")
    report = certify(saved_ir, a.read(weights))
    digest, schedule = _target(store, task, regime, saved_ir, report)
    compiler, runner = _closures(store)
    certificate = a.put_json(report, schema="numeric.certificate/1")
    doc = {"schema": PACKAGE, "task": task, "regime": regime, "compile_seed": None,
           "epoch_sha256": digest, "evaluation_schedule": schedule, "trust": trust_profile(),
           **{k: v.to_dict() for k, v in (("ir", ir_ref), ("config", cfg_ref), ("compiler", compiler),
                                          ("runner", runner), ("weights", weights), ("certificate", certificate))}}
    pkg = a.put_json(doc, schema=PACKAGE)
    env = _environment(store)
    links = []
    for direction, role, kind, ref in _incidences(doc, pkg, env):
        ident = _entity_id(kind, ref)
        store.graph.declare_entity(ident, kind, artifact=ref, idempotency_key=ident)
        links.append((direction, role, ident))
    if digest is not None:
        links.insert(len(PARENTS), ("in", "parent", EPOCH))
    occurrence = "numeric/compile/" + canonical.digest(key)
    store.graph.assert_relation(occurrence, "Derive", links, attributes={
        "operation": "Compile", "occurrence": key, "environment": env.to_dict(), "task": task,
    }, idempotency_key=occurrence)
    return pkg


def _verify(store, pkg):
    doc = store.artifacts.read_json(pkg, schema=PACKAGE)
    ir, weights, report = materials(store, store.artifacts.read(pkg))
    required = {"schema", "task", "regime", "compile_seed", "epoch_sha256", "evaluation_schedule", "trust",
                "ir", "config", "compiler", "runner", "weights", "certificate"}
    if set(doc) != required or doc["schema"] != PACKAGE or doc["compile_seed"] is not None:
        raise GuardViolation("unsupported package manifest")
    digest, schedule = _target(store, doc["task"], doc["regime"], ir, report)
    compiler, runner = _closures(store)
    if (doc["trust"] != trust_profile() or doc["epoch_sha256"] != digest or doc["evaluation_schedule"] != schedule
            or store.artifacts.read_json(ArtifactRef.from_dict(doc["config"]), schema="numeric.config/1") != CONFIG
            or doc["compiler"] != compiler.to_dict() or doc["runner"] != runner.to_dict()):
        raise GuardViolation("package bindings differ from installed closure or frozen target")
    for relation in store.graph.find_relations("Derive", {"child": _entity_id("Package", pkg)}):
        attrs = relation["attributes"]
        if attrs.get("operation") != "Compile" or attrs.get("task") != doc["task"]:
            continue
        env = ArtifactRef.from_dict(attrs["environment"])
        store.artifacts.read_json(env, schema="numeric.environment/1")
        expected = [(d, r, _entity_id(k, ref)) for d, r, k, ref in _incidences(doc, pkg, env)]
        if digest is not None:
            expected.insert(len(PARENTS), ("in", "parent", EPOCH))
        if expected == [(i["direction"], i["role"], i["entity_id"]) for i in relation["incidences"]]:
            return doc, ir, weights
    raise GuardViolation("missing matching compile provenance")


def open_core(store, pkg, engine="vector"):
    _, ir, weights = _verify(store, pkg)
    return Episode(ir, weights, engine)


def measure(store, pkg, *, partition, key):
    doc, _, _ = _verify(store, pkg)
    if doc["task"] != BINDING:
        raise GuardViolation("package is not nominated for the binding task")
    adapter = store.artifacts.put_json({"runner": doc["runner"], "driver": doc["compiler"],
                                        "cost_scope": "CAS load, certification, both scans, feedback agreement and L2 scoring; not pure inference",
                                        "engines": ["vector", "scalar"], "environment": _environment(store).to_dict()},
                                       schema="numeric.measurement-adapter/1")
    return evaluate_runner(store, pkg, adapter, partial(predict, store), partition=partition, key=key)
