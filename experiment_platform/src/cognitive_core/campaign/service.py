"""One trusted, externally metered, resumable development search controller."""

import copy
import random
import time
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef, CANONICAL_JSON_MEDIA_TYPE
from ..broker.service import Lab
from ..compiled.package import _verify, _environment, _entity_id
from ..errors import GuardViolation
from ..levers import allocate, resolve, UNAVAILABLE
from ..search import GRAMMAR
from ..store import ExperimentStore
from .journal import Journal
from .meter import supervise, environment, process_identity, alive

DEFAULT_BUDGET = {"units": 600, "cpu_us": 1_800_000_000, "wall_us": 3_600_000_000,
                  "unit_cpu_us": 60_000_000, "unit_wall_us": 90_000_000}


def _lists(value):
    return [_lists(x) for x in value] if type(value) is tuple else value


def source_identity():
    package = Path(__file__).parent.parent
    paths = [*sorted((package / "campaign").glob("*.py")), *sorted((package / "levers").glob("*.py")),
             package / "equiv.py", package / "search.py"]
    return {p.relative_to(package).as_posix(): canonical.sha256_hex(p.read_bytes()) for p in paths}


def references(value):
    if type(value) is dict:
        if set(value) == {"algorithm", "digest", "length", "media_type", "schema"}:
            yield ArtifactRef.from_dict(value)
        else:
            for item in value.values():
                yield from references(item)
    elif type(value) is list:
        for item in value:
            yield from references(item)


def closure_size(store, roots):
    unique, pending = {}, list(roots)
    while pending:
        ref = pending.pop()
        if ref.digest in unique:
            continue
        raw = store.artifacts.read(ref)
        unique[ref.digest] = ref.length
        if ref.media_type == CANONICAL_JSON_MEDIA_TYPE:
            pending.extend(references(canonical.decode_canonical(raw)))
    return {"unique_artifacts": len(unique), "unique_bytes": sum(unique.values()),
            "by_sha256": unique, "excludes": "external Python/NumPy/OS binaries and process memory"}


class Campaign:
    def __init__(self, journal):
        self.journal, self.state = journal, journal.state

    @classmethod
    def create(cls, root, *, lab, anchor, seed, rounds=3, arms=None, budget=None):
        start_cpu, start_wall = time.process_time_ns(), time.monotonic_ns()
        if type(seed) is not int or type(rounds) is not int or not 1 <= rounds <= 8:
            raise GuardViolation("integer seed and 1..8 prespecified rounds required")
        budget = copy.deepcopy(DEFAULT_BUDGET if budget is None else budget)
        if set(budget) != set(DEFAULT_BUDGET) or any(type(v) is not int or v <= 0 for v in budget.values()):
            raise GuardViolation("explicit positive integer campaign budget required")
        allocation = allocate(seed=seed)
        requested = list(range(8)) if arms is None else arms
        if not requested or len(set(requested)) != len(requested) or any(type(i) is not int or not 0 <= i < 8 for i in requested):
            raise GuardViolation("selected arm indices must be distinct 0..7")
        with Lab.open(lab) as baseline:
            # This executes the existing confirmed release authority path. Never confirm here.
            activation = baseline.execute([])
            main = baseline.inspect()
            package = ArtifactRef.from_dict(activation["package"])
            manifest, ir, _ = _verify(baseline.store, package)
            report = baseline.store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))
            env = _environment(baseline.store)
            snapshots, preflight = [], []
            for arm in allocation:
                try:
                    payload, _ = resolve(arm, campaign=canonical.digest({"root": str(Path(root).resolve()), "seed": seed}))
                except GuardViolation as exc:
                    failure = baseline.store.artifacts.put_json(
                        {"assignment": arm, "type": type(exc).__name__, "message": str(exc), "fallback": False},
                        schema="campaign.preflight-failure/1")
                    snapshots.append(None)
                    preflight.append({"status": "resolution-failed", "ref": failure.to_dict()})
                else:
                    snapshot = baseline.store.artifacts.put(payload, CANONICAL_JSON_MEDIA_TYPE, "campaign.levers/1")
                    snapshots.append(snapshot.to_dict())
                    preflight.append({"status": "resolved", "ref": snapshot.to_dict()})
            spec = {"schema": "campaign.spec/1", "baseline": package.to_dict(), "reference": manifest["ir"],
                    "initial_lab_state": main, "environment": env.to_dict(), "hardware": environment(),
                    "allocation": allocation, "snapshots": snapshots, "preflight": preflight, "seed": seed, "rounds": rounds,
                    "selected_indices": requested, "static_baseline": "greedy-fusion-sharing-fixed-point",
                    "grammar": GRAMMAR, "budget": budget, "implementation": source_identity(),
                    "unavailable_cells": [{"name": name, "status": "unavailable", "fallback": False} for name in UNAVAILABLE],
                    "claim": "known-program supplied-IR optimization; not causal effect estimation or meta-improver win",
                    "policy": {"confirmation": "never; v1 already consumed", "promotion": "none",
                               "retention": "all proposals, failures, nonwinners and cache hits",
                               "retry": "no retry of killed units; censor once and advance",
                               "unknown_cost": "retain unknown actual CPU; charge full reservation to admission budget",
                               "watchdog_loss": "pipe EOF cancels owned worker; no hard crash-surviving limit claim",
                               "freshness": "caller-pinned external monotonic checkpoint; owner can rewrite both",
                               "trust": "single-trusted-local-process; containment none"}}
            spec_ref = baseline.store.artifacts.put_json(spec, schema=spec["schema"])
            initial = {"ir": manifest["ir"], "package": package.to_dict(), "candidate": "baseline",
                       "objective": [report[k] for k in ("stored_parameters", "affine_rows", "edge_weights")]}
            ids = ["static", *map(str, requested)]
            state = {"spec": spec_ref.to_dict(), "lab": str(Path(lab).resolve()),
                     "checkpoint_path": str(Path(anchor).resolve()),
                     "store": str(baseline.store.root), "allocation": allocation, "order": ids, "cursor": 0,
                     "arms": {key: {"round": 0, "incumbent": copy.deepcopy(initial), "archive": {}, "proposals": [],
                                    "rng_state": _lists(random.Random(seed).getstate()), "retrieval": None,
                                    "improvements": [], "selections": [],
                                    "preflight": None if key == "static" else preflight[int(key)]} for key in ids},
                     "queue": [], "units": [], "active": None, "finished": False, "stop": None,
                     "charges": {"cpu_us": 0, "wall_us": 0, "censored_units": 0, "unknown_cpu_units": 0},
                     "preflight_cost": {"cpu_us": (time.process_time_ns()-start_cpu)//1000,
                                        "wall_us": (time.monotonic_ns()-start_wall)//1000},
                     "controller_cpu_us": 0}
            state["charges"]["cpu_us"] = state["preflight_cost"]["cpu_us"]
            state["charges"]["wall_us"] = state["preflight_cost"]["wall_us"]
            journal = Journal(root, anchor, initial=state)
            c = cls(journal)
            try:
                c._project(baseline.store, "allocation", spec_ref,
                           [package, *[ArtifactRef.from_dict(p["ref"]) for p in preflight]])
            except BaseException:
                journal.close()
                raise
            return c

    @classmethod
    def open(cls, root, *, anchor):
        journal = Journal(root, anchor)
        c = cls(journal)
        try:
            if c.state["checkpoint_path"] != str(Path(anchor).resolve()):
                raise GuardViolation("campaign requires its independently pinned checkpoint path")
            with ExperimentStore.open(c.state["store"]) as store:
                spec = store.artifacts.read_json(ArtifactRef.from_dict(c.state["spec"]))
                if spec["implementation"] != source_identity() or spec["environment"] != _environment(store).to_dict():
                    raise GuardViolation("campaign source/environment changed; cannot resume in another regime")
                c._project(store, "allocation", ArtifactRef.from_dict(c.state["spec"]),
                           [ArtifactRef.from_dict(spec["baseline"]),
                            *[ArtifactRef.from_dict(p["ref"]) for p in spec["preflight"]]])
            return c
        except BaseException:
            journal.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.journal.close()

    def _spec(self):
        with ExperimentStore.open(self.state["store"]) as store:
            return store.artifacts.read_json(ArtifactRef.from_dict(self.state["spec"]))

    def _project(self, store, occurrence, result, inputs):
        links = []
        for direction, role, refs in (("in", "parent", inputs), ("out", "child", [result])):
            for ref in refs:
                kind = ("Package" if ref.schema == "numeric.package/1" else
                        "LeverSnapshot" if ref.schema == "campaign.levers/1" else "CampaignArtifact")
                entity = _entity_id("Package", ref) if kind == "Package" else f"campaign/{kind}/{ref.digest}"
                store.graph.declare_entity(entity, kind, artifact=ref, idempotency_key=entity)
                links.append((direction, role, entity))
        key = "campaign/" + self.journal.identity + "/" + occurrence
        store.graph.assert_relation(key, "Derive", links,
                                    attributes={"operation": "DevelopmentSearch", "campaign": self.journal.identity,
                                                "stage": occurrence, "evaluation_treatment": "unchanged NullLeverSnapshot"},
                                    idempotency_key=key)

    def inspect(self):
        self.journal.check()
        return {"campaign": self.journal.identity, "checkpoint": {"seq": self.journal.seq, "hash": self.journal.hash},
                "state": copy.deepcopy(self.state)}

    def _enqueue_round(self, spec):
        while self.state["cursor"] < len(self.state["order"]):
            key = self.state["order"][self.state["cursor"]]
            arm = self.state["arms"][key]
            if arm["preflight"] is not None and arm["preflight"]["status"] != "resolved":
                self.state["cursor"] += 1
                continue
            if arm["round"] >= (1 if key == "static" else spec["rounds"]):
                self.state["cursor"] += 1
                continue
            self.state["queue"].append({"kind": "retrieve", "arm": key, "round": arm["round"]})
            return
        self.state["finished"] = True

    def _candidate(self, task):
        return self.state["arms"][task["arm"]]["proposals"][task["candidate"]]

    def _request(self, task, spec, identity):
        key, kind = task["arm"], task["kind"]
        arm = self.state["arms"][key]
        request = {"kind": kind, "store": self.state["store"], "occurrence": self.journal.identity + "/" + identity}
        if kind in ("retrieve", "propose"):
            request.update(parent=arm["incumbent"]["ir"], rng_state=arm["rng_state"])
        if kind == "retrieve":
            request.update(round=arm["round"], archive=[c["ir"] for c in arm["archive"].values()])
        elif kind == "propose":
            request.update(snapshot=None if key == "static" else spec["snapshots"][int(key)], static=key == "static")
        elif kind in ("proof", "compile", "evaluate"):
            candidate = self._candidate(task)
            request.update(reference=spec["reference"], candidate=candidate["ir"])
            cached = arm["archive"].get(candidate["ir"]["digest"])
            if kind == "proof" and cached is not None:
                request.update(kind="cache", source=cached["id"],
                               refs=[cached[r] for r in ("ir", "proof", "package", "receipt")])
            if kind == "evaluate":
                request["package"] = candidate["package"]
        elif kind == "select":
            with ExperimentStore.open(self.state["store"]) as store:
                manifest = store.artifacts.read_json(ArtifactRef.from_dict(spec["baseline"]))
                report = store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))
                ir = store.artifacts.read_json(ArtifactRef.from_dict(spec["reference"]))
            request.update(incumbent=arm["incumbent"], eligible=list(arm["archive"].values()),
                           max_layers=report["layers"], max_stages=len(ir["stages"]))
        return request

    def _advance(self, task, result):
        arm, kind = self.state["arms"][task["arm"]], task["kind"]
        output = result["result"]["output"] if result["outcome"] == "completed" else None
        if output is None:
            if "candidate" in task:
                self._candidate(task)["status"] = result["outcome"]
            elif kind in ("retrieve", "propose"):
                self.state["queue"].insert(0, {**task, "kind": "select"})
            elif kind == "select":
                arm["round"] += 1
            return
        if kind == "retrieve":
            arm["retrieval"] = output["retrieval"]
            self.state["queue"].insert(0, {**task, "kind": "propose"})
        elif kind == "propose":
            arm["rng_state"] = output["rng_state"]
            arm.setdefault("consumption", []).append(output["consumption"])
            arm["reference_queries"] = arm.get("reference_queries", 0) + output["reference_queries"]
            tasks = []
            for proposal in output["proposals"]:
                index = len(arm["proposals"])
                arm["proposals"].append({**proposal, "id": f"{task['arm']}/{arm['round']}/{index}",
                                         "round": arm["round"], "status": "proposed", "retrieval": arm["retrieval"]})
                tasks.append({**task, "kind": "proof", "candidate": index})
            self.state["queue"][0:0] = [*tasks, {**task, "kind": "select"}]
        elif kind == "proof":
            candidate = self._candidate(task)
            if "cache_hit" in output:
                cached = arm["archive"][candidate["ir"]["digest"]]
                candidate.update({k: cached[k] for k in ("proof", "package", "receipt", "report", "ir_stages")})
                candidate.update(status="cache-hit", cached_from=cached["id"])
            else:
                candidate.update(proof=output["proof"], coverage=output["coverage"])
                if output["equivalent"]:
                    self.state["queue"].insert(0, {**task, "kind": "compile"})
                else:
                    candidate.update(status="proof-failed", counterexample=output["counterexample"])
        elif kind == "compile":
            self._candidate(task).update(output)
            self.state["queue"].insert(0, {**task, "kind": "evaluate"})
        elif kind == "evaluate":
            candidate = self._candidate(task)
            candidate.update(receipt=output["receipt"], evaluation=output,
                             status="verified" if output["pass"] else "evaluation-failed")
            if output["pass"]:
                arm["archive"][candidate["ir"]["digest"]] = copy.deepcopy(candidate)
        elif kind == "select":
            arm["incumbent"] = output["selected"]
            arm["selections"].append({"round": arm["round"], **output})
            if output["improved"]:
                arm["improvements"].append({"round": arm["round"], **output["selected"]})
            arm["round"] += 1

    def _finish(self, result):
        active = self.state["active"]
        task = active["task"]
        with ExperimentStore.open(self.state["store"]) as store:
            if "finishing" in active:
                ref = ArtifactRef.from_dict(active["finishing"])
                result = store.artifacts.read_json(ref)
            else:
                ref = store.artifacts.put_json(result, schema="campaign.unit-result/1")
                active["finishing"] = ref.to_dict()
                # Persist the exact result BEFORE the separately committed provenance effect.
                self.journal.save({"kind": "Finishing", "id": active["id"], "result": ref.to_dict()})
            inputs = [ArtifactRef.from_dict(self.state["spec"]), ArtifactRef.from_dict(active["request"])]
            inputs += list(references(result))
            self._project(store, active["id"], ref, inputs)
        costs, reservation = result["cost"], active["reservation"]
        charges = self.state["charges"]
        # Unknown actual CPU remains null in the receipt. Full reservation is only an admission debit.
        charges["cpu_us"] += costs["cpu_us"] if costs["cpu_us"] is not None else reservation["cpu_us"]
        charges["wall_us"] += costs["wall_us"] if costs["wall_us"] is not None else reservation["wall_us"]
        charges["unknown_cpu_units"] += int(costs["cpu_us"] is None)
        charges["censored_units"] += int(result["outcome"] == "censored")
        self.state["units"].append({**active, "result": ref.to_dict(), "outcome": result["outcome"],
                                    "cost": costs, "charges_are_measured": costs["cpu_us"] is not None})
        self._advance(task, result)
        self.state["active"] = None
        self.journal.save({"kind": "UnitFinished", "id": active["id"], "result": ref.to_dict()})

    def recover(self):
        active = self.state["active"]
        if active is None:
            return
        if alive(active["supervisor"]) or alive(active["worker"]):
            raise GuardViolation("lease owner or worker still alive; cannot censor or steal execution")
        if "finishing" in active:
            self._finish(None)
            return
        self._finish({"outcome": "censored", "result": None,
                      "cost": {"cpu_us": None, "wall_us": None, "cpu_complete": False,
                               "observed_cpu_lower_us": None, "rss_sampled_peak_bytes": None},
                      "reason": "verified dead owner/worker; unknown actual cost, full reserved admission debit"})

    def run(self, *, max_units=None, on_spawn=None):
        if self.state["finished"] or self.state["stop"]:
            return self.inspect()
        self.recover()
        spec = self._spec()
        budget = spec["budget"]
        performed = 0
        while not self.state["finished"] and (max_units is None or performed < max_units):
            controller = time.process_time_ns()
            self.journal.check()
            if not self.state["queue"]:
                self._enqueue_round(spec)
                self.journal.save({"kind": "Frontier"})
                if self.state["finished"]:
                    break
            charges = self.state["charges"]
            if (len(self.state["units"]) >= budget["units"]
                    or charges["cpu_us"] + budget["unit_cpu_us"] > budget["cpu_us"]
                    or charges["wall_us"] + budget["unit_wall_us"] > budget["wall_us"]):
                self.state["stop"] = "budget-exhausted"
                self.journal.save({"kind": "BudgetExhausted"})
                break
            task = self.state["queue"].pop(0)
            identity = f"unit-{len(self.state['units']):04d}"
            request = self._request(task, spec, identity)
            with ExperimentStore.open(self.state["store"]) as store:
                ref = store.artifacts.put_json(request, schema="campaign.unit-request/1")
            self.state["active"] = {"id": identity, "task": task, "request": ref.to_dict(),
                                    "supervisor": process_identity(), "worker": None,
                                    "lease_started_us": time.time_ns()//1000,
                                    "reservation": {"cpu_us": budget["unit_cpu_us"], "wall_us": budget["unit_wall_us"]}}
            self.journal.save({"kind": "Reserved", "id": identity})

            def spawned(worker):
                self.state["active"]["worker"] = worker
                self.journal.save({"kind": "Spawned", "id": identity, "worker": worker})
                if on_spawn:
                    on_spawn(self, worker)

            try:
                result = supervise(request, self.journal.root / identity, cpu_limit_us=budget["unit_cpu_us"],
                                   wall_limit_us=budget["unit_wall_us"], on_spawn=spawned)
            except (OSError, ValueError) as exc:
                result = {"outcome": "failed", "result": None,
                          "cost": {"cpu_us": None, "wall_us": None, "cpu_complete": False,
                                   "observed_cpu_lower_us": None, "rss_sampled_peak_bytes": None},
                          "error": {"type": type(exc).__name__, "message": str(exc)}}
            controller_cpu = (time.process_time_ns()-controller)//1000
            self.state["controller_cpu_us"] += controller_cpu
            self.state["charges"]["cpu_us"] += controller_cpu
            self._finish(result)
            performed += 1
        return self.inspect()
