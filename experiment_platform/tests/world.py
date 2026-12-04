"""Shared builders for tests that need a populated experiment store."""

from __future__ import annotations

from dataclasses import dataclass

COMPONENTS = ("spec", "oracle", "evaluator", "generator", "decision_rule")


def components(store, tag="v1"):
    return {name: store.artifacts.put_json({"component": name, "tag": tag}, schema=f"demo.{name}/1") for name in COMPONENTS}


def open_epoch(store, lineage="lineage-a", key="epoch-1", tag="v1"):
    return store.plane.open_epoch(lineage, components(store, tag), authorized_by="tester", idempotency_key=key)


def spec_ref(store, n=1):
    return store.artifacts.put_json({"candidate": n}, schema="demo.candidate/1")


def propose(store, epoch_id, key="run-key-1", n=1, **kwargs):
    return store.plane.propose_run(spec_ref(store, n), epoch_id, idempotency_key=key, **kwargs)


def advance_to_running(store, run_id, tag):
    store.plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local-0"}, idempotency_key=f"{tag}-alloc")
    return store.plane.start_attempt(run_id, expected_version=2, idempotency_key=f"{tag}-start")


@dataclass
class World:
    """One epoch plus the entities an Evaluate relation must bind."""

    epoch_id: str
    components: dict
    lever_snapshot: str
    package: str = "pkg/1"
    evaluator: str = "evaluator/1"
    dataset: str = "dataset/1"
    environment: str = "env/1"
    output: str = "out/1"

    def evaluate(self, **overrides):
        """Incidences for a valid Evaluate relation; ``overrides[role]`` replaces that role's entity."""
        bound = {
            "package": self.package, "evaluator": self.evaluator, "evaluator_epoch": self.epoch_id,
            "dataset": self.dataset, "lever_snapshot": self.lever_snapshot, "environment": self.environment,
        }
        bound.update({k: v for k, v in overrides.items() if k != "output"})
        incidences = [("in", role, entity) for role, entity in bound.items()]
        incidences.append(("out", "output", overrides.get("output", self.output)))
        return incidences


def build_world(store, *, lineage="lineage-a", tag="v1", key_prefix="w"):
    comps = components(store, tag)
    epoch_id = store.plane.open_epoch(lineage, comps, authorized_by="tester", idempotency_key=f"{key_prefix}-epoch").subject.subject_id
    lever_id, _ = store.graph.ensure_null_lever_snapshot()
    world = World(epoch_id, comps, lever_id)

    def declare(entity_id, kind, artifact=None):
        store.graph.declare_entity(entity_id, kind, artifact=artifact, idempotency_key=f"{key_prefix}-{entity_id}")

    declare(world.package, "Package", store.artifacts.put_json({"package": tag}, schema="demo.package/1"))
    declare(world.evaluator, "Evaluator", comps["evaluator"])
    declare(world.dataset, "Dataset", store.artifacts.put_json({"dataset": tag}, schema="demo.dataset/1"))
    declare(world.environment, "Environment", store.artifacts.put_json({"environment": tag}, schema="demo.environment/1"))
    declare(world.output, "Output")
    return world
