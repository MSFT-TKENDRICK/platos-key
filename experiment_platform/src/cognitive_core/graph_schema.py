"""Relation schema for the typed temporal hypergraph: kinds, ordered role-labelled incidences, cardinalities.

A relation is a hyperedge. Each of its *incidences* binds one entity to one named role with a direction
(``in`` = consumed, ``out`` = produced). Roles carry the entity kinds they accept, a cardinality, and whether
the bound entity must be artifact-backed. The same entity may be bound twice in one role: both incidences
are kept (ordinal 0, 1, ...), so multiplicity is never collapsed by a shared artifact digest.

The schema is code, not data: ``digest`` covers kinds, roles and guard *names*, so a store opened with a
different schema is detectable, but guard bodies are only as stable as the code that defines them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from . import canonical
from .errors import GuardViolation, SchemaViolation
from .kinds import EntityRecord, StateView

IN, OUT = "in", "out"
DIRECTIONS = (IN, OUT)
SCHEMA_DOCUMENT = "cognitive_core.graph_schema"

# Entity ids and kinds owned by the lifecycle plane and the projector; users cannot declare them.
RESERVED_ID_PREFIXES = ("lifecycle/", "artifact/", "epoch/", "run/", "attempt/")
RESERVED_ENTITY_KINDS = ("Epoch", "Run", "Attempt", "Artifact", "Relation", "Assertion")

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_KIND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")

Guard = Callable[[StateView, Mapping[str, "tuple[EntityRecord, ...]"]], None]


@dataclass(frozen=True)
class RoleSpec:
    name: str
    direction: str
    kinds: tuple[str, ...] | None = None
    min: int = 1
    max: int | None = 1
    artifact: bool = False

    def __post_init__(self) -> None:
        if type(self.name) is not str or not _NAME_RE.match(self.name):
            raise SchemaViolation(f"role name {self.name!r} must match {_NAME_RE.pattern}")
        if self.direction not in DIRECTIONS:
            raise SchemaViolation(f"role {self.name!r}: direction must be one of {list(DIRECTIONS)}")
        if self.kinds is not None and (type(self.kinds) is not tuple or not self.kinds or not all(type(k) is str for k in self.kinds)):
            raise SchemaViolation(f"role {self.name!r}: kinds must be None or a non-empty tuple of kind names")
        if type(self.min) is not int or self.min < 0:
            raise SchemaViolation(f"role {self.name!r}: min must be a non-negative integer")
        if self.max is not None and (type(self.max) is not int or self.max < max(self.min, 1)):
            raise SchemaViolation(f"role {self.name!r}: max must be None or an integer of at least max(min, 1)")
        if type(self.artifact) is not bool:
            raise SchemaViolation(f"role {self.name!r}: artifact must be a bool")

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name, "direction": self.direction, "kinds": None if self.kinds is None else list(self.kinds),
            "min": self.min, "max": self.max, "artifact": self.artifact,
        }


@dataclass(frozen=True)
class RelationSpec:
    """``guard(view, bound)`` runs inside the appending transaction after structural checks, with the bound
    entity records per role, and raises :class:`GuardViolation` to reject the relation."""

    kind: str
    roles: tuple[RoleSpec, ...]
    guard: Guard | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or not _KIND_RE.match(self.kind):
            raise SchemaViolation(f"relation kind {self.kind!r} must match {_KIND_RE.pattern}")
        if type(self.roles) is not tuple or not self.roles or not all(isinstance(r, RoleSpec) for r in self.roles):
            raise SchemaViolation(f"relation {self.kind!r}: roles must be a non-empty tuple of RoleSpec")
        names = [r.name for r in self.roles]
        if len(set(names)) != len(names):
            raise SchemaViolation(f"relation {self.kind!r}: role names must be unique")

    def document(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "roles": [r.document() for r in self.roles],
            "guard": None if self.guard is None else getattr(self.guard, "__qualname__", repr(self.guard)),
        }


def _evaluate_guard(view: StateView, bound: Mapping[str, tuple[EntityRecord, ...]]) -> None:
    """An Evaluate relation must use the evaluator its epoch froze, and only attempts of that same epoch."""
    (epoch,) = bound["evaluator_epoch"]
    (evaluator,) = bound["evaluator"]
    subject = view.subject(epoch.entity_id)
    if subject is None or subject.subject_kind != "epoch":
        raise GuardViolation(f"Evaluate: {epoch.entity_id!r} is not an epoch known to the ledger")
    expected = subject.data["components"]["evaluator"]
    actual = evaluator.data["artifact"]
    # The whole reference, not just the byte digest: media type and schema are part of an artifact's identity.
    if actual != expected:
        raise GuardViolation(
            f"Evaluate: evaluator artifact {actual} is not the evaluator component {expected} frozen by {epoch.entity_id}"
        )
    for attempt in bound.get("attempt", ()):
        if attempt.data.get("epoch_id") != epoch.entity_id:
            raise GuardViolation(
                f"Evaluate: attempt {attempt.entity_id!r} belongs to epoch {attempt.data.get('epoch_id')!r}, "
                f"not the evaluator_epoch {epoch.entity_id!r}"
            )


def default_relations() -> tuple[RelationSpec, ...]:
    evaluate = RelationSpec(
        "Evaluate",
        (
            RoleSpec("package", IN, ("Package",), artifact=True),
            RoleSpec("evaluator", IN, ("Evaluator",), artifact=True),
            RoleSpec("evaluator_epoch", IN, ("Epoch",)),
            RoleSpec("dataset", IN, ("Dataset",), artifact=True),
            RoleSpec("lever_snapshot", IN, ("LeverSnapshot",), artifact=True),
            RoleSpec("environment", IN, ("Environment",), artifact=True),
            RoleSpec("seed_schedule", IN, ("SeedSchedule",), min=0),
            RoleSpec("attempt", IN, ("Attempt",), min=0),
            RoleSpec("output", OUT, None, min=1, max=None),
        ),
        guard=_evaluate_guard,
    )
    derive = RelationSpec(
        "Derive", (RoleSpec("parent", IN, None, min=1, max=None), RoleSpec("child", OUT, None, min=1, max=None))
    )
    return (evaluate, derive)


class GraphSchema:
    """An immutable set of relation specs. Extend with :meth:`with_relation`; every store opened over the
    same history must be opened with the same schema."""

    def __init__(self, relations: Iterable[RelationSpec]) -> None:
        by_kind: dict[str, RelationSpec] = {}
        for spec in relations:
            if spec.kind in by_kind:
                raise SchemaViolation(f"relation kind {spec.kind!r} is already in the schema")
            by_kind[spec.kind] = spec
        self._relations = by_kind
        self._digest: str | None = None

    @classmethod
    def default(cls) -> "GraphSchema":
        return cls(default_relations())

    def with_relation(self, spec: RelationSpec) -> "GraphSchema":
        return GraphSchema((*self._relations.values(), spec))

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._relations))

    def relation(self, kind: str) -> RelationSpec:
        try:
            return self._relations[kind]
        except KeyError:
            raise SchemaViolation(f"unknown relation kind {kind!r}; known kinds are {list(self.kinds)}") from None

    def document(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_DOCUMENT, "version": 1,
            "relations": [self._relations[kind].document() for kind in self.kinds],
        }

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = canonical.digest(self.document())
        return self._digest

    def check_relation(self, view: StateView, kind: str, incidences: Iterable[Mapping[str, str]]) -> None:
        """Structural validation against authoritative entity state, then the relation's guard."""
        spec = self.relation(kind)
        roles = {role.name: role for role in spec.roles}
        bound: dict[str, list[EntityRecord]] = {name: [] for name in roles}
        for incidence in incidences:
            role_name, direction, entity_id = incidence["role"], incidence["direction"], incidence["entity_id"]
            if direction not in DIRECTIONS:
                raise SchemaViolation(f"{kind}: invalid direction {direction!r} for role {role_name!r}; use 'in' or 'out'")
            role = roles.get(role_name)
            if role is None:
                raise SchemaViolation(f"{kind}: unknown role {role_name!r}; roles are {sorted(roles)}")
            if direction != role.direction:
                raise SchemaViolation(f"{kind}: role {role_name!r} is an {role.direction!r} role, not {direction!r}")
            entity = view.entity(entity_id)
            if entity is None:
                raise SchemaViolation(f"{kind}: entity {entity_id!r} bound to role {role_name!r} is not declared")
            if entity.entity_kind in ("Relation", "Assertion"):
                # They are ledger records the projection keeps in its own tables, not hypergraph entities; an
                # incidence to one would dangle in every snapshot. Assertions may still be *about* a relation.
                raise SchemaViolation(
                    f"{kind}: {entity_id!r} is a {entity.entity_kind} record and cannot be bound as an incidence "
                    f"(role {role_name!r}); incidences bind entities"
                )
            if role.kinds is not None and entity.entity_kind not in role.kinds:
                raise SchemaViolation(
                    f"{kind}: role {role_name!r} requires an entity of kind {list(role.kinds)}, "
                    f"but {entity_id!r} is a {entity.entity_kind!r}"
                )
            if role.artifact and not (isinstance(entity.data, dict) and entity.data.get("artifact")):
                raise SchemaViolation(f"{kind}: role {role_name!r} requires an artifact-backed entity; {entity_id!r} has no artifact")
            bound[role_name].append(entity)
        for role in spec.roles:
            count = len(bound[role.name])
            if count < role.min:
                raise SchemaViolation(f"{kind}: role {role.name!r} needs at least {role.min} incidence(s), got {count}")
            if role.max is not None and count > role.max:
                raise SchemaViolation(f"{kind}: role {role.name!r} allows at most {role.max} incidence(s), got {count}")
        if spec.guard is not None:
            spec.guard(view, {name: tuple(records) for name, records in bound.items()})
