"""Graph event kinds and the GraphPlane command API.

Entities, relations (hyperedges with ordered, role-labelled incidences) and assertions are all ledger
events. Each registers its id in the ledger's shared entity registry in the appending transaction, so ids
are unique across kinds and a relation validates its incidences against authoritative entity state, never
against the disposable projection. Retraction does not delete: it supersedes a relation or assertion event
and the projection interprets that link per query (believed-at-the-time versus corrected).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import ArtifactError, ArtifactRef, ArtifactStore
from .atlas import ATLAS_SCHEMA, CHART_FIT_SCHEMA, CLAIM_STATUS, AtlasHypothesis, ChartFit
from .errors import GuardViolation, InvalidPayload, SchemaViolation
from .graph_schema import DIRECTIONS, RESERVED_ENTITY_KINDS, RESERVED_ID_PREFIXES, GraphSchema
from .kinds import EventKind, EventMeta, KindRegistry, PutEntity, StateView
from .ledger import AppendResult, Ledger
from .payloads import mapping as _mapping
from .projection import GraphProjection

NULL_LEVER_ID = "lever_snapshot/null"
LEVER_SCHEMA = "cognitive_core.lever_snapshot/1"
NULL_LEVER_DOCUMENT = {"schema": "cognitive_core.lever_snapshot", "version": 1, "kind": "null", "levers": {}}
NULL_LEVER_KEY = "cognitive-core/null-lever-snapshot/1"
ASSERTION_STATUSES = ("asserted", "observed", "hypothesis")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@=+-]{0,199}$")
_KIND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_MAX_INCIDENCES = 256


# --- payload validation --------------------------------------------------------------------------


def _exact(payload: Any, keys: Iterable[str], label: str) -> None:
    wanted = set(keys)
    if type(payload) is not dict or set(payload) != wanted:
        raise InvalidPayload(f"{label} payload must be an object with exactly the keys {sorted(wanted)}")


def _entity_id(value: Any, name: str) -> str:
    if type(value) is not str or not _ID_RE.match(value):
        raise InvalidPayload(f"{name} must match {_ID_RE.pattern}")
    return value


def _owned_id(value: Any, name: str) -> str:
    """An id a graph command may create: it must stay out of the lifecycle and projector namespaces."""
    _entity_id(value, name)
    if value.startswith(RESERVED_ID_PREFIXES):
        raise SchemaViolation(f"{name} {value!r} is in a reserved namespace {list(RESERVED_ID_PREFIXES)}")
    return value


def _kind_name(value: Any, name: str) -> str:
    if type(value) is not str or not _KIND_RE.match(value):
        raise InvalidPayload(f"{name} must match {_KIND_RE.pattern}")
    return value


def _text(value: Any, name: str, limit: int = 1000) -> str:
    if type(value) is not str or not 0 < len(value) <= limit:
        raise InvalidPayload(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _optional_ref(value: Any, name: str) -> ArtifactRef | None:
    if value is None:
        return None
    try:
        return ArtifactRef.from_dict(value)
    except ArtifactError as exc:
        raise InvalidPayload(f"{name} is not a valid artifact reference: {exc}") from exc


# --- EntityDeclared ------------------------------------------------------------------------------


def _entity_validate(payload: Any) -> None:
    _exact(payload, ("entity_id", "entity_kind", "artifact", "attributes"), "EntityDeclared")
    _owned_id(payload["entity_id"], "entity_id")
    kind = _kind_name(payload["entity_kind"], "entity_kind")
    if kind in RESERVED_ENTITY_KINDS:
        raise SchemaViolation(f"entity_kind {kind!r} is reserved for the lifecycle plane and the projector")
    _optional_ref(payload["artifact"], "artifact")
    if type(payload["attributes"]) is not dict:
        raise InvalidPayload("attributes must be an object")


def _entity_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    return [PutEntity(payload["entity_id"], payload["entity_kind"], {"artifact": payload["artifact"], "attributes": payload["attributes"]})]


def _entity_refs(payload: Any) -> list[ArtifactRef]:
    ref = _optional_ref(payload["artifact"], "artifact")
    return [] if ref is None else [ref]


# --- RelationAsserted ----------------------------------------------------------------------------


def _relation_validate(payload: Any) -> None:
    _exact(payload, ("relation_id", "relation_kind", "incidences", "attributes"), "RelationAsserted")
    _owned_id(payload["relation_id"], "relation_id")
    _kind_name(payload["relation_kind"], "relation_kind")
    incidences = payload["incidences"]
    if type(incidences) is not list or not 0 < len(incidences) <= _MAX_INCIDENCES:
        raise InvalidPayload(f"incidences must be a list of 1 to {_MAX_INCIDENCES} incidences")
    for incidence in incidences:
        _exact(incidence, ("direction", "role", "entity_id"), "incidence")
        for key in ("direction", "role", "entity_id"):
            if type(incidence[key]) is not str:
                raise InvalidPayload(f"incidence {key} must be a string")
    if type(payload["attributes"]) is not dict:
        raise InvalidPayload("attributes must be an object")


def make_relation_decide(schema: GraphSchema):
    def decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
        schema.check_relation(view, payload["relation_kind"], payload["incidences"])
        return [PutEntity(payload["relation_id"], "Relation", {"relation_kind": payload["relation_kind"]})]

    return decide


# --- AssertionMade -------------------------------------------------------------------------------


def _assertion_validate(payload: Any) -> None:
    _exact(payload, ("assertion_id", "subject_id", "predicate", "object_entity", "value", "evidence", "status"), "AssertionMade")
    _owned_id(payload["assertion_id"], "assertion_id")
    _entity_id(payload["subject_id"], "subject_id")
    if type(payload["predicate"]) is not str or not _NAME_RE.match(payload["predicate"]):
        raise InvalidPayload(f"predicate must match {_NAME_RE.pattern}")
    if (payload["object_entity"] is None) == (payload["value"] is None):
        raise InvalidPayload("an assertion has exactly one of object_entity or value (a JSON null is not a value)")
    if payload["object_entity"] is not None:
        _entity_id(payload["object_entity"], "object_entity")
    _optional_ref(payload["evidence"], "evidence")
    if payload["status"] not in ASSERTION_STATUSES:
        raise InvalidPayload(f"status must be one of {list(ASSERTION_STATUSES)}")


def _assertion_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    for role, entity_id in (("subject", payload["subject_id"]), ("object", payload["object_entity"])):
        if entity_id is not None and view.entity(entity_id) is None:
            raise SchemaViolation(f"assertion {role} {entity_id!r} is not declared")
    return [PutEntity(payload["assertion_id"], "Assertion", {"subject_id": payload["subject_id"], "predicate": payload["predicate"]})]


def _assertion_refs(payload: Any) -> list[ArtifactRef]:
    ref = _optional_ref(payload["evidence"], "evidence")
    return [] if ref is None else [ref]


# --- Retraction ----------------------------------------------------------------------------------


def _retraction_validate(payload: Any) -> None:
    _exact(payload, ("reason", "authority"), "Retraction")
    _text(payload["reason"], "reason")
    _text(payload["authority"], "authority", 128)


def _retraction_decide(view: StateView, payload: Any, meta: EventMeta) -> list[Any]:
    if len(meta.supersedes) != 1:
        raise GuardViolation("a Retraction must supersede exactly one event")
    return []


def register(registry: KindRegistry, schema: GraphSchema) -> None:
    registry.register(EventKind("EntityDeclared", 1, _entity_validate, lambda p: f"entity/{p['entity_id']}", _entity_decide, _entity_refs))
    registry.register(
        EventKind("RelationAsserted", 1, _relation_validate, lambda p: f"relation/{p['relation_id']}", make_relation_decide(schema))
    )
    registry.register(
        EventKind("AssertionMade", 1, _assertion_validate, lambda p: f"assertion/{p['assertion_id']}", _assertion_decide, _assertion_refs)
    )
    registry.register(
        EventKind(
            "Retraction", 1, _retraction_validate, lambda p: "retractions", _retraction_decide,
            supersedes_kinds=("RelationAsserted", "AssertionMade"),
        )
    )


# --- GraphPlane ----------------------------------------------------------------------------------


def _key(idempotency_key: str | None) -> str:
    if idempotency_key is None:
        raise InvalidPayload("idempotency_key is required for every command")
    return idempotency_key


def _incidence_dicts(incidences: Iterable[Any]) -> list[dict[str, str]]:
    if isinstance(incidences, (str, bytes, Mapping)) or not isinstance(incidences, Iterable):
        raise InvalidPayload("incidences must be a list of (direction, role, entity_id)")
    result = []
    for incidence in incidences:
        if isinstance(incidence, Mapping):
            direction, role, entity_id = incidence.get("direction"), incidence.get("role"), incidence.get("entity_id")
        else:
            try:
                direction, role, entity_id = incidence
            except (TypeError, ValueError):
                raise InvalidPayload("an incidence is (direction, role, entity_id)") from None
        result.append({"direction": direction, "role": role, "entity_id": entity_id})
    return result


class GraphPlane(GraphProjection):
    """Graph commands plus the rebuildable read model. Commands validate against the ledger's authoritative
    entity state in the appending transaction; reads come from the watermarked projection."""

    def __init__(self, ledger: Ledger, artifacts: ArtifactStore, schema: GraphSchema, path: Path) -> None:
        super().__init__(ledger, schema, path)
        self.artifacts = artifacts

    def _require_artifact(self, ref: Any, name: str) -> ArtifactRef:
        if not isinstance(ref, ArtifactRef):
            raise InvalidPayload(f"{name} must be an ArtifactRef")
        self.artifacts.verify(ref)
        return ref

    def declare_entity(
        self, entity_id: str, entity_kind: str, *, artifact: ArtifactRef | None = None,
        attributes: Mapping[str, Any] | None = None, idempotency_key: str,
    ) -> AppendResult:
        key = _key(idempotency_key)
        if artifact is not None:
            self._require_artifact(artifact, "artifact")
        payload = {
            "entity_id": entity_id, "entity_kind": entity_kind, "artifact": None if artifact is None else artifact.to_dict(),
            "attributes": {} if attributes is None else _mapping(attributes, "attributes"),
        }
        return self.ledger.append("EntityDeclared", payload, command_key=key)

    def assert_relation(
        self, relation_id: str, relation_kind: str, incidences: Iterable[Any], *, attributes: Mapping[str, Any] | None = None,
        caused_by: Sequence[str] = (), idempotency_key: str,
    ) -> AppendResult:
        key = _key(idempotency_key)
        payload = {
            "relation_id": relation_id, "relation_kind": relation_kind, "incidences": _incidence_dicts(incidences),
            "attributes": {} if attributes is None else _mapping(attributes, "attributes"),
        }
        return self.ledger.append("RelationAsserted", payload, caused_by=caused_by, command_key=key)

    def make_assertion(
        self, assertion_id: str, subject_id: str, predicate: str, *, object_entity: str | None = None, value: Any = None,
        evidence: ArtifactRef | None = None, status: str = "asserted", caused_by: Sequence[str] = (), idempotency_key: str,
    ) -> AppendResult:
        key = _key(idempotency_key)
        if evidence is not None:
            self._require_artifact(evidence, "evidence")
        payload = {
            "assertion_id": assertion_id, "subject_id": subject_id, "predicate": predicate, "object_entity": object_entity,
            "value": value, "evidence": None if evidence is None else evidence.to_dict(), "status": status,
        }
        return self.ledger.append("AssertionMade", payload, caused_by=caused_by, command_key=key)

    def retract(self, event_id: str, *, reason: str, authority: str, idempotency_key: str) -> AppendResult:
        """Supersede a RelationAsserted or AssertionMade event. The fact stays in the ledger and in
        ``include_superseded`` and as-of views; ``corrected`` and current views stop showing it."""
        key = _key(idempotency_key)
        return self.ledger.append(
            "Retraction", {"reason": reason, "authority": authority}, caused_by=[event_id], supersedes=[event_id], command_key=key
        )

    # -- the null lever snapshot (before OpenFeature exists) --

    def ensure_null_lever_snapshot(self) -> tuple[str, ArtifactRef]:
        """Declare the digested no-levers snapshot Evaluate relations bind until a real flag system exists."""
        ref = self.artifacts.put_json(NULL_LEVER_DOCUMENT, schema=LEVER_SCHEMA)
        self.declare_entity(NULL_LEVER_ID, "LeverSnapshot", artifact=ref, attributes={"kind": "null"}, idempotency_key=NULL_LEVER_KEY)
        return NULL_LEVER_ID, ref

    # -- hypotheses with support metadata (not manifold claims) --

    def declare_chart_fit(self, entity_id: str, chart: ChartFit, *, idempotency_key: str) -> AppendResult:
        key = _key(idempotency_key)
        if not isinstance(chart, ChartFit):
            raise InvalidPayload("chart must be a ChartFit")
        for ref in chart.input_refs():
            self._require_artifact(ref, "chart input")
        ref = self.artifacts.put_json(chart.to_dict(), schema=CHART_FIT_SCHEMA)
        return self.declare_entity(entity_id, "ChartFit", artifact=ref, attributes={"claim_status": CLAIM_STATUS}, idempotency_key=key)

    def declare_atlas(self, entity_id: str, atlas: AtlasHypothesis, *, idempotency_key: str) -> AppendResult:
        """Chart membership is checked against authoritative entity state in the appending transaction. That
        check is made at command time only: replay verification re-validates the payload, not this reference."""
        key = _key(idempotency_key)
        if not isinstance(atlas, AtlasHypothesis):
            raise InvalidPayload("atlas must be an AtlasHypothesis")
        for ref in atlas.input_refs():
            self._require_artifact(ref, "atlas evidence")
        ref = self.artifacts.put_json(atlas.to_dict(), schema=ATLAS_SCHEMA)
        payload = {
            "entity_id": entity_id, "entity_kind": "AtlasHypothesis", "artifact": ref.to_dict(),
            "attributes": {"claim_status": CLAIM_STATUS, "charts": len(atlas.charts), "edges": len(atlas.edges)},
        }
        with self.ledger.transact() as txn:
            for chart_id in atlas.charts:
                entity = txn.view.entity(chart_id)
                if entity is None:
                    raise SchemaViolation(f"atlas chart {chart_id!r} is not declared")
                if entity.entity_kind != "ChartFit":
                    raise SchemaViolation(f"atlas chart {chart_id!r} must be a ChartFit entity, not {entity.entity_kind!r}")
            return txn.append("EntityDeclared", payload, command_key=key)


__all__ = ["GraphPlane", "register", "NULL_LEVER_ID", "ASSERTION_STATUSES", "DIRECTIONS"]
