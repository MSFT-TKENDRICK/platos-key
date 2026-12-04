"""Typed ChartFit and AtlasHypothesis contracts.

These are *hypotheses with support metadata*. Nothing here asserts that a model's activations lie on a
manifold, that a chart is globally valid, or that two charts describe the same latent state: every document
carries ``claim_status: "hypothesis"`` and edges must bring progressively stronger evidence for stronger
claim levels. Numbers are integers or decimal strings, never floats (see the canonical policy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, Callable

from .artifacts import ArtifactError, ArtifactRef
from .errors import SchemaViolation

CHART_FIT_SCHEMA = "cognitive_core.chart_fit/1"
ATLAS_SCHEMA = "cognitive_core.atlas_hypothesis/1"
CLAIM_STATUS = "hypothesis"

CLAIM_LEVELS = ("estimated_alignment", "validated_overlap_map", "causal_interface_equivalence")

_DECIMAL_RE = re.compile(r"^(0|[1-9][0-9]{0,29})(\.[0-9]{1,30})?$")
_TEXT_LIMIT = 1000
_MAX_SEED = 2**53 - 1


def _text(name: str, value: Any) -> str:
    if type(value) is not str or not 0 < len(value) <= _TEXT_LIMIT:
        raise SchemaViolation(f"{name} must be a non-empty string of at most {_TEXT_LIMIT} characters")
    return value


def _ref(name: str, value: Any) -> ArtifactRef:
    if not isinstance(value, ArtifactRef):
        raise SchemaViolation(f"{name} must be an ArtifactRef")
    return value


def _optional_ref(name: str, value: Any) -> ArtifactRef | None:
    return None if value is None else _ref(name, value)


def _texts(name: str, value: Any, *, non_empty: bool) -> tuple[str, ...]:
    if type(value) is not tuple or (non_empty and not value):
        raise SchemaViolation(f"{name} must be {'a non-empty ' if non_empty else 'a '}tuple of strings")
    for index, item in enumerate(value):
        _text(f"{name}[{index}]", item)
    if len(set(value)) != len(value):
        raise SchemaViolation(f"{name} must not repeat entries")
    return value


def _ref_dict(name: str, value: Any) -> ArtifactRef:
    try:
        return ArtifactRef.from_dict(value)
    except ArtifactError as exc:
        raise SchemaViolation(f"{name} is not a valid artifact reference: {exc}") from exc


@dataclass(frozen=True)
class ChartFit:
    """One local chart: which model site it describes, how it was fitted, and what it may be trusted for."""

    model_weights: ArtifactRef
    layer: int
    residual_stream: str
    tokenization: str
    site_alignment: str
    task_phase: str
    consumer: str
    state_interface: str
    fit_dataset: ArtifactRef
    anchors: tuple[str, ...]
    split: str
    preprocessing: str
    seed: int
    jacobian_variables: tuple[str, ...]
    perturbation_units: str
    tangent_convention: str
    metric: str
    algorithm: str
    algorithm_version: str
    rank_threshold: int | None
    regularization: str
    identifiable_support: str
    transformation: ArtifactRef
    uncertainty_procedure: str
    validation_evidence: tuple[ArtifactRef, ...]
    off_support_behavior: str

    def __post_init__(self) -> None:
        for name in ("model_weights", "fit_dataset", "transformation"):
            _ref(name, getattr(self, name))
        for name in (
            "residual_stream", "tokenization", "site_alignment", "task_phase", "consumer", "state_interface", "split",
            "preprocessing", "perturbation_units", "tangent_convention", "metric", "algorithm", "algorithm_version",
            "identifiable_support", "uncertainty_procedure", "off_support_behavior",
        ):
            _text(name, getattr(self, name))
        if type(self.layer) is not int or self.layer < 0:
            raise SchemaViolation("layer must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed <= _MAX_SEED:
            raise SchemaViolation(f"seed must be an integer between 0 and {_MAX_SEED}")
        _texts("anchors", self.anchors, non_empty=True)
        _texts("jacobian_variables", self.jacobian_variables, non_empty=True)
        if self.rank_threshold is not None and (type(self.rank_threshold) is not int or self.rank_threshold < 1):
            raise SchemaViolation("rank_threshold must be None or a positive integer")
        if type(self.regularization) is not str or not _DECIMAL_RE.match(self.regularization):
            raise SchemaViolation("regularization must be a plain non-negative decimal string such as '0.001' (no floats, no exponent)")
        if type(self.validation_evidence) is not tuple:
            raise SchemaViolation("validation_evidence must be a tuple of ArtifactRef")
        for index, item in enumerate(self.validation_evidence):
            _ref(f"validation_evidence[{index}]", item)

    def to_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {"claim_status": CLAIM_STATUS}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, ArtifactRef):
                value = value.to_dict()
            elif type(value) is tuple:
                value = [item.to_dict() if isinstance(item, ArtifactRef) else item for item in value]
            document[field.name] = value
        return document

    @classmethod
    def from_dict(cls, document: Any) -> "ChartFit":
        names = {field.name for field in fields(cls)}
        if type(document) is not dict or set(document) != names | {"claim_status"}:
            raise SchemaViolation("a ChartFit document must be an object with exactly the ChartFit fields and claim_status")
        if document["claim_status"] != CLAIM_STATUS:
            raise SchemaViolation(f"claim_status must be {CLAIM_STATUS!r}: a chart fit is a hypothesis, not an established fact")
        values: dict[str, Any] = {}
        for name in names:
            value = document[name]
            if name in ("model_weights", "fit_dataset", "transformation"):
                value = _ref_dict(name, value)
            elif name == "validation_evidence":
                if type(value) is not list:
                    raise SchemaViolation("validation_evidence must be a list")
                value = tuple(_ref_dict(f"validation_evidence[{i}]", item) for i, item in enumerate(value))
            elif name in ("anchors", "jacobian_variables"):
                if type(value) is not list:
                    raise SchemaViolation(f"{name} must be a list")
                value = tuple(value)
            values[name] = value
        return cls(**values)

    def input_refs(self) -> tuple[ArtifactRef, ...]:
        return (self.model_weights, self.fit_dataset, self.transformation, *self.validation_evidence)


@dataclass(frozen=True)
class AtlasEdge:
    """A claimed relation between two charts. ``claim_level`` fixes which evidence must be attached."""

    source: str
    target: str
    claim_level: str
    mapping: ArtifactRef | None = None
    overlap_validation: ArtifactRef | None = None
    intervention_evidence: ArtifactRef | None = None

    def __post_init__(self) -> None:
        _text("source", self.source)
        _text("target", self.target)
        if self.source == self.target:
            raise SchemaViolation("an edge connects two distinct charts (source and target must differ)")
        if self.claim_level not in CLAIM_LEVELS:
            raise SchemaViolation(f"claim_level must be one of {list(CLAIM_LEVELS)}, not {self.claim_level!r}")
        for name in ("mapping", "overlap_validation", "intervention_evidence"):
            _optional_ref(name, getattr(self, name))
        level = CLAIM_LEVELS.index(self.claim_level)
        for needed, name in enumerate(("mapping", "overlap_validation", "intervention_evidence")):
            if level >= needed and getattr(self, name) is None:
                raise SchemaViolation(f"claim_level {self.claim_level!r} requires {name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source, "target": self.target, "claim_level": self.claim_level,
            **{
                name: None if getattr(self, name) is None else getattr(self, name).to_dict()
                for name in ("mapping", "overlap_validation", "intervention_evidence")
            },
        }

    @classmethod
    def from_dict(cls, document: Any) -> "AtlasEdge":
        keys = {"source", "target", "claim_level", "mapping", "overlap_validation", "intervention_evidence"}
        if type(document) is not dict or set(document) != keys:
            raise SchemaViolation(f"an AtlasEdge document must be an object with exactly the keys {sorted(keys)}")
        refs = {
            name: None if document[name] is None else _ref_dict(name, document[name])
            for name in ("mapping", "overlap_validation", "intervention_evidence")
        }
        return cls(document["source"], document["target"], document["claim_level"], **refs)

    def input_refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(ref for ref in (self.mapping, self.overlap_validation, self.intervention_evidence) if ref is not None)


@dataclass(frozen=True)
class AtlasHypothesis:
    """A set of chart entities and the claimed relations between them. It does not assert global coverage."""

    charts: tuple[str, ...]
    edges: tuple[AtlasEdge, ...]

    def __post_init__(self) -> None:
        if type(self.charts) is not tuple or not self.charts:
            raise SchemaViolation("charts must be a non-empty tuple of chart entity ids")
        for index, chart in enumerate(self.charts):
            _text(f"charts[{index}]", chart)
        if len(set(self.charts)) != len(self.charts):
            raise SchemaViolation("charts must be unique")
        if type(self.edges) is not tuple or not all(isinstance(edge, AtlasEdge) for edge in self.edges):
            raise SchemaViolation("edges must be a tuple of AtlasEdge")
        for edge in self.edges:
            for end in (edge.source, edge.target):
                if end not in self.charts:
                    raise SchemaViolation(f"edge endpoint {end!r} is not one of the atlas charts")

    def to_dict(self) -> dict[str, Any]:
        return {"claim_status": CLAIM_STATUS, "charts": list(self.charts), "edges": [edge.to_dict() for edge in self.edges]}

    @classmethod
    def from_dict(cls, document: Any) -> "AtlasHypothesis":
        if type(document) is not dict or set(document) != {"claim_status", "charts", "edges"}:
            raise SchemaViolation("an AtlasHypothesis document must be an object with exactly claim_status, charts and edges")
        if document["claim_status"] != CLAIM_STATUS:
            raise SchemaViolation(f"claim_status must be {CLAIM_STATUS!r}: an atlas is a hypothesis, not an established fact")
        if type(document["charts"]) is not list or type(document["edges"]) is not list:
            raise SchemaViolation("charts and edges must be lists")
        return cls(tuple(document["charts"]), tuple(AtlasEdge.from_dict(edge) for edge in document["edges"]))

    def input_refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(ref for edge in self.edges for ref in edge.input_refs())


# Schema-tagged documents that name further artifacts. Store verification walks these so evidence a hypothesis rests
# on is covered by verify and backup, not only the document that mentions it.
NESTED_REFS: dict[str, Callable[[Any], tuple[ArtifactRef, ...]]] = {
    CHART_FIT_SCHEMA: lambda document: ChartFit.from_dict(document).input_refs(),
    ATLAS_SCHEMA: lambda document: AtlasHypothesis.from_dict(document).input_refs(),
}
