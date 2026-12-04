"""The standard set of event kinds for an experiment store."""

from __future__ import annotations

from . import graph, lifecycle, requirements
from .graph_schema import GraphSchema
from .kinds import KindRegistry


def standard_registry(schema: GraphSchema | None = None) -> KindRegistry:
    """Lifecycle, requirement and graph kinds. ``schema`` extends the relation kinds the graph accepts; the
    ledger of a store must always be opened with the same schema it was written under."""
    registry = KindRegistry()
    lifecycle.register(registry)
    requirements.register(registry)
    graph.register(registry, schema or GraphSchema.default())
    return registry
