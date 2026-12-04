"""The standard set of event kinds for an experiment store."""

from __future__ import annotations

from . import graph, lifecycle, requirements
from .graph_schema import GraphSchema
from .kinds import KindRegistry
from .broker import events as broker_events


def standard_registry(schema: GraphSchema | None = None) -> KindRegistry:
    """Lifecycle, requirement and graph kinds. ``schema`` extends the relation kinds the graph accepts; the
    ledger of a store must always be opened with the same schema it was written under."""
    registry = KindRegistry()
    lifecycle.register(registry)
    requirements.register(registry)
    graph.register(registry, schema or GraphSchema.default())
    broker_events.register(registry)
    return registry
