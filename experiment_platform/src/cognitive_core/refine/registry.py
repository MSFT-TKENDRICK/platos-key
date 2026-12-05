"""Parallel v2 registry; the frozen v1 registry remains unchanged."""

from ..registry import standard_registry
from . import events


def refine_registry():
    registry = standard_registry()
    events.register(registry)
    return registry
