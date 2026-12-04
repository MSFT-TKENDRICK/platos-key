"""The standard set of event kinds for an experiment store."""

from __future__ import annotations

from . import lifecycle
from .kinds import KindRegistry


def standard_registry() -> KindRegistry:
    registry = KindRegistry()
    lifecycle.register(registry)
    return registry
