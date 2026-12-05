"""Generation controls, not evaluator treatments. SDK imports are preflight-only."""

import itertools
import random

from .. import canonical
from ..errors import GuardViolation

REGISTRY = {
    "fusion": {"type": "bool", "variants": {"off": False, "on": True}, "consumer": "associative-fusion"},
    "sharing": {"type": "bool", "variants": {"off": False, "on": True}, "consumer": "shared-term-factoring"},
    "cells": {"type": "bool", "variants": {"off": False, "on": True}, "consumer": "bounded-cell-cegis"},
}
UNAVAILABLE = ["ALTA", "Tracr", "Jacobian", "alternate-backend"]


def validate_assignment(assignment):
    if (type(assignment) is not dict or set(assignment) != {"id", "values"}
            or type(assignment["id"]) is not str or not assignment["id"]):
        raise GuardViolation("invalid assigned arm")
    values = assignment["values"]
    if type(values) is not dict or set(values) != set(REGISTRY):
        raise GuardViolation("unknown or missing factor; unsupported cells are unavailable, not off")
    if any(type(value) is not bool for value in values.values()):
        raise GuardViolation("factor type must be bool")


def allocate(*, seed):
    """Full 2^3 factorial in prespecified shuffled order; no outcome-dependent allocation."""
    arms = [{"id": "arm-" + str(i), "values": dict(zip(REGISTRY, values, strict=True))}
            for i, values in enumerate(itertools.product((False, True), repeat=3))]
    random.Random(seed).shuffle(arms)
    return arms


def resolve(assignment, *, campaign):
    from .provider import resolve as sdk_resolve
    validate_assignment(assignment)
    return sdk_resolve(canonical.decode(canonical.encode(assignment)), campaign=campaign)
