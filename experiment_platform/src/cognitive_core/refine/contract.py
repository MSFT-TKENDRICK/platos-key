"""Broker-neutral proposal contract and immutable cost-only promotion policy."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Mapping

from ..errors import GuardViolation

PROPOSAL_SCHEMA = "refine.proposal/1"
ROOT_IR_SHA256 = "56cc8eecbd1e44212fdb0697d7db44fb28c7b80fee52c2d762e5edff3897d26f"
OBJECTIVE = ("stored_parameters", "affine_rows", "edge_weights")
ROOT_ENVELOPE = MappingProxyType({"max_layers": 9, "max_stages": 5})
POLICY = MappingProxyType({
    "schema": "refine.policy/2",
    "mode": "cost-only-equivalent-refinement",
    "objective": OBJECTIVE,
    "root_ir_sha256": ROOT_IR_SHA256,
    "root_envelope": ROOT_ENVELOPE,
    "claim_scope": "declared framed binary-state domain; no behavioral novelty or new task claim",
    "confirmation": "inherit completed binding-v1 root; consume no additional scientific look",
    "authority": "explicit trusted local operator; no containment or remote activation",
})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROPOSAL_FIELDS = frozenset({
    "schema", "root_ir", "comparator", "package", "proof", "campaign", "source",
    "config", "attempt", "provenance", "receipt", "outputs",
})


def objective(metrics: Mapping[str, int]) -> tuple[int, int, int]:
    if type(metrics) is not dict or not set(OBJECTIVE) <= set(metrics):
        raise GuardViolation("cost metrics must contain the complete declared objective")
    values = tuple(metrics[key] for key in OBJECTIVE)
    if any(type(value) is not int or value < 0 for value in values):
        raise GuardViolation("cost objective values must be non-negative integers")
    return values


def require_improvement(candidate: tuple[int, int, int], comparator: tuple[int, int, int]) -> None:
    if (type(candidate) is not tuple or type(comparator) is not tuple
            or len(candidate) != 3 or len(comparator) != 3
            or any(type(value) is not int or value < 0 for value in (*candidate, *comparator))):
        raise GuardViolation("cost comparison requires two valid objective triples")
    if candidate >= comparator:
        raise GuardViolation("candidate does not strictly improve the lexicographic cost objective")


def validate_within_root_envelope(metrics: Mapping[str, int], envelope: Mapping[str, int] = ROOT_ENVELOPE) -> None:
    if (type(envelope) is not dict and not isinstance(envelope, MappingProxyType)
            or dict(envelope) != dict(ROOT_ENVELOPE)):
        raise GuardViolation("refinement envelope must be the immutable original root envelope")
    if (type(metrics) is not dict or set(metrics) != {"layers", "stages"}
            or any(type(metrics[key]) is not int or metrics[key] < 0 for key in metrics)):
        raise GuardViolation("candidate envelope metrics are malformed")
    if metrics["layers"] > envelope["max_layers"] or metrics["stages"] > envelope["max_stages"]:
        raise GuardViolation("candidate exceeds the immutable root envelope")


def validate_proposal(value: object) -> dict:
    if type(value) is not dict or set(value) != _PROPOSAL_FIELDS or value["schema"] != PROPOSAL_SCHEMA:
        raise GuardViolation("proposal contract has unsupported schema or fields")
    root = value["root_ir"]
    if type(root) is not dict or set(root) != {"algorithm", "digest", "length", "media_type", "schema"} \
            or root["digest"] != ROOT_IR_SHA256:
        raise GuardViolation("proposal must remain bound to the pinned original root IR")
    comparator = value["comparator"]
    if (type(comparator) is not dict or set(comparator) != {"release", "ir"}
            or type(comparator["release"]) is not str or not comparator["release"]
            or type(comparator["ir"]) is not dict
            or set(comparator["ir"]) != {"algorithm", "digest", "length", "media_type", "schema"}
            or comparator["ir"].get("schema") != "numeric.coreir/1"
            or root.get("schema") != "numeric.coreir/1"):
        raise GuardViolation("proposal comparator binding is malformed")
    if type(value["outputs"]) is not list or not value["outputs"]:
        raise GuardViolation("proposal must include compiled output references")
    references = [value[key] for key in _PROPOSAL_FIELDS - {"schema", "root_ir", "comparator", "outputs"}]
    references.extend((root, comparator["ir"]))
    references.extend(value["outputs"])
    for reference in references:
        if (type(reference) is not dict or set(reference) !=
                {"algorithm", "digest", "length", "media_type", "schema"}
                or reference["algorithm"] != "sha256" or type(reference["digest"]) is not str
                or not _SHA256.fullmatch(reference["digest"]) or type(reference["length"]) is not int
                or reference["length"] < 0 or type(reference["media_type"]) is not str
                or type(reference["schema"]) is not str):
            raise GuardViolation("proposal evidence references must be SHA-256 identities")
    return value
