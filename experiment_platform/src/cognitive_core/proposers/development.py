"""Untrusted controller helper for fresh post-adoption development proposals.

This module is deliberately outside the trusted refinement loader closure. It only assembles
content-addressed documents in the shape of ``refine.proposal/1``; the refinement authority
recomputes the package, development run, proof, objective and envelope before accepting anything.
"""

from __future__ import annotations

from .. import equiv
from ..artifacts import ArtifactRef
from ..errors import GuardViolation
from ..refine.contract import validate_proposal

PROOF_SCHEMA = "campaign.equivalence/1"


def _ref(value):
    return value if isinstance(value, ArtifactRef) else ArtifactRef.from_dict(value)


def development_proposal(store, basis, *, package, receipt, campaign, provenance):
    """Build a proposal from a package and its anchored development receipt in ``store``.

    ``basis`` must come from ``Refinery.proposal_basis()`` and pins the original root IR and the
    exact comparator release current when the controller started. ``provenance`` must name a
    non-empty ``campaign_id``; it is descriptive evidence, never authorization.
    """
    if type(basis) is not dict or basis.get("schema") != "refine.proposal-basis/1":
        raise GuardViolation("controller proposals require a refine.proposal-basis/1 snapshot")
    if type(provenance) is not dict or type(provenance.get("campaign_id")) is not str \
            or not provenance["campaign_id"]:
        raise GuardViolation("controller provenance must name a non-empty campaign_id")
    package, receipt, campaign = _ref(package), _ref(receipt), _ref(campaign)
    artifacts = store.artifacts
    manifest = artifacts.read_json(package)
    receipt_doc = artifacts.read_json(receipt, schema="binding.receipt/1")
    run_id = receipt_doc["run_id"]
    run = store.plane.run(run_id)
    attempts = store.plane.attempts(run_id)
    if len(attempts) != 1:
        raise GuardViolation("controller proposals require one completed development attempt")
    attempt, = attempts
    run_spec = artifacts.read_json(run.spec, schema="binding.run/1")
    proposing = store.ledger.event(store.ledger.subject("run/" + run_id).created_seq)
    root_ir = ArtifactRef.from_dict(basis["root_ir"])
    proof = equiv.compare(artifacts.read(root_ir), artifacts.read(ArtifactRef.from_dict(manifest["ir"])))
    proof_ref = artifacts.put_json(proof, schema=PROOF_SCHEMA)
    attempt_ref = artifacts.put_json({
        "schema": "refine.proposal-attempt/1", "run_id": run_id, "attempt_id": attempt.attempt_id,
        "occurrence": run_spec["occurrence"], "spec": run.spec.to_dict(), "receipt": receipt.to_dict(),
        "outcome": attempt.outcome, "partition": run_spec["partition"], "mode": run_spec["mode"],
        "bindings": receipt_doc["bindings"], "proposal_event": proposing.event_id,
    }, schema="refine.proposal-attempt/1")
    provenance_ref = artifacts.put_json({
        **provenance, "schema": "refine.provenance/1",
        "claim": "structural cost proposal only; no search-superiority, complete-cost, or new-task claim",
    }, schema="refine.provenance/1")
    proposal = {
        "schema": "refine.proposal/1", "root_ir": root_ir.to_dict(), "comparator": dict(basis["comparator"]),
        "package": package.to_dict(), "proof": proof_ref.to_dict(), "campaign": campaign.to_dict(),
        "source": manifest["compiler"], "config": manifest["config"], "attempt": attempt_ref.to_dict(),
        "provenance": provenance_ref.to_dict(), "receipt": receipt.to_dict(),
        "outputs": [manifest["ir"], manifest["weights"], manifest["certificate"]],
    }
    validate_proposal(proposal)
    return artifacts.put_json(proposal, schema="refine.proposal/1")
