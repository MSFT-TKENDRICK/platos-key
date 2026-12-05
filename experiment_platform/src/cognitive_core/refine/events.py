"""Replayable v2 refinement transitions layered over, not substituted for, v1 kinds."""

from __future__ import annotations

from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH
from ..errors import GuardViolation
from ..kinds import EventKind, PutSubject, StateView
from ..payloads import exact, identifier, ref, text
from ..broker.events import sid as lab_sid


FIELDS = {
    "RefineAdopted": ("lineage", "policy", "authority", "root_request", "root_promotion", "root",
                      "root_package", "root_ir", "main",
                      "checker", "envelope", "objective", "refs"),
    "RefineProposed": ("campaign", "proposal", "comparator", "refs"),
    "RefineCandidate": ("name", "proposal", "branch", "commit", "tree", "base",
                        "package", "source", "refs"),
    "RefineRedeployCandidate": ("name", "target_release", "proposal", "branch", "commit", "tree",
                                "base", "package", "source", "refs"),
    "RefineIntegration": ("request", "candidate", "mode", "commit", "tree", "base",
                          "comparator", "generation", "package", "registry", "loader",
                          "closure", "refs"),
    "RefineEvidence": ("request", "evidence", "proof", "objective", "refs"),
    "RefineAuthorized": ("request", "evidence", "authority", "authorization", "refs"),
    "RefineIntent": ("operation", "request", "evidence", "authorization", "commit",
                     "base", "receipt_ref", "version", "generation", "comparator", "refs"),
    "RefineCompleted": ("operation",),
    "RefineAbandoned": ("operation", "reason"),
    "RefineActivated": ("release", "package", "refs"),
}
STATE = "refine/state"


def sid(kind: str, identity: str = "") -> str:
    return "refine/" + kind + ("/" + identity if identity else "")


def refs(payload: dict) -> list[ArtifactRef]:
    result: list[ArtifactRef] = []
    for key in ("policy", "authority", "root", "root_package", "checker", "proposal", "campaign", "package",
                "registry", "loader", "evidence", "proof", "authorization", "ref"):
        value = payload.get(key)
        if type(value) is dict and "digest" in value:
            result.append(ArtifactRef.from_dict(value))
    for value in payload.get("refs", []):
        result.append(ArtifactRef.from_dict(value))
    return result


def live(view: StateView, references: list[ArtifactRef]) -> None:
    view.require_subject(EPOCH, states=("active",))
    for reference in references:
        if view.subject(lab_sid("revoked", reference.digest)) is not None:
            raise GuardViolation(f"revoked refinement dependency {reference.digest}")


def _new(kind: str, identity: str, data: dict, state: str = "ready") -> PutSubject:
    return PutSubject(sid(kind, identity), "refine-" + kind, state, data, 0)


def _decide(kind: str, view: StateView, p: dict):
    if kind == "RefineAdopted":
        lab = view.require_subject(lab_sid("state"))
        if lab.data.get("pending") or lab.data.get("main") != p["main"]:
            raise GuardViolation("v1 lab is pending or main differs from the adoption root")
        promotion = view.require_subject(lab_sid("promotion", p["root_promotion"]), states=("completed",))
        integration = view.require_subject(lab_sid("integration", p["root_request"]), states=("prepared",))
        view.require_subject(lab_sid("evidence", p["root_request"]))
        view.require_subject(lab_sid("authorization", p["root_request"]))
        if (promotion.data["commit"] != p["main"] or integration.data["commit"] != p["main"]
                or promotion.data["request"] != p["root_request"]
                or lab.data["active"] != p["root_promotion"]):
            raise GuardViolation("adoption root is not the completed v1 promotion of the current main")
        view.require_absent(STATE)
        live(view, refs(p))
        root_data = {"commit": p["main"], "request": p["root_request"], "ref": p["root_package"],
                     "evidence": p["root"], "receipt_ref": promotion.data["receipt_ref"],
                     "refs": p["refs"], "comparator": "root", "ancestry": ["root"],
                     "authority_ancestry": ["root"], "mode": "root"}
        state = {"lineage": p["lineage"], "policy": p["policy"], "authority": p["authority"],
                 "root": p["root"], "root_request": p["root_request"], "checker": p["checker"],
                 "root_promotion": p["root_promotion"],
                 "root_package": p["root_package"],
                 "root_ir": p["root_ir"],
                 "root_receipt_ref": promotion.data["receipt_ref"],
                 "envelope": p["envelope"], "objective": p["objective"], "main": p["main"],
                 "root_commit": p["main"],
                 "comparator": "root", "active": "root", "pending": None, "generation": 0,
                 "cycles": 0, "root_refs": p["refs"], "comparator_refs": p["refs"],
                 "comparator_ancestry": ["root"]}
        # Fence v1 command paths in every already-open handle. No v1 transition clears it.
        return [_new("release", "root", root_data, "completed"),
                PutSubject(STATE, "refine-state", "active", state, 0),
                PutSubject(lab.subject_id, lab.subject_kind, lab.state,
                           {**lab.data, "pending": "refine/v2/" + p["lineage"]}, lab.version)]

    state = view.require_subject(STATE, states=("active",))
    if kind == "RefineProposed":
        live(view, refs(p))
        if p["comparator"] != state.data["comparator"]:
            raise GuardViolation("proposal comparator is not the exact current release")
        campaign = ArtifactRef.from_dict(p["campaign"]).digest
        view.require_absent(sid("consumed", campaign))
        view.require_absent(sid("proposal", p["proposal"]["digest"]))
        return [_new("consumed", campaign, {"campaign": p["campaign"], "proposal": p["proposal"]}),
                _new("proposal", p["proposal"]["digest"], p)]
    if kind == "RefineCandidate":
        proposal = view.require_subject(sid("proposal", p["proposal"]["digest"]))
        if proposal.state != "ready" or p["base"] != state.data["main"]:
            raise GuardViolation("candidate does not descend from a consumed proposal at the current main")
        view.require_absent(sid("candidate", p["name"]))
        live(view, refs(p))
        return [_new("candidate", p["name"], p, "committed")]
    if kind == "RefineRedeployCandidate":
        target = view.require_subject(sid("release", p["target_release"]), states=("completed",))
        if (p["base"] != state.data["main"] or p["package"] != target.data["ref"]):
            raise GuardViolation("redeployment candidate is not the selected historical release at current main")
        view.require_absent(sid("candidate", p["name"]))
        live(view, refs(p) + refs(target.data))
        return [_new("candidate", p["name"], p, "committed")]
    if kind == "RefineIntegration":
        candidate = view.require_subject(sid("candidate", p["candidate"]), states=("committed",))
        if (p["base"] != state.data["main"] or p["comparator"] != state.data["comparator"]
                or p["generation"] != state.data["generation"] or p["base"] != candidate.data["base"]
                or p["mode"] not in ("promotion", "redeploy")):
            raise GuardViolation("integration comparator, generation or base is stale")
        view.require_absent(sid("integration", p["request"]))
        live(view, refs(p))
        return [_new("integration", p["request"], p, "prepared")]
    if kind == "RefineEvidence":
        integration = view.require_subject(sid("integration", p["request"]), states=("prepared",))
        if not p["refs"] or p["evidence"]["digest"] == p["proof"]["digest"]:
            raise GuardViolation("evidence and independently recomputed proof must be distinct artifacts")
        view.require_absent(sid("evidence", p["request"]))
        live(view, refs(integration.data) + refs(p))
        return [_new("evidence", p["request"], p)]
    if kind == "RefineAuthorized":
        evidence = view.require_subject(sid("evidence", p["request"]))
        if (p["evidence"] != evidence.data["evidence"]
                or p["authority"] != state.data["authority"]):
            raise GuardViolation("authorization does not bind this evidence and v2 authority")
        live(view, refs(evidence.data) + refs(p))
        return [_new("authorization", p["request"], p)]
    if kind == "RefineIntent":
        if state.data["pending"]:
            raise GuardViolation("unresolved v2 operation fences refinement")
        integration = view.require_subject(sid("integration", p["request"]), states=("prepared",))
        evidence = view.require_subject(sid("evidence", p["request"]))
        authorization = view.require_subject(sid("authorization", p["request"]))
        if (p["evidence"] != evidence.data["evidence"]
                or p["authorization"] != authorization.data["authorization"]
                or p["commit"] != integration.data["commit"] or p["base"] != state.data["main"]
                or p["comparator"] != state.data["comparator"]
                or p["generation"] != state.data["generation"] or p["version"] != state.version
                or p["receipt_ref"] != "refs/receipts/" + p["operation"]):
            raise GuardViolation("intent does not match the live integration and expected state version")
        live(view, refs(integration.data) + refs(evidence.data) + refs(authorization.data) + refs(p))
        return [_new("operation", p["operation"], p, "pending"),
                PutSubject(STATE, state.subject_kind, state.state,
                           {**state.data, "pending": p["operation"]}, state.version)]
    if kind == "RefineCompleted":
        intent = view.require_subject(sid("operation", p["operation"]), states=("pending",))
        if (state.data["pending"] != p["operation"] or state.data["main"] != intent.data["base"]
                or state.data["comparator"] != intent.data["comparator"]
                or state.data["generation"] != intent.data["generation"]):
            raise GuardViolation("completion does not own the current comparator and operation fence")
        integration = view.require_subject(sid("integration", intent.data["request"]), states=("prepared",))
        live(view, refs(integration.data) + refs(intent.data))
        release_id = "release-" + str(state.data["generation"] + 1)
        promotion = integration.data["mode"] == "promotion"
        release_refs = [*state.data["comparator_refs"], *intent.data["refs"]]
        candidate = view.require_subject(sid("candidate", integration.data["candidate"]))
        target_release = candidate.data.get("target_release")
        evidence = (view.require_subject(sid("evidence", intent.data["request"])).data["evidence"]
                    if promotion else
                    view.require_subject(sid("release", target_release), states=("completed",)).data["evidence"])
        authority_ancestry = ([*state.data["comparator_ancestry"], release_id]
                              if promotion else state.data["comparator_ancestry"])
        release = {"commit": intent.data["commit"], "request": intent.data["request"],
                   "ref": integration.data["package"], "refs": release_refs,
                   "evidence": evidence,
                   "comparator": state.data["comparator"], "ancestry": release_refs,
                   "mode": integration.data["mode"], "generation": state.data["generation"] + 1,
                   "operation": p["operation"], "receipt_ref": intent.data["receipt_ref"],
                   "authority_ancestry": authority_ancestry,
                   "target_release": target_release}
        view.require_absent(sid("release", release_id))
        return [PutSubject(intent.subject_id, intent.subject_kind, "completed", intent.data, intent.version),
                _new("release", release_id, release, "completed"),
                PutSubject(STATE, state.subject_kind, state.state,
                           {**state.data, "pending": None, "main": release["commit"],
                            "comparator": release_id if promotion else state.data["comparator"],
                            "generation": state.data["generation"] + 1,
                            "comparator_refs": release_refs if promotion else state.data["comparator_refs"],
                            "comparator_ancestry": authority_ancestry if promotion
                            else state.data["comparator_ancestry"],
                            "cycles": state.data["cycles"] + int(promotion)}, state.version)]
    if kind == "RefineAbandoned":
        intent = view.require_subject(sid("operation", p["operation"]), states=("pending",))
        if state.data["pending"] != p["operation"]:
            raise GuardViolation("abandonment does not own the active operation fence")
        return [PutSubject(intent.subject_id, intent.subject_kind, "abandoned", intent.data, intent.version),
                PutSubject(STATE, state.subject_kind, state.state,
                           {**state.data, "pending": None}, state.version)]
    if kind == "RefineActivated":
        release = view.require_subject(sid("release", p["release"]), states=("completed",))
        if (state.data["pending"] or p["package"] != release.data["ref"]
                or state.data["main"] != release.data["commit"]):
            raise GuardViolation("activation requires the current completed release")
        live(view, refs(release.data) + refs(p))
        return [PutSubject(STATE, state.subject_kind, state.state,
                           {**state.data, "active": p["release"]}, state.version)]
    raise GuardViolation("unsupported refinement event")


def _validate(kind: str, payload: object) -> None:
    exact(payload, FIELDS[kind], kind)
    for key in ("lineage", "root_request", "root_promotion", "request", "candidate", "name", "operation",
                "release", "target_release"):
        if key in payload:
            identifier(payload[key], key)
    for key in ("reason", "branch", "commit", "tree", "base", "main", "receipt_ref", "mode", "comparator"):
        if key in payload:
            text(payload[key], key)
    for key in ("generation", "version"):
        if key in payload and (type(payload[key]) is not int or payload[key] < 0):
            raise GuardViolation(f"{key} must be a non-negative integer")
    for key in ("envelope", "objective", "closure"):
        if key in payload and type(payload[key]) is not dict:
            raise GuardViolation(f"{key} must be an object")
    if "refs" in payload and type(payload["refs"]) is not list:
        raise GuardViolation("refs must be a list")
    for value in refs(payload):
        ref(value.to_dict(), "refinement dependency")
    for key in ("evidence", "proof", "policy", "authority", "root", "root_package", "root_ir", "checker", "proposal",
                "campaign", "package", "registry", "loader", "authorization"):
        if key in payload:
            ref(payload[key], key)
    if kind == "RefineProposed":
        if type(payload["comparator"]) is not str:
            raise GuardViolation("comparator must be a release identity")
        ref(payload["proposal"], "proposal")
    if kind == "RefineEvidence":
        if type(payload["objective"]) is not dict:
            raise GuardViolation("objective must be an object")
    if kind == "RefineAuthorized":
        ref(payload["authorization"], "authorization")


def register(registry) -> None:
    for name in FIELDS:
        registry.register(EventKind(
            name, 2, lambda p, n=name: _validate(n, p),
            lambda p: "refine/v2/" + (p.get("lineage", p.get("request", p.get("operation", "lineage")))),
            lambda v, p, m, n=name: _decide(n, v, p), refs=refs,
        ))
