"""Replayable command-side guards. Producer labels are never authorization."""

from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH
from ..errors import GuardViolation
from ..kinds import EventKind, PutSubject
from ..payloads import exact, identifier, ref, text

FIELDS = {
    "LabEnrolled": ("repo", "storage", "policy", "authority", "campaign", "epoch", "confirmation_run"),
    "LabCandidateRequested": ("name", "package", "base", "refs", "source"),
    "LabCandidateCommitted": ("name", "commit", "tree", "branch", "base", "package", "repo_id", "source"),
    "LabIntegrationRequested": ("request", "candidate", "base"),
    "LabIntegration": ("request", "candidate", "commit", "tree", "base", "package", "registry", "refs", "closure"),
    "LabEvidence": ("request", "ref", "receipt", "run", "refs"),
    "LabAuthorized": ("request", "evidence", "authority", "reason", "ref"),
    "LabIntent": ("promotion_id", "request", "evidence", "authorization", "commit", "base", "receipt_ref", "version", "refs"),
    "LabCompleted": ("promotion_id",),
    "LabAbandoned": ("promotion_id", "reason"),
    "LabActivated": ("promotion_id", "package"),
    "LabRevoked": ("ref", "reason"),
}


def sid(kind, identity=""):
    return "lab/" + kind + ("/" + identity if identity else "")


def refs(payload):
    result = []
    for key in ("package", "registry", "policy", "authority", "campaign", "epoch", "evidence", "authorization", "ref", "receipt"):
        value = payload.get(key)
        if type(value) is dict and "digest" in value:
            result.append(ArtifactRef.from_dict(value))
    result.extend(ArtifactRef.from_dict(value) for value in payload.get("refs", []))
    return result


def live(view, references):
    view.require_subject(EPOCH, states=("active",))
    for reference in references:
        if view.subject(sid("revoked", reference.digest)) is not None:
            raise GuardViolation(f"revoked artifact {reference.digest}")


def _new(view, kind, identity, data, state="ready"):
    subject = sid(kind, identity)
    view.require_absent(subject)
    return PutSubject(subject, "lab-" + kind, state, data, 0)


def _decide(kind, view, p, meta):
    if kind == "LabEnrolled":
        return [_new(view, "state", "", {**p, "main": p["repo"]["initial"], "pending": None, "active": None})]
    lab = view.require_subject(sid("state"))
    if kind == "LabCandidateRequested":
        live(view, refs(p))
        return [_new(view, "candidate", p["name"], p, "requested")]
    if kind == "LabCandidateCommitted":
        old = view.require_subject(sid("candidate", p["name"]), states=("requested",))
        if any(old.data[k] != p[k] for k in ("name", "package", "base", "source")) or p["repo_id"] != lab.data["repo"]["repo_id"]:
            raise GuardViolation("candidate changed since branch intent")
        return [PutSubject(old.subject_id, old.subject_kind, "committed", p, old.version)]
    if kind == "LabIntegrationRequested":
        c = view.require_subject(sid("candidate", p["candidate"]), states=("committed",))
        if lab.data["pending"] or p["base"] != lab.data["main"] or c.data["base"] != p["base"]:
            raise GuardViolation("unresolved intent or stale candidate base")
        return [_new(view, "integration", p["request"], p, "requested")]
    if kind == "LabIntegration":
        old = view.require_subject(sid("integration", p["request"]), states=("requested",))
        if any(old.data[k] != p[k] for k in ("request", "candidate", "base")):
            raise GuardViolation("integration differs from intent")
        return [PutSubject(old.subject_id, old.subject_kind, "prepared", p, old.version)]
    if kind == "LabEvidence":
        integration = view.require_subject(sid("integration", p["request"]), states=("prepared",))
        nominee = view.entity("binding/v1/nomination")
        if (p["run"] != lab.data["confirmation_run"] or nominee is None
                or nominee.data["artifact"] != integration.data["package"]):
            raise GuardViolation("evidence must use the frozen nominee and reserved one-look run")
        view.require_subject("run/" + p["run"], states=("completed",))
        attempt = view.require_subject("attempt/" + p["run"] + "/1", states=("finished",))
        if attempt.data["result"] != p["receipt"] or attempt.data["outcome"] != "completed":
            raise GuardViolation("evidence is not the completed evaluator's result")
        live(view, refs(p))
        return [_new(view, "evidence", p["request"], p)]
    if kind == "LabAuthorized":
        evidence = view.require_subject(sid("evidence", p["request"]))
        if p["evidence"] != evidence.data["ref"] or p["authority"] != lab.data["authority"]:
            raise GuardViolation("wrong local authority or evidence")
        live(view, refs(evidence.data) + refs(p))
        return [_new(view, "authorization", p["request"], p)]
    if kind == "LabIntent":
        if lab.data["pending"]:
            raise GuardViolation("unresolved promotion intent fences this lab")
        integration = view.require_subject(sid("integration", p["request"]), states=("prepared",))
        authorization = view.require_subject(sid("authorization", p["request"]))
        evidence = view.require_subject(sid("evidence", p["request"]))
        if (p["authorization"] != authorization.data["ref"] or p["evidence"] != evidence.data["ref"]
                or any(p[k] != integration.data[k] for k in ("commit", "base"))
                or p["base"] != lab.data["main"] or p["version"] != lab.version
                or p["receipt_ref"] != "refs/receipts/" + p["promotion_id"]):
            raise GuardViolation("intent does not bind the authorized integration and expected base/version")
        live(view, refs(p) + refs(authorization.data) + refs(evidence.data))
        return [_new(view, "promotion", p["promotion_id"], p, "pending"),
                PutSubject(lab.subject_id, lab.subject_kind, lab.state,
                           {**lab.data, "pending": p["promotion_id"]}, lab.version)]
    if kind == "LabCompleted":
        intent = view.require_subject(sid("promotion", p["promotion_id"]), states=("pending",))
        if lab.data["pending"] != p["promotion_id"]:
            raise GuardViolation("completion does not own the promotion fence")
        return [PutSubject(intent.subject_id, intent.subject_kind, "completed", intent.data, intent.version),
                PutSubject(lab.subject_id, lab.subject_kind, lab.state,
                           {**lab.data, "pending": None, "main": intent.data["commit"]}, lab.version)]
    if kind == "LabAbandoned":
        intent = view.require_subject(sid("promotion", p["promotion_id"]), states=("pending",))
        if lab.data["pending"] != p["promotion_id"]:
            raise GuardViolation("abandonment does not own the intent fence")
        return [PutSubject(intent.subject_id, intent.subject_kind, "abandoned", intent.data, intent.version),
                PutSubject(lab.subject_id, lab.subject_kind, lab.state,
                           {**lab.data, "pending": None}, lab.version)]
    if kind == "LabActivated":
        intent = view.require_subject(sid("promotion", p["promotion_id"]), states=("completed",))
        integration = view.require_subject(sid("integration", intent.data["request"]))
        evidence = view.require_subject(sid("evidence", intent.data["request"]))
        if lab.data["pending"] or lab.data["main"] != intent.data["commit"] or p["package"] != integration.data["package"]:
            raise GuardViolation("activation must select the current completed release")
        live(view, refs(intent.data) + refs(evidence.data))
        return [PutSubject(lab.subject_id, lab.subject_kind, lab.state,
                           {**lab.data, "active": p["promotion_id"]}, lab.version)]
    if kind == "LabRevoked":
        return [_new(view, "revoked", p["ref"]["digest"], p)]
    raise GuardViolation("unsupported broker event")


def _validate(kind, payload):
    exact(payload, FIELDS[kind], kind)
    for key in ("name", "request", "candidate", "promotion_id"):
        if key in payload:
            identifier(payload[key], key)
    if "reason" in payload:
        text(payload["reason"], "reason")
    for reference in refs(payload):
        ref(reference.to_dict(), "reference")


def register(registry):
    for name in FIELDS:
        registry.register(EventKind(
            name, 1, lambda p, n=name: _validate(n, p), lambda p: "lab",
            lambda v, p, m, n=name: _decide(n, v, p, m), refs=refs,
        ))
