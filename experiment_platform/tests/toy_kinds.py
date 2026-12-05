"""Toy event kinds used to exercise the generic ledger engine independently of L1 lifecycle kinds."""

from datetime import datetime, timedelta, timezone

from cognitive_core.errors import GuardViolation, InvalidPayload
from cognitive_core.kinds import EventKind, KindRegistry, PutEntity, PutSubject


class Clock:
    """Deterministic RFC 3339 UTC clock, one second per call."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        moment = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=self.calls)
        return moment.strftime("%Y-%m-%dT%H:%M:%S.000000Z")


class SequentialIds:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return f"00000000-0000-4000-8000-{self.n:012d}"


def _exact(payload, required):
    if type(payload) is not dict or set(payload) != set(required):
        raise InvalidPayload(f"payload must have exactly keys {sorted(required)}")


def _created_validate(p):
    _exact(p, {"id"})


def _created_decide(view, p, meta):
    view.require_absent(p["id"])
    return [PutSubject(p["id"], "counter", "open", {"n": 0, "created_at": meta.recorded_at}, expected_version=0)]


def _bump_validate(p):
    _exact(p, {"id", "expected_version", "by"})
    if type(p["by"]) is not int:
        raise InvalidPayload("by must be an integer")


def _bump_decide(view, p, meta):
    s = view.require_subject(p["id"], expected_version=p["expected_version"], states={"open"})
    data = dict(s.data, n=s.data["n"] + p["by"])
    return [PutSubject(s.subject_id, s.subject_kind, "open", data, expected_version=s.version)]


def _close_validate(p):
    _exact(p, {"id", "expected_version"})


def _close_decide(view, p, meta):
    s = view.require_subject(p["id"], expected_version=p["expected_version"], states={"open"})
    return [PutSubject(s.subject_id, s.subject_kind, "closed", s.data, expected_version=s.version)]


def _entity_validate(p):
    _exact(p, {"entity_id", "entity_kind"})


def _entity_decide(view, p, meta):
    return [PutEntity(p["entity_id"], p["entity_kind"], {"declared_at_seq": meta.seq})]


def _entity_stream(p):
    return "entity/" + p["entity_id"]


def _double_validate(p):
    _exact(p, {"id"})


def _double_decide(view, p, meta):
    s = view.require_subject(p["id"])
    return [
        PutSubject(s.subject_id, s.subject_kind, "open", s.data, expected_version=s.version),
        PutSubject(s.subject_id, s.subject_kind, "open", s.data, expected_version=s.version),
    ]


def _boom_decide(view, p, meta):
    raise GuardViolation("boom")


def registry():
    kinds = KindRegistry()
    stream = lambda p: p["id"]
    kinds.register(EventKind("toy.counter.created", 1, _created_validate, stream, _created_decide))
    kinds.register(EventKind("toy.counter.bumped", 1, _bump_validate, stream, _bump_decide))
    kinds.register(EventKind("toy.counter.closed", 1, _close_validate, stream, _close_decide))
    kinds.register(EventKind("toy.entity.declared", 1, _entity_validate, _entity_stream, _entity_decide))
    kinds.register(EventKind("toy.counter.doubled", 1, _double_validate, stream, _double_decide))
    kinds.register(EventKind("toy.boom", 1, _double_validate, stream, _boom_decide))
    return kinds
