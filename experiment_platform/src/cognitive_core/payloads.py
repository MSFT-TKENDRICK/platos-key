"""Small payload-validation helpers shared by every event kind. They raise :class:`InvalidPayload`."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from .artifacts import ArtifactError, ArtifactRef
from .errors import InvalidPayload

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def exact(payload: Any, keys: Iterable[str], label: str) -> None:
    wanted = set(keys)
    if type(payload) is not dict or set(payload) != wanted:
        raise InvalidPayload(f"{label} payload must be an object with exactly the keys {sorted(wanted)}")


def text(value: Any, name: str, limit: int = 1000) -> str:
    if type(value) is not str or not 0 < len(value) <= limit:
        raise InvalidPayload(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def identifier(value: Any, name: str) -> str:
    if type(value) is not str or not ID_RE.match(value):
        raise InvalidPayload(f"{name} must match {ID_RE.pattern}")
    return value


def positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise InvalidPayload(f"{name} must be a positive integer")
    return value


def ref(value: Any, name: str) -> ArtifactRef:
    try:
        return ArtifactRef.from_dict(value)
    except ArtifactError as exc:
        raise InvalidPayload(f"{name} is not a valid artifact reference: {exc}") from exc


def mapping(value: Any, name: str) -> dict[str, Any]:
    """A copy of ``value`` if it is a mapping. ``dict(value)`` alone would coerce ``[]`` to ``{}`` and crash on ``None``."""
    if not isinstance(value, Mapping):
        raise InvalidPayload(f"{name} must be an object")
    return dict(value)


def plain(value: Any) -> Any:
    """Turn ArtifactRefs (and containers of them) into canonical-JSON-ready dicts."""
    if isinstance(value, ArtifactRef):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value
