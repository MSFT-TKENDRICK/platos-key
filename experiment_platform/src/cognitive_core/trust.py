"""The one trust profile this layer supports, recorded in every store and run.

``single-trusted-local-process`` means: one trusted local process (or several
cooperating trusted processes on one machine) operates the store, and there is
**no containment** of any kind. A writable worktree or a Python subprocess is not
a sandbox. Hash chains and verification are tamper *evidence* for accidents and
isolated edits, not protection against the store owner.
"""

from __future__ import annotations

from typing import Any, Mapping

from .errors import UnsupportedTrustProfile

TRUST_PROFILE: dict[str, Any] = {
    "profile": "single-trusted-local-process",
    "version": 1,
    "containment": "none",
}


def trust_profile() -> dict[str, Any]:
    """A fresh, mutable copy of the supported profile."""
    return dict(TRUST_PROFILE)


def require_supported(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, Mapping) or dict(profile) != TRUST_PROFILE:
        raise UnsupportedTrustProfile(
            f"unsupported trust profile {profile!r}; only {TRUST_PROFILE!r} is supported"
        )
    return dict(profile)
