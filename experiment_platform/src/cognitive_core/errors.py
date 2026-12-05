"""Exception hierarchy for the cognitive-core control plane."""


class CognitiveCoreError(Exception):
    """Base class for all errors raised deliberately by this package."""


class CanonicalError(CognitiveCoreError, ValueError):
    """A value or byte string is outside the canonical serialization policy."""


class ArtifactError(CognitiveCoreError):
    """Base class for artifact store failures."""


class ArtifactNotFound(ArtifactError):
    """No object with the requested digest exists."""


class ArtifactIntegrityError(ArtifactError):
    """Stored or staged bytes do not match the claimed digest or length."""


class ArtifactPublishError(ArtifactError):
    """Atomic publication of a staged object failed; nothing was published."""


class LedgerError(CognitiveCoreError):
    """Base class for ledger and command failures."""


class LedgerIntegrityError(LedgerError):
    """Tamper evidence or structural corruption was detected."""


class IdempotencyConflict(LedgerError):
    """An idempotency key was reused with different request content."""


class VersionConflict(LedgerError):
    """The expected version did not match authoritative state (CAS failure)."""


class IllegalTransition(LedgerError):
    """The requested lifecycle transition is not legal from the current state."""


class GuardViolation(LedgerError):
    """A command-side invariant rejected the event."""


class SubjectNotFound(LedgerError):
    """A command referred to a subject that does not exist in authoritative state."""


class UnsupportedTrustProfile(LedgerError):
    """The requested trust profile is not one this implementation supports."""


class UnknownKind(LedgerError):
    """The event kind is not registered."""


class InvalidPayload(LedgerError):
    """The event payload does not satisfy its schema."""


class SchemaViolation(CognitiveCoreError):
    """A graph entity or relation violates its registered schema."""


class InvalidQuery(CognitiveCoreError, ValueError):
    """A graph query named an unknown view or direction, or an as-of point beyond the projection."""


class ProjectionDivergence(CognitiveCoreError):
    """The persisted projection no longer corresponds to the ledger prefix."""
