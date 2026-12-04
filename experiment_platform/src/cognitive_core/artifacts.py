"""Immutable content-addressed artifact store.

Identity: an :class:`ArtifactRef` binds the SHA-256 of the exact bytes, the exact
byte length, a media type and an optional ``name/version`` schema. Objects are
stored once per byte digest; different media types or schemas over the same bytes
are different refs that share one object.

Publication is atomic: bytes are written to ``staging/``, fsynced, re-read and
verified, then renamed into ``objects/``. Every read re-verifies length and
digest. Hashes establish integrity, not authenticity: anyone who can write the
store can also write consistent bytes under a matching name.
"""

from __future__ import annotations

import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from . import canonical
from .errors import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotFound,
    ArtifactPublishError,
    CanonicalError,
)

CANONICAL_JSON_MEDIA_TYPE = "application/vnd.cognitive-core.ccj1+json"

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_MEDIA_RE = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}$")
_SCHEMA_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}/[1-9][0-9]{0,8}$")
_CHUNK = 1 << 20
_REF_FIELDS = {"algorithm", "digest", "length", "media_type", "schema"}


@dataclass(frozen=True)
class ArtifactRef:
    digest: str
    length: int
    media_type: str
    schema: str | None = None
    algorithm: str = "sha256"

    def __post_init__(self) -> None:
        if self.algorithm != "sha256":
            raise ArtifactError(f"unsupported digest algorithm {self.algorithm!r}")
        if type(self.digest) is not str or not _DIGEST_RE.match(self.digest):
            raise ArtifactError("digest must be 64 lowercase hex characters")
        if type(self.length) is not int or self.length < 0:
            raise ArtifactError("length must be a non-negative integer")
        if type(self.media_type) is not str or not _MEDIA_RE.match(self.media_type):
            raise ArtifactError(f"invalid media type {self.media_type!r}")
        if self.schema is not None and (type(self.schema) is not str or not _SCHEMA_RE.match(self.schema)):
            raise ArtifactError(f"schema must look like 'name/<positive int>', got {self.schema!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "digest": self.digest,
            "length": self.length,
            "media_type": self.media_type,
            "schema": self.schema,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ArtifactRef":
        if type(data) is not dict or set(data) != _REF_FIELDS:
            raise ArtifactError(f"artifact ref must be an object with exactly {sorted(_REF_FIELDS)}")
        return cls(
            digest=data["digest"],
            length=data["length"],
            media_type=data["media_type"],
            schema=data["schema"],
            algorithm=data["algorithm"],
        )


@dataclass(frozen=True)
class ObjectProblem:
    digest: str
    reason: str


def _write_staged(path: Path, data: bytes) -> None:
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _replace(src: Path, dst: Path) -> None:
    os.replace(src, dst)


def _fsync_directory(path: Path) -> None:
    if sys.platform == "win32":
        return  # Directories cannot be opened for fsync on Windows; documented limitation.
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _hash_file(path: Path) -> tuple[int, str]:
    import hashlib

    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            size += len(chunk)
            hasher.update(chunk)
    return size, hasher.hexdigest()


def _retry_permission(func):
    """Windows can briefly deny access to a file that another handle is replacing."""
    for attempt in range(40):
        try:
            return func()
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.005 * (attempt + 1))


class ArtifactStore:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self._objects = self.root / "objects" / "sha256"
        self._staging = self.root / "staging"
        self._objects.mkdir(parents=True, exist_ok=True)
        self._staging.mkdir(parents=True, exist_ok=True)

    def path_for(self, digest: str) -> Path:
        if type(digest) is not str or not _DIGEST_RE.match(digest):
            raise ArtifactError("digest must be 64 lowercase hex characters")
        return self._objects / digest[:2] / digest[2:]

    def exists(self, ref: ArtifactRef) -> bool:
        return self.path_for(ref.digest).is_file()

    def digests(self) -> Iterator[str]:
        for shard in sorted(self._objects.iterdir()):
            if shard.is_dir():
                for entry in sorted(shard.iterdir()):
                    yield shard.name + entry.name

    def staging_files(self) -> Iterator[Path]:
        return iter(sorted(self._staging.iterdir()))

    def sweep_staging(self) -> int:
        removed = 0
        for path in self.staging_files():
            path.unlink()
            removed += 1
        return removed

    def _check_file(self, path: Path, digest: str, length: int | None) -> None:
        try:
            size, actual = _retry_permission(lambda: _hash_file(path))
        except FileNotFoundError as exc:
            raise ArtifactNotFound(digest) from exc
        if length is not None and size != length:
            raise ArtifactIntegrityError(
                f"length mismatch for {digest}: stored {size} bytes, expected {length} (truncated or extended)"
            )
        if actual != digest:
            raise ArtifactIntegrityError(f"digest mismatch for {digest}: stored bytes hash to {actual}")

    def verify(self, ref: ArtifactRef) -> None:
        path = self.path_for(ref.digest)
        if not path.is_file():
            raise ArtifactNotFound(ref.digest)
        self._check_file(path, ref.digest, ref.length)

    def verify_all(self) -> list[ObjectProblem]:
        problems = []
        for digest in self.digests():
            try:
                self._check_file(self.path_for(digest), digest, None)
            except ArtifactError as exc:
                problems.append(ObjectProblem(digest, str(exc)))
        return problems

    def read(self, ref: ArtifactRef) -> bytes:
        path = self.path_for(ref.digest)
        try:
            data = _retry_permission(path.read_bytes)
        except FileNotFoundError as exc:
            raise ArtifactNotFound(ref.digest) from exc
        if len(data) != ref.length:
            raise ArtifactIntegrityError(
                f"length mismatch for {ref.digest}: stored {len(data)} bytes, expected {ref.length} (truncated or extended)"
            )
        actual = canonical.sha256_hex(data)
        if actual != ref.digest:
            raise ArtifactIntegrityError(f"digest mismatch for {ref.digest}: stored bytes hash to {actual}")
        return data

    def read_json(self, ref: ArtifactRef, *, schema: str | None = None) -> Any:
        if ref.media_type != CANONICAL_JSON_MEDIA_TYPE:
            raise ArtifactError(f"artifact media type {ref.media_type!r} is not canonical JSON")
        if schema is not None and ref.schema != schema:
            raise ArtifactError(f"artifact schema {ref.schema!r} does not match expected {schema!r}")
        try:
            return canonical.decode_canonical(self.read(ref))
        except CanonicalError as exc:
            raise ArtifactError(f"artifact is not canonical JSON: {exc}") from exc

    def put_json(self, value: Any, schema: str | None = None) -> ArtifactRef:
        return self.put(canonical.encode(value), CANONICAL_JSON_MEDIA_TYPE, schema=schema)

    def put(
        self, data: bytes, media_type: str, schema: str | None = None, *, repair: bool = False
    ) -> ArtifactRef:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ArtifactError("artifact data must be bytes")
        data = bytes(data)
        ref = ArtifactRef(canonical.sha256_hex(data), len(data), media_type, schema)
        final = self.path_for(ref.digest)
        if final.is_file():
            try:
                self._check_file(final, ref.digest, ref.length)
                return ref
            except ArtifactIntegrityError:
                if not repair:
                    raise
        staged = self._staging / (uuid.uuid4().hex + ".tmp")
        try:
            _write_staged(staged, data)
            self._check_file(staged, ref.digest, ref.length)
            final.parent.mkdir(parents=True, exist_ok=True)
            try:
                _retry_permission(lambda: _replace(staged, final))
            except OSError as exc:
                if final.is_file() and not repair:
                    try:
                        self._check_file(final, ref.digest, ref.length)
                        return ref
                    except ArtifactError:
                        pass
                raise ArtifactPublishError(f"could not publish {ref.digest}: {exc}") from exc
            _fsync_directory(final.parent)
        finally:
            try:
                staged.unlink()
            except FileNotFoundError:
                pass
        return ref
