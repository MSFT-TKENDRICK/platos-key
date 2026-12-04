"""ExperimentStore: one directory holding the manifest, the ledger and the artifact store.

Layout::

    <root>/store.json         canonical-JSON manifest (store id, trust profile, formats)
    <root>/ledger.sqlite3     append-only command ledger (WAL; local filesystems only)
    <root>/graph.sqlite3      disposable, watermarked hypergraph projection (derived; safe to delete)
    <root>/artifacts/         content-addressed objects + staging

Trust profile: ``single-trusted-local-process``, containment ``none``. Nothing here is a sandbox.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import canonical
from .artifacts import ArtifactError, ArtifactNotFound, ArtifactRef, ArtifactStore
from .atlas import NESTED_REFS
from .errors import CanonicalError, LedgerError, LedgerIntegrityError, SchemaViolation
from .graph import GraphPlane
from .graph_schema import GraphSchema
from .kinds import KindRegistry
from .ledger import Head, Ledger, Problem, VerifyReport
from .lifecycle import COMPONENTS, ControlPlane, EPOCH_SCHEMA, epoch_document
from .registry import standard_registry
from .trust import TRUST_PROFILE

MANIFEST_NAME = "store.json"
LEDGER_NAME = "ledger.sqlite3"
GRAPH_NAME = "graph.sqlite3"
ARTIFACTS_NAME = "artifacts"
MANIFEST_FORMAT = "cognitive-core-store"
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class StoreReport:
    ledger: VerifyReport
    artifact_problems: tuple[Problem, ...]
    artifacts_checked: int

    @property
    def ok(self) -> bool:
        return self.ledger.ok and not self.artifact_problems

    def raise_if_failed(self) -> None:
        self.ledger.raise_if_failed()
        if self.artifact_problems:
            shown = "; ".join(f"[{p.code}] {p.detail}" for p in self.artifact_problems[:8])
            raise LedgerIntegrityError(f"store verification failed: {shown}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ledger": self.ledger.to_dict(),
            "artifacts_checked": self.artifacts_checked,
            "artifact_problems": [{"code": p.code, "seq": p.seq, "detail": p.detail} for p in self.artifact_problems],
        }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    staged = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        with open(staged, "wb") as handle:
            handle.write(canonical.encode(manifest))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


class ExperimentStore:
    def __init__(
        self, root: Path, manifest: dict[str, Any], ledger: Ledger, artifacts: ArtifactStore, registry: KindRegistry,
        schema: GraphSchema,
    ) -> None:
        self.root = root
        self.manifest = manifest
        self.ledger = ledger
        self.artifacts = artifacts
        self.registry = registry
        self.schema = schema
        self.plane = ControlPlane(ledger, artifacts)
        self.graph = GraphPlane(ledger, artifacts, schema, root / GRAPH_NAME)

    # -- construction --

    @classmethod
    def init(
        cls,
        root: str | os.PathLike[str],
        *,
        store_id: str | None = None,
        schema: GraphSchema | None = None,
        registry: KindRegistry | None = None,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> "ExperimentStore":
        root = Path(root)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise LedgerError(f"{root} is not empty; refusing to initialise a store there")
        root.mkdir(parents=True, exist_ok=True)
        schema = schema or GraphSchema.default()
        registry = registry or standard_registry(schema)
        ledger = Ledger.create(
            root / LEDGER_NAME, registry=registry, store_id=store_id or str(uuid.uuid4()), trust_profile=TRUST_PROFILE,
            clock=clock, id_factory=id_factory,
        )
        meta = ledger.meta()
        manifest = {
            "format": MANIFEST_FORMAT, "format_version": MANIFEST_VERSION, "store_id": meta["store_id"],
            "trust_profile": meta["trust_profile"], "canonical_version": canonical.CANONICAL_VERSION,
            "created_at": meta["created_at"], "ledger": LEDGER_NAME, "artifacts": ARTIFACTS_NAME,
        }
        # Written last: a crash before this point leaves a directory ``open`` rejects as "no store".
        _write_manifest(root / MANIFEST_NAME, manifest)
        return cls(root, manifest, ledger, ArtifactStore(root / ARTIFACTS_NAME), registry, schema)

    @classmethod
    def open(
        cls,
        root: str | os.PathLike[str],
        *,
        schema: GraphSchema | None = None,
        registry: KindRegistry | None = None,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> "ExperimentStore":
        root = Path(root)
        manifest_path = root / MANIFEST_NAME
        if not manifest_path.is_file():
            raise LedgerError(f"no store at {root} (missing {MANIFEST_NAME})")
        try:
            manifest = canonical.decode_canonical(manifest_path.read_bytes())
        except CanonicalError as exc:
            raise LedgerError(f"store manifest is not valid canonical JSON: {exc}") from exc
        if type(manifest) is not dict or manifest.get("format") != MANIFEST_FORMAT or manifest.get("format_version") != MANIFEST_VERSION:
            raise LedgerError(f"unsupported store manifest in {manifest_path}")
        schema = schema or GraphSchema.default()
        registry = registry or standard_registry(schema)
        ledger = Ledger.open(root / manifest.get("ledger", LEDGER_NAME), registry=registry, clock=clock, id_factory=id_factory)
        try:
            meta = ledger.meta()
            for key in ("store_id", "trust_profile", "canonical_version"):
                if manifest.get(key) != meta[key]:
                    raise LedgerError(f"manifest disagrees with the ledger on {key}: {manifest.get(key)!r} != {meta[key]!r}")
        except BaseException:
            ledger.close()
            raise
        return cls(root, manifest, ledger, ArtifactStore(root / manifest.get("artifacts", ARTIFACTS_NAME)), registry, schema)

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> "ExperimentStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- verification --

    def verify(self, expected_head: Head | None = None) -> StoreReport:
        """Ledger tamper evidence plus every artifact any event refers to, and epoch documents against the ledger."""
        ledger_report = self.ledger.verify(expected_head)
        problems: list[Problem] = []
        checked: dict[tuple[str, int], bool] = {}
        walked: set[tuple[str, str]] = set()
        try:
            for event in self.ledger.events():
                kind = self.registry.get(event.kind, event.schema_version)
                if kind.refs is None:
                    continue
                for ref in kind.refs(event.payload):
                    self._audit_ref(ref, event.seq, checked, walked, problems)
            self._check_epochs(problems)
        except (LedgerError, ArtifactError) as exc:
            problems.append(Problem("artifact_audit", f"artifact audit could not complete: {exc}"))
        return StoreReport(ledger_report, tuple(problems), len(checked))

    def _audit_ref(
        self, ref: ArtifactRef, seq: int, checked: dict[tuple[str, int], bool], walked: set[tuple[str, str]],
        problems: list[Problem],
    ) -> None:
        """Check one referenced artifact, then the artifacts named inside it when it is a known hypothesis document."""
        pending = [ref]
        while pending:
            current = pending.pop()
            key = (current.digest, current.length)
            if key not in checked:
                checked[key] = self._check_ref(current, seq, problems)
            nested = NESTED_REFS.get(current.schema) if current.schema is not None else None
            if nested is None or not checked[key] or (current.digest, current.schema) in walked:
                continue
            walked.add((current.digest, current.schema))
            try:
                pending.extend(nested(self.artifacts.read_json(current, schema=current.schema)))
            except (ArtifactError, SchemaViolation, CanonicalError) as exc:
                problems.append(
                    Problem(
                        "artifact_document",
                        f"artifact {current.digest} is tagged {current.schema} but is not a valid document: {exc}", seq,
                    )
                )

    def _check_ref(self, ref: ArtifactRef, seq: int, problems: list[Problem]) -> bool:
        try:
            self.artifacts.verify(ref)
        except ArtifactNotFound:
            problems.append(Problem("artifact", f"artifact {ref.digest} not found (referenced by seq {seq})", seq))
        except ArtifactError as exc:
            problems.append(Problem("artifact", f"artifact {ref.digest}: {exc}", seq))
        else:
            return True
        return False

    def _check_epochs(self, problems: list[Problem]) -> None:
        for epoch in self.plane.epochs():
            try:
                document = self.artifacts.read_json(epoch.artifact, schema=EPOCH_SCHEMA)
            except ArtifactError:
                continue  # already reported by the reference check
            expected = epoch_document(epoch.lineage, epoch.ordinal, epoch.predecessor, epoch.components)
            if document != expected:
                problems.append(Problem("epoch_document", f"epoch {epoch.epoch_id} artifact {epoch.artifact.digest} disagrees with the ledger"))


# --- backup / restore ----------------------------------------------------------------------------


def _empty_destination(dest: Path) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise LedgerError(f"{dest} is not empty; refusing to write a store there")


def _copy_ledger(source: Path, target: Path) -> None:
    """A consistent snapshot through SQLite's online backup API (safe next to a live writer)."""
    reader = sqlite3.connect(str(source), timeout=30.0)
    try:
        writer = sqlite3.connect(str(target))
        try:
            reader.backup(writer)
        finally:
            writer.close()
    except sqlite3.DatabaseError as exc:
        raise LedgerIntegrityError(f"could not read the ledger {source}: {exc}") from exc
    finally:
        reader.close()


def backup_store(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    schema: GraphSchema | None = None,
    registry: KindRegistry | None = None,
) -> dict[str, Any]:
    """Copy a store to ``destination`` and refuse to publish the copy unless it fully verifies.

    The same function is a restore: a backup is an ordinary store directory. The copy is built in a sibling staging
    directory, deep-verified (ledger hash chain and guards, every referenced artifact, every stored object) and only
    then renamed into place, so ``destination`` either holds a verified store or does not exist. The ledger is copied
    first and the artifacts second, so every artifact an event in the snapshot refers to is already published. The graph
    projection is derived and is not copied; it is rebuilt from the copied ledger on first use. The store id, and with it
    every idempotency key and run identity, is preserved, so a restored store continues the original's history.

    Verification replays the ledger, so a store built with an extended graph schema or event registry must be given the
    same ``schema``/``registry`` it was created with; the default ones cannot replay it and the backup is refused.

    This verifies the copy, it does not authenticate the source: an owner who rewrote and re-hashed a whole ledger
    before the backup produces a copy that verifies (see docs/l1-design.md).
    """
    source, destination = Path(source), Path(destination)
    manifest_path = source / MANIFEST_NAME
    if not manifest_path.is_file():
        raise LedgerError(f"no store at {source} (missing {MANIFEST_NAME})")
    resolved_source, resolved_destination = source.resolve(), destination.resolve()
    if resolved_destination == resolved_source or resolved_source in resolved_destination.parents:
        raise LedgerError(f"destination {destination} is inside the source store {source}")
    _empty_destination(destination)
    try:
        manifest = canonical.decode_canonical(manifest_path.read_bytes())
    except CanonicalError as exc:
        raise LedgerError(f"store manifest is not valid canonical JSON: {exc}") from exc
    if type(manifest) is not dict or manifest.get("format") != MANIFEST_FORMAT or manifest.get("format_version") != MANIFEST_VERSION:
        raise LedgerError(f"unsupported store manifest in {manifest_path}")
    ledger_name, artifacts_name = manifest.get("ledger", LEDGER_NAME), manifest.get("artifacts", ARTIFACTS_NAME)
    if ledger_name != LEDGER_NAME or artifacts_name != ARTIFACTS_NAME:
        raise LedgerError("a manifest that relocates the ledger or artifacts is not supported by backup")
    if not (source / ledger_name).is_file():
        raise LedgerError(f"no ledger at {source / ledger_name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.with_name(f"{destination.name}.staging-{uuid.uuid4().hex}")
    try:
        stage.mkdir()
        _copy_ledger(source / ledger_name, stage / LEDGER_NAME)
        objects = source / artifacts_name / "objects"
        copied_objects = stage / ARTIFACTS_NAME / "objects"
        if objects.is_dir():
            shutil.copytree(objects, copied_objects)
        copied = sum(1 for p in copied_objects.rglob("*") if p.is_file()) if copied_objects.is_dir() else 0
        shutil.copyfile(manifest_path, stage / MANIFEST_NAME)

        with ExperimentStore.open(stage, schema=schema, registry=registry) as copy:
            report = copy.verify()
            object_problems = copy.artifacts.verify_all()
            head, events, store_id = copy.ledger.head(), report.ledger.events, copy.ledger.meta()["store_id"]
            if not report.ok or object_problems:
                shown = [f"[{p.code}] {p.detail}" for p in (*report.ledger.problems, *report.artifact_problems)]
                shown += [f"object {p.digest}: {p.reason}" for p in object_problems]
                raise LedgerIntegrityError(f"backup verification failed: {'; '.join(shown[:8])}")
        for derived in stage.glob(GRAPH_NAME + "*"):
            derived.unlink()
        if destination.exists():
            destination.rmdir()
        os.replace(stage, destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {
        "verified": True, "source": str(source), "destination": str(destination), "store_id": store_id,
        "head": {"seq": head.seq, "event_hash": head.event_hash}, "events": events, "artifacts_copied": copied,
    }
