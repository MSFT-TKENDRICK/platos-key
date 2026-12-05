"""Verified v2 snapshots and anchor-fenced active relocation."""

from __future__ import annotations

import os
import shutil
import stat
import uuid
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef
from ..broker.backup import _filesystem, _refs
from ..broker.cleanup import remove_tree
from ..broker.git import GitRepository, _run
from ..errors import GuardViolation
from ..ledger import Head
from ..store import ExperimentStore, backup_store
from .anchor import AuthorityAnchor
from .events import STATE, sid
from .registry import refine_registry


def _snapshot_files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
            raise GuardViolation("refinement snapshot cannot contain symlinks or reparse points")
        if path.is_file() and path != root / "snapshot.json":
            data = path.read_bytes()
            result[path.relative_to(root).as_posix()] = {
                "sha256": canonical.sha256_hex(data), "length": len(data),
            }
    return result


def _verify_lineage(refinery, expected_head=None, expected_refs=None, *, full=True):
    refinery._sync_anchor()
    state_subject = refinery.record("state")
    state = state_subject.data
    head = refinery.store.ledger.head()
    refs = _refs(refinery.repo)
    anchor = refinery.anchor.snapshot()
    if (state["pending"] or state["main"] != refinery.repo.resolve("refs/heads/main")
            or anchor["pending"] is not None
            or anchor["head"] != {"seq": head.seq, "event_hash": head.event_hash}):
        raise GuardViolation("refinement snapshot requires a quiescent ledger, Git main and exact external anchor")
    if expected_head is not None and {"seq": head.seq, "event_hash": head.event_hash} != expected_head:
        raise GuardViolation("refinement snapshot ledger head differs from its manifest")
    if expected_refs is not None and refs != expected_refs:
        raise GuardViolation("refinement snapshot Git refs differ from its manifest")
    if not full:
        return {"head": {"seq": head.seq, "event_hash": head.event_hash}, "refs": refs,
                "state": state, "anchor": anchor}
    for candidate in refinery.store.ledger.subjects(sid("candidate") + "/"):
        if (candidate.state != "committed"
                or refinery.repo.resolve(candidate.data["branch"], missing=True) != candidate.data["commit"]
                or refinery.repo.tree_oid(candidate.data["commit"]) != candidate.data["tree"]):
            raise GuardViolation("refinement candidate ref/tree differs from its replayed record")
        refinery.repo.tree(candidate.data["commit"])
    for integration in refinery.store.ledger.subjects(sid("integration") + "/"):
        if (integration.state != "prepared"
                or refinery.repo.resolve("refs/heads/integrations/" + integration.data["request"], missing=True)
                != integration.data["commit"]):
            raise GuardViolation("refinement integration ref differs from its replayed record")
        refinery._load2(integration.data)
    for operation in refinery.store.ledger.subjects(sid("operation") + "/"):
        receipt = refinery.repo.resolve(operation.data["receipt_ref"], missing=True)
        if operation.state == "pending":
            raise GuardViolation("unresolved refinement operation cannot be snapshotted")
        if operation.state == "abandoned":
            if receipt is not None:
                raise GuardViolation("abandoned refinement operation has a Git receipt")
        elif operation.state == "completed" and receipt != operation.data["commit"]:
            raise GuardViolation("completed refinement receipt differs from its operation")
        elif operation.state not in ("abandoned", "completed"):
            raise GuardViolation("unsupported refinement operation state in snapshot")
    for release in refinery.store.ledger.subjects(sid("release") + "/"):
        if release.state != "completed":
            raise GuardViolation("incomplete refinement release cannot be snapshotted")
        if refinery.repo.resolve(release.data["receipt_ref"], missing=True) != release.data["commit"]:
            raise GuardViolation("release receipt differs from its recorded commit")
    refinery.store.verify().raise_if_failed()
    active = refinery.record("release", state["active"])
    if active.data["commit"] != state["main"]:
        raise GuardViolation("active release is not the current main selection")
    if state["active"] == "root":
        refinery._verify_historical_root()
    else:
        refinery.reconcile(active.data["operation"])
    refinery._check_live([ArtifactRef.from_dict(value) for value in active.data["refs"]])
    return {"head": {"seq": head.seq, "event_hash": head.event_hash}, "refs": refs,
            "state": state, "anchor": anchor}


def backup(refinery, destination):
    destination = _filesystem(destination)
    if destination.exists() or not destination.parent.is_dir():
        raise GuardViolation("refinement snapshot destination must not exist and its parent must exist")
    if destination.is_relative_to(refinery.root) or destination == refinery.root:
        raise GuardViolation("refinement snapshot must be outside the live lab")
    stage = destination.with_name(".refine-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        verified = _verify_lineage(refinery)
        with refinery.store.ledger.transact():
            head = refinery.store.ledger.head()
            state = refinery.store.ledger.subject(STATE)
            current_refs = _refs(refinery.repo)
            anchor = refinery.anchor.snapshot()
            current = {"seq": head.seq, "event_hash": head.event_hash}
            if (state is None or state.data != verified["state"] or current != verified["head"]
                    or current_refs != verified["refs"] or anchor["head"] != current
                    or anchor["pending"] is not None
                    or refinery.repo.resolve("refs/heads/main") != state.data["main"]):
                raise GuardViolation("refinement state changed while starting snapshot")
            inner = stage / "lab"
            inner.mkdir()
            (inner / "identity.json").write_bytes((refinery.root / "identity.json").read_bytes())
            refinery.repo.git("bundle", "create", str(stage / "history.bundle"), "--all")
            backup_store(refinery.store.root, inner / "store", registry=refine_registry())
        with ExperimentStore.open(inner / "store", registry=refine_registry()) as copied:
            copied.verify(Head(**verified["head"])).raise_if_failed()
            projection = canonical.encode(copied.graph.snapshot().to_dict())
        (stage / "projection.json").write_bytes(projection)
        manifest = {
            "schema": "refine.backup/2", "repo": refinery.repo.identity,
            "store_id": refinery.store.manifest["store_id"], "lineage": verified["state"]["lineage"],
            "root_commit": verified["state"]["root_commit"], "policy": verified["state"]["policy"],
            "refs": verified["refs"], "head": verified["head"],
            "anchor": {"identity": refinery.anchor.identity, "location": verified["anchor"]["location"],
                       "head": verified["anchor"]["head"], "relocation": verified["anchor"]["relocation"]},
            "projection_sha256": canonical.sha256_hex(projection), "files": _snapshot_files(stage),
        }
        (stage / "snapshot.json").write_bytes(canonical.encode(manifest))
        stage.rename(destination)
        return {"snapshot": str(destination), "manifest_sha256": canonical.digest(manifest),
                "head": manifest["head"], "refs": manifest["refs"], "lineage": manifest["lineage"]}
    finally:
        if stage.exists():
            remove_tree(stage)


def _read_manifest(source):
    source = _filesystem(source)
    manifest_path = source / "snapshot.json"
    if not manifest_path.is_file():
        raise GuardViolation("missing refinement snapshot manifest")
    manifest = canonical.decode_canonical(manifest_path.read_bytes())
    if (type(manifest) is not dict or manifest.get("schema") != "refine.backup/2"
            or manifest.get("files") != _snapshot_files(source)):
        raise GuardViolation("refinement snapshot components differ from the committed manifest")
    return source, manifest


def _restore_files(source, destination, manifest):
    if destination.exists():
        raise GuardViolation("refinement restore destination already exists")
    destination.mkdir(parents=True)
    git_dir = destination / "repo.git"
    _run(git_dir, ("init", "--bare", "--object-format=sha1", "--initial-branch=main",
                   "--template=", str(git_dir)))
    bundle = source / "history.bundle"
    _run(git_dir, ("bundle", "verify", str(bundle.resolve())))
    _run(git_dir, ("bundle", "unbundle", str(bundle.resolve())))
    commands = ["start"]
    for name, oid in manifest["refs"].items():
        if (not name.startswith(("refs/heads/", "refs/lab/", "refs/receipts/"))
                or "\n" in name or "\r" in name):
            raise GuardViolation("snapshot contains a ref outside the owned Git namespaces")
        commands.append(f"create {name} {oid}")
    commands.extend(("prepare", "commit", ""))
    _run(git_dir, ("update-ref", "--stdin"), "\n".join(commands).encode("ascii"))
    shutil.copyfile(source / "lab" / "identity.json", destination / "identity.json")
    backup_store(source / "lab" / "store", destination / "store", registry=refine_registry())
    from ..broker.service import Lab

    with ExperimentStore.open(destination / "store", registry=refine_registry()) as store:
        store.verify(Head(**manifest["head"])).raise_if_failed()
        lab = Lab(destination, store)
        state_subject = store.ledger.subject(STATE)
        if state_subject is None:
            raise GuardViolation("restored store does not contain its replayable v2 refinement lineage")
        state = state_subject.data
        legacy_state = lab.record("state").data
        if (lab.repo.identity != manifest["repo"] or _refs(lab.repo) != manifest["refs"]
                or store.manifest["store_id"] != manifest["store_id"]
                or state["lineage"] != manifest["lineage"] or state["root_commit"] != manifest["root_commit"]
                or state["policy"] != manifest["policy"] or state["pending"]
                or lab.repo.resolve("refs/heads/main") != state["main"]
                or legacy_state["pending"] != "refine/v2/" + state["lineage"]):
            raise GuardViolation("restored refinement repository/store identity or active lineage differs")
        projection = canonical.encode(store.graph.snapshot().to_dict())
        if canonical.sha256_hex(projection) != manifest["projection_sha256"]:
            raise GuardViolation("restored graph projection differs from the verified ledger")
    repo = GitRepository(destination)
    if _refs(repo) != manifest["refs"]:
        raise GuardViolation("restored Git refs differ from the snapshot")


def _remove_owned_origin(origin, repo_id, lineage, anchors):
    from .service import Refinery

    origin = Path(origin).resolve(strict=True)
    with Refinery.open(origin, anchors=anchors) as refinery:
        current = _verify_lineage(refinery)
        if (refinery.repo.identity["repo_id"] != repo_id
                or current["state"]["lineage"] != lineage):
            raise GuardViolation("origin deletion requires the exact broker-owned repo and lineage")
        root = refinery.root
        if root == Path.cwd().resolve() or root in Path.cwd().resolve().parents:
            raise GuardViolation("cannot remove the current workspace or its ancestor")
        for path in root.rglob("*"):
            if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
                raise GuardViolation("refuse refinement lab removal across a symlink/reparse point")
        identity = refinery.repo.identity
    from ..broker.cleanup import remove_tree as remove_owned_tree

    remove_owned_tree(origin)
    if origin.exists():
        raise GuardViolation("owned origin still exists after the specific removal operation")
    return identity


def restore(source, destination, *, anchors, origin):
    """Restore only the current externally anchored snapshot and durably rebind its location."""
    source, manifest = _read_manifest(source)
    destination = _filesystem(destination)
    origin = Path(origin).resolve(strict=True)
    anchor_home = Path(anchors).resolve()
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if (destination.exists() or destination_path.is_relative_to(source_path)
            or source_path.is_relative_to(destination_path) or origin == destination_path
            or origin.is_relative_to(destination_path) or destination_path.is_relative_to(origin)):
        raise GuardViolation("restore source, origin and destination must be distinct non-nested locations")
    identity = manifest["anchor"]["identity"]
    anchor_path = anchor_home / (manifest["store_id"] + ".anchor.sqlite3")
    if not anchor_path.is_file():
        raise GuardViolation("active restore requires the original independently retained authority anchor")
    anchor = AuthorityAnchor(anchor_path, identity, origin)
    anchor_state = anchor.snapshot()
    if (anchor_state["head"] != manifest["anchor"]["head"]
            or anchor_state["pending"] is not None
            or manifest["anchor"]["location"] != str(origin)):
        raise GuardViolation("snapshot is stale, forked or ambiguous relative to the live authority anchor")
    from ..broker.service import Lab
    from .service import Refinery

    with Refinery.open(origin, anchors=anchor_home) as refinery:
        verified = _verify_lineage(refinery, manifest["head"], manifest["refs"])
        if (refinery.repo.identity != manifest["repo"]
                or verified["state"]["lineage"] != manifest["lineage"]
                or refinery.store.manifest["store_id"] != manifest["store_id"]):
            raise GuardViolation("restore origin is not the exact live lineage captured by this snapshot")
    stage = destination.with_name(".restore-refine-" + uuid.uuid4().hex)
    try:
        _restore_files(source, stage, manifest)
        stage.rename(destination)
        _remove_owned_origin(origin, manifest["repo"]["repo_id"], manifest["lineage"], anchor_home)
        anchor.relocate(destination)
        with Refinery.open(destination, anchors=anchor_home) as restored:
            verified = _verify_lineage(restored, manifest["head"], manifest["refs"])
            if (verified["state"]["lineage"] != manifest["lineage"]
                    or verified["anchor"]["head"] != manifest["anchor"]["head"]):
                raise GuardViolation("active restored lineage differs from the current snapshot and anchor")
        return {"root": str(destination), "lineage": manifest["lineage"],
                "head": manifest["head"], "active": True}
    finally:
        if stage.exists():
            remove_tree(stage)


