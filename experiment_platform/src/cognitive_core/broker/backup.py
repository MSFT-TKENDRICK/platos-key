"""A consistent, verified local restore package; not a cross-store atomic transaction."""

import os
import shutil
import uuid
from pathlib import Path

from .. import canonical
from ..errors import GuardViolation
from ..ledger import Head
from ..store import backup_store
from .events import sid
from .git import GitRepository, _run
from .cleanup import remove_tree


def _filesystem(path):
    absolute = str(Path(path).resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        absolute = "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
    return Path(absolute)


def _refs(repo):
    return {line.split()[1]: line.split()[0] for line in
            repo.git("for-each-ref", "--format=%(objectname) %(refname)").decode().splitlines()}


def _files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise GuardViolation("snapshot must not contain symlinks")
        if path.is_file() and path != root / "snapshot.json":
            data = path.read_bytes()
            result[path.relative_to(root).as_posix()] = {"sha256": canonical.sha256_hex(data), "length": len(data)}
    return result


def verify_lab(lab, *, verify_store=True):
    if verify_store:
        lab.store.verify().raise_if_failed()
    state = lab.record("state").data
    if state["pending"]:
        raise GuardViolation("unresolved intent must be reconciled before snapshot")
    if state["main"] != lab.repo.resolve("refs/heads/main"):
        raise GuardViolation("snapshot main differs from command-side selection")
    for record in lab.store.ledger.subjects(sid("candidate") + "/"):
        if record.state != "committed" or lab.repo.resolve(record.data["branch"]) != record.data["commit"]:
            raise GuardViolation("snapshot has incomplete or changed candidate")
        lab.repo.tree(record.data["commit"])
    for record in lab.store.ledger.subjects(sid("integration") + "/"):
        if record.state != "prepared":
            raise GuardViolation("snapshot has incomplete integration")
        if lab.repo.resolve("refs/heads/integrations/" + record.data["request"]) != record.data["commit"]:
            raise GuardViolation("snapshot integration ref changed")
        if lab.repo.tree_oid(record.data["commit"]) != record.data["tree"]:
            raise GuardViolation("snapshot integration tree changed")
    for record in lab.store.ledger.subjects(sid("promotion") + "/"):
        if record.state == "abandoned" and lab.repo.resolve(record.data["receipt_ref"], missing=True) is None:
            continue
        if record.state != "completed" or lab.repo.resolve(record.data["receipt_ref"]) != record.data["commit"]:
            raise GuardViolation("snapshot receipt/intent mismatch")


def backup(lab, destination):
    destination = _filesystem(destination)
    if destination.exists():
        raise GuardViolation("snapshot destination already exists")
    stage = destination.with_name(".l4-" + uuid.uuid4().hex[:12])
    stage.mkdir(parents=True)
    try:
        verify_lab(lab)
        # Broker commands serialize via this writer. Compare refs before/after as
        # well: Git-only external edits do not participate in SQLite locking.
        with lab.store.ledger.transact():
            verify_lab(lab, verify_store=False)
            head = lab.store.ledger.head()
            refs = _refs(lab.repo)
            inner = stage / "lab"
            inner.mkdir()
            (inner / "identity.json").write_bytes((lab.root / "identity.json").read_bytes())
            lab.repo.git("bundle", "create", str(stage / "history.bundle"), "--all")
            backup_store(lab.store.root, inner / "store")
            if _refs(lab.repo) != refs or lab.store.ledger.head() != head:
                raise GuardViolation("snapshot changed while collecting components")
        from ..store import ExperimentStore
        with ExperimentStore.open(inner / "store") as copied:
            copied.verify(head).raise_if_failed()
            projection = copied.graph.snapshot()
            graph = canonical.encode(projection.to_dict())
        (stage / "projection.json").write_bytes(graph)
        manifest = {"schema": "lab.restore/1", "repo": lab.repo.identity, "refs": refs,
                    "head": {"seq": head.seq, "event_hash": head.event_hash},
                    "projection_sha256": canonical.sha256_hex(graph), "files": _files(stage)}
        (stage / "snapshot.json").write_bytes(canonical.encode(manifest))
        stage.rename(destination)
        return {"snapshot": str(destination), "manifest_sha256": canonical.digest(manifest),
                "head": manifest["head"], "refs": refs}
    finally:
        if stage.exists():
            remove_tree(stage)


def restore(source, destination):
    source, destination = _filesystem(source), _filesystem(destination)
    if destination.exists():
        raise GuardViolation("restore destination already exists")
    manifest = canonical.decode_canonical((source / "snapshot.json").read_bytes())
    if manifest.get("schema") != "lab.restore/1" or manifest["files"] != _files(source):
        raise GuardViolation("snapshot component digest/length mismatch")
    stage = destination.with_name(".l4-" + uuid.uuid4().hex[:12])
    stage.mkdir(parents=True)
    try:
        git_dir = stage / "repo.git"
        _run(git_dir, ("init", "--bare", "--object-format=sha1", "--initial-branch=main",
                       "--template=", str(git_dir)))
        _run(git_dir, ("bundle", "verify", str((source / "history.bundle").resolve())))
        _run(git_dir, ("bundle", "unbundle", str((source / "history.bundle").resolve())))
        commands = ["start"]
        for name, oid in manifest["refs"].items():
            if not name.startswith(("refs/heads/", "refs/lab/", "refs/receipts/")) or "\n" in name:
                raise GuardViolation("unexpected snapshot ref namespace")
            commands.append(f"create {name} {oid}")
        commands.extend(("prepare", "commit", ""))
        _run(git_dir, ("update-ref", "--stdin"), "\n".join(commands).encode())
        shutil.copyfile(source / "lab" / "identity.json", stage / "identity.json")
        backup_store(source / "lab" / "store", stage / "store")
        from .service import Lab
        with Lab.open(stage) as restored:
            verify_lab(restored)
            reservation = restored.store.ledger.subject("run/" + restored.record("state").data["confirmation_run"])
            if reservation is None or reservation.state not in ("completed", "failed", "censored", "invalidated"):
                raise GuardViolation("unconsumed or unfinished confirmation snapshot cannot be operationally restored")
            if restored.repo.identity != manifest["repo"] or _refs(restored.repo) != manifest["refs"]:
                raise GuardViolation("snapshot Git identity/reference mismatch")
            restored.store.verify(Head(**manifest["head"])).raise_if_failed()
            graph = canonical.encode(restored.store.graph.snapshot().to_dict())
            if canonical.sha256_hex(graph) != manifest["projection_sha256"]:
                raise GuardViolation("snapshot projection disagrees with ledger replay")
        stage.rename(destination)
        return {"root": str(destination), "repo": manifest["repo"], "head": manifest["head"]}
    finally:
        if stage.exists():
            remove_tree(stage)
