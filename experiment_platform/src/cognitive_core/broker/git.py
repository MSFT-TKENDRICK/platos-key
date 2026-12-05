"""Owned bare repositories, tree-object validation and byte-preserving exports."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from .. import canonical
from ..errors import GuardViolation

ALLOWED = frozenset({"core.ir.json", "config.json", "package.ref.json", "runtime.ref.json",
                     "epoch.ref.json", "treatment.ref.json", "registry.json"})
MAX_BLOB = 1024 * 1024
OID = re.compile(r"^[0-9a-f]{40}$")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)", re.I)


def validate_path(name: str) -> None:
    parts = name.split("/")
    if (not name.isascii() or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or any(c in name for c in "\\:*?\"<>|")
            or any(not p or p in (".", "..") or p.endswith((".", " "))
                   or p.lower() in (".git", ".gitattributes", ".gitmodules")
                   or p.lower().startswith("git~") or RESERVED.match(p) for p in parts)):
        raise GuardViolation(f"unsafe Git path {name!r}")


def _oid(value: str) -> str:
    if not OID.fullmatch(value):
        raise GuardViolation("expected a full SHA-1 Git object identity")
    return value


def _run(directory: Path, args: tuple[str, ...], data: bytes | None = None) -> bytes:
    # Keep the real host's system/global safety policies. Discard repository/command
    # injection variables, but retain the two explicit global/system config paths.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_") or k in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM")}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_AUTHOR_NAME": "Local lab broker",
                "GIT_AUTHOR_EMAIL": "broker@localhost", "GIT_COMMITTER_NAME": "Local lab broker",
                "GIT_COMMITTER_EMAIL": "broker@localhost"})
    hooks = directory.parent / "empty-hooks"
    hooks.mkdir(exist_ok=True)
    if any(hooks.iterdir()):
        raise GuardViolation("broker hooks directory is not empty")
    config = {"core.hooksPath": str(hooks), "core.autocrlf": "false", "core.eol": "lf",
              "core.attributesFile": os.devnull, "commit.gpgSign": "false", "tag.gpgSign": "false",
              "core.fsmonitor": "false", "gc.auto": "0", "maintenance.auto": "false",
              "core.longpaths": "true",
              "protocol.allow": "never", "protocol.file.allow": "always",
              "transfer.fsckObjects": "true", "fetch.fsckObjects": "true",
              "core.logAllRefUpdates": "true", "core.quotePath": "false"}
    command = ["git", "--no-pager"]
    for k, v in config.items():
        if os.name == "nt" and v.startswith("\\\\?\\"):
            v = "\\\\" + v[8:] if v.startswith("\\\\?\\UNC\\") else v[4:]
        command.extend(("-c", f"{k}={v}"))
    def git_path(value):
        if os.name == "nt" and value.startswith("\\\\?\\"):
            return "\\\\" + value[8:] if value.startswith("\\\\?\\UNC\\") else value[4:]
        return value

    command.extend(("--git-dir", str(directory), *args))
    command = [git_path(value) for value in command]
    proc = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode:
        raise GuardViolation(f"Git {args[0]} failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


class GitRepository:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.git_dir = self.root / "repo.git"
        self.identity = canonical.decode_canonical((self.root / "identity.json").read_bytes())
        if self.identity.get("format") != "broker-owned-lab/1":
            raise GuardViolation("not a broker-owned local lab")
        self.initial = self.identity["initial"]
        _oid(self.initial)
        if self.git("config", "--local", "--get", "core.bare").strip() != b"true":
            raise GuardViolation("lab repository must remain bare")
        if self.git("remote").strip():
            raise GuardViolation("lab repositories must not have real remotes")
        if self.resolve("refs/lab/genesis") != self.initial:
            raise GuardViolation("lab genesis ref changed")

    @classmethod
    def create(cls, root: Path) -> GitRepository:
        root = Path(root).resolve()
        if root.exists() and any(root.iterdir()):
            raise GuardViolation("lab destination must be empty")
        root.mkdir(parents=True, exist_ok=True)
        git_dir = root / "repo.git"
        _run(git_dir, ("init", "--bare", "--object-format=sha1", "--initial-branch=main",
                       "--template=", str(git_dir)))
        tree = _run(git_dir, ("mktree",), b"").strip().decode()
        initial = _run(git_dir, ("commit-tree", tree), b"Broker-owned lab genesis\n").strip().decode()
        _run(git_dir, ("update-ref", "--stdin"), (
            f"start\ncreate refs/heads/main {initial}\ncreate refs/lab/genesis {initial}\nprepare\ncommit\n").encode())
        (root / "identity.json").write_bytes(canonical.encode({
            "format": "broker-owned-lab/1", "repo_id": str(uuid.uuid4()), "object_format": "sha1", "initial": initial,
        }))
        return cls(root)

    def git(self, *args: str, data: bytes | None = None) -> bytes:
        return _run(self.git_dir, args, data)

    def resolve(self, ref: str, *, missing: bool = False) -> str | None:
        found = {line.split()[1]: line.split()[0] for line in
                 self.git("for-each-ref", "--format=%(objectname) %(refname)").decode().splitlines()}
        if ref not in found and not missing:
            raise GuardViolation(f"missing Git ref {ref}")
        return found.get(ref)

    def tree_oid(self, commit: str) -> str:
        return self.git("rev-parse", _oid(commit) + "^{tree}").strip().decode()

    def tree(self, commit: str) -> dict[str, bytes]:
        _oid(commit)
        rows = self.git("ls-tree", "-rtz", "--full-tree", commit).split(b"\0")
        result: dict[str, bytes] = {}
        seen: set[str] = set()
        total = 0
        for row in rows:
            if not row:
                continue
            header, raw_name = row.split(b"\t", 1)
            try:
                name = raw_name.decode("ascii")
            except UnicodeDecodeError as exc:
                raise GuardViolation("only portable ASCII Git paths are supported") from exc
            validate_path(name)
            mode, kind, oid = header.decode().split()
            if name.lower() in seen or name not in ALLOWED or mode != "100644" or kind != "blob":
                raise GuardViolation(f"disallowed Git tree entry {name!r} ({mode} {kind})")
            seen.add(name.lower())
            length = int(self.git("cat-file", "-s", oid))
            total += length
            if length > MAX_BLOB or total > 8 * MAX_BLOB:
                raise GuardViolation("Git blob/tree size limit exceeded")
            result[name] = self.git("cat-file", "blob", oid)
        return result

    def commit(self, files: dict[str, bytes], parent: str, message: str) -> str:
        _oid(parent)
        rows = []
        for name, data in sorted(files.items()):
            validate_path(name)
            if name not in ALLOWED or len(data) > MAX_BLOB:
                raise GuardViolation("path outside controller allowlist or oversized blob")
            oid = self.git("hash-object", "-w", "--stdin", data=data).strip().decode()
            rows.append(f"100644 blob {oid}\t{name}\0".encode())
        tree = self.git("mktree", "-z", data=b"".join(rows)).strip().decode()
        commit = self.git("commit-tree", tree, "-p", parent, data=(message + "\n").encode()).strip().decode()
        self.tree(commit)
        return commit

    def candidate(self, name: str, files: dict[str, bytes], parent: str) -> dict:
        if not NAME.fullmatch(name):
            raise GuardViolation("candidate name must be a portable lower-case slug")
        commit = self.commit(files, parent, f"Candidate {name}")
        branch = f"refs/heads/experiments/{name}"
        self.git("update-ref", "--stdin", data=f"create {branch} {commit}\n".encode())
        worktree = self.root / "worktrees" / name
        worktree.parent.mkdir(exist_ok=True)
        self.git("worktree", "add", "--no-checkout", str(worktree), branch)
        return {"commit": commit, "tree": self.tree_oid(commit), "base": parent,
                "branch": branch, "worktree": str(worktree), "repo_id": self.identity["repo_id"]}

    def import_candidate(self, name: str, source: Path, commit: str, parent: str) -> dict:
        verified = self.quarantine_tree(source, commit)
        result = self.candidate(name, verified, parent)
        return {**result, "imported_commit": commit}

    def quarantine_tree(self, source: Path, commit: str) -> dict[str, bytes]:
        source = Path(source).resolve(strict=True)
        _oid(commit)
        quarantine = self.root / "quarantine"
        quarantine.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="import-", dir=quarantine) as temporary:
            repo = GitRepository.create(Path(temporary))
            objects = source / "objects"
            if (not objects.is_dir() or objects.is_symlink()
                    or getattr(objects.lstat(), "st_file_attributes", 0) & 0x400):
                raise GuardViolation("import requires a local Git object directory, not a transport URL")
            total = 0
            # Never invoke the sender's upload-pack or import its config/hooks/alternates.
            # Copy bytes into broker-owned quarantine, then ask Git to verify the objects.
            for path in objects.rglob("*"):
                relative = path.relative_to(objects)
                if (path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400
                        or path.name in ("alternates", "http-alternates") or path.suffix == ".promisor"):
                    raise GuardViolation("external object indirection is forbidden")
                if path.is_file():
                    total += path.stat().st_size
                    if total > 64 * MAX_BLOB:
                        raise GuardViolation("quarantine object-byte budget exceeded")
                    target = repo.git_dir / "objects" / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if target.read_bytes() != path.read_bytes():
                            raise GuardViolation("quarantine object collision differs in bytes")
                    else:
                        shutil.copyfile(path, target)
            repo.git("fsck", "--full", "--no-reflogs", commit)
            return repo.tree(commit)

    def export(self, commit: str, destination: Path, storage: str) -> dict:
        if storage != "copy-allowed":
            raise GuardViolation("storage profile must explicitly allow copies; use OverlayTree for strict CoW")
        files = self.tree(commit)
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            (destination / name).write_bytes(data)
        if {p.name: p.read_bytes() for p in destination.iterdir()} != files:
            raise GuardViolation("materialized bytes do not match Git blobs")
        return {"commit": commit, "tree": self.tree_oid(commit), "closure": closure(files),
                "storage": {"mode": storage, "filesystem_cow": False, "shared_git_objects": True,
                            "immutable_artifacts": True}}

    def promote(self, commit: str, expected: str, receipt: str) -> None:
        _oid(commit)
        _oid(expected)
        if not re.fullmatch(r"refs/receipts/[a-zA-Z0-9-]+", receipt):
            raise GuardViolation("invalid receipt ref")
        # Binary subprocess input is deliberate: Windows text mode would insert CR.
        self.git("update-ref", "--stdin", data=(
            f"start\nupdate refs/heads/main {commit} {expected}\n"
            f"create {receipt} {commit}\nprepare\ncommit\n").encode("ascii"))


def closure(files: dict[str, bytes]) -> dict:
    return {name: {"sha256": canonical.sha256_hex(data), "length": len(data)} for name, data in sorted(files.items())}
