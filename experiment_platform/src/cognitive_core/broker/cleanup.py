"""Removal of one verified broker-owned disposable lab, never an arbitrary worktree."""

import os
import shutil
import stat
from pathlib import Path

from ..errors import GuardViolation


def remove_tree(path: Path):
    def writable_then_retry(function, name, exc):
        if not isinstance(exc[1], PermissionError):
            raise exc[1]
        os.chmod(name, stat.S_IWRITE | stat.S_IREAD)
        function(name)
    shutil.rmtree(path, onerror=writable_then_retry)


def remove_lab(root: Path, expected_repo_id: str):
    from .service import Lab
    root = Path(root).resolve()
    with Lab.open(root) as lab:
        if lab.repo.identity["repo_id"] != expected_repo_id:
            raise GuardViolation("lab deletion requires its exact enrolled repository identity")
        if root == Path.cwd().resolve() or root in Path.cwd().resolve().parents:
            raise GuardViolation("cannot remove current workspace or its ancestor")
        for path in root.rglob("*"):
            if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
                raise GuardViolation("refuse lab removal across a symlink/reparse point")
    remove_tree(root)
    return {"removed_repo_id": expected_repo_id, "root": str(root), "removed": not root.exists()}
