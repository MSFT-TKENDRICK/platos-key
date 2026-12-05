"""Explicit OverlayFS file copy-up. Mounting is opt-in, never a fallback or an isolation claim."""

import os
import platform
import subprocess
from pathlib import Path

from .. import canonical
from ..errors import GuardViolation
from .git import ALLOWED, MAX_BLOB, validate_path


def usage(root: Path) -> dict:
    stats = [p.stat() for p in root.rglob("*") if p.is_file()]
    return {"logical_bytes": sum(s.st_size for s in stats),
            "allocated_bytes": sum(s.st_blocks * 512 for s in stats) if hasattr(os.stat(root), "st_blocks") else None}


class OverlayTree:
    def __init__(self, root: Path, files: dict[str, bytes], *, allow_mount: bool = False):
        self.root = Path(root).resolve()
        self.lower, self.upper, self.work, self.merged = (self.root / name for name in ("lower", "upper", "work", "merged"))
        self.files = files
        self.allow_mount = allow_mount
        self.mounted = False

    def _deny(self, reason: str):
        (self.root / "diagnostic.json").write_bytes(canonical.encode({
            "requested": "overlayfs", "supported": False, "reason": reason, "fallback": None,
        }))
        raise GuardViolation("OverlayFS unavailable: " + reason)

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=False)
        if not self.allow_mount or platform.system() != "Linux" or os.geteuid() != 0:
            self._deny("requires Linux, explicit mount authorization and effective root in a confined runner")
        if any(c in str(self.root) for c in ",:\n"):
            self._deny("mount path contains option delimiters")
        for name, data in self.files.items():
            validate_path(name)
            if name not in ALLOWED or len(data) > MAX_BLOB:
                self._deny("input is not an allowed numeric data tree")
        for path in (self.lower, self.upper, self.work, self.merged):
            path.mkdir()
        for name, data in self.files.items():
            (self.lower / name).write_bytes(data)
        proc = subprocess.run(["mount", "-t", "overlay", "overlay", "-o",
                               f"lowerdir={self.lower},upperdir={self.upper},workdir={self.work}", str(self.merged)],
                              capture_output=True)
        if proc.returncode:
            self._deny(proc.stderr.decode(errors="replace").strip())
        self.mounted = True
        return self

    def report(self):
        return {"mode": "overlayfs-file-copy-up", "filesystem_cow": self.mounted,
                "block_reflink_claim": False, "lower": usage(self.lower), "upper": usage(self.upper),
                "merged": usage(self.merged)}

    def __exit__(self, *exc):
        if self.mounted:
            proc = subprocess.run(["umount", str(self.merged)], capture_output=True)
            if proc.returncode:
                raise GuardViolation("OverlayFS cleanup failed: " + proc.stderr.decode(errors="replace"))
            self.mounted = False
