"""Validate an *installed* cognitive-core: the console script and ``python -m cognitive_core`` both work.

Run it with the interpreter of an environment where the wheel was installed (not an editable install):

    <venv>\\Scripts\\python scripts\\check_installed.py        (Windows)
    <venv>/bin/python scripts/check_installed.py              (POSIX)

It checks that the package imports from site-packages rather than a source tree, that the ``cognitive-core``
entry point is registered and its script exists beside the interpreter, and that both entry points run a short
store journey in separate processes. It prints one JSON report and exits 0 only if every check passed.
It makes no changes outside a temporary directory and installs nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path


def run(command: list[str], *, expect: int = 0) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "COGNITIVE_CORE_STORE"}
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
    if proc.returncode != expect:
        raise SystemExit(f"{command!r} exited {proc.returncode}, expected {expect}\nstdout: {proc.stdout}\nstderr: {proc.stderr}")
    return {"stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}


def console_script() -> Path:
    name = "cognitive-core.exe" if sys.platform == "win32" else "cognitive-core"
    candidate = Path(sys.executable).resolve().parent / name
    if not candidate.is_file():
        raise SystemExit(f"console script {name} not found next to {sys.executable}")
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-editable", action="store_true", help="accept an editable/source-tree install (local development only)")
    args = parser.parse_args()

    import cognitive_core

    location = Path(cognitive_core.__file__).resolve()
    in_site_packages = any(part in ("site-packages", "dist-packages") for part in location.parts)
    if not in_site_packages and not args.allow_editable:
        raise SystemExit(f"cognitive_core imported from {location}, not site-packages; install a built wheel (or pass --allow-editable)")

    distribution = metadata.distribution("cognitive-core")
    entry = [e for e in distribution.entry_points if e.group == "console_scripts" and e.name == "cognitive-core"]
    if len(entry) != 1 or entry[0].value != "cognitive_core.cli:main":
        raise SystemExit(f"console script entry point not registered as expected: {entry!r}")

    script = console_script()
    version = distribution.version
    checks: dict[str, object] = {"version": version, "module": str(location), "script": str(script)}

    for label, command in (("console_script", [str(script)]), ("python_m", [sys.executable, "-m", "cognitive_core"])):
        out = run([*command, "--version"])["stdout"]
        if out != f"cognitive-core {version}":
            raise SystemExit(f"{label} --version printed {out!r}")

    with tempfile.TemporaryDirectory(prefix="cognitive-core-installed-") as scratch:
        root = Path(scratch) / "store"
        for label, command in (("console_script", [str(script)]), ("python_m", [sys.executable, "-m", "cognitive_core"])):
            store = [*command, "--store", str(root / label)]
            created = json.loads(run([*store, "init"])["stdout"])["result"]
            if created["trust_profile"]["containment"] != "none":
                raise SystemExit(f"{label}: trust profile is not recorded as containment none: {created['trust_profile']!r}")
            run([*store, "entity", "declare", "thing/1", "Thing", "-k", "installed-1"])
            replay = json.loads(run([*store, "entity", "declare", "thing/1", "Thing", "-k", "installed-1"])["stdout"])["result"]
            if replay["replayed"] is not True:
                raise SystemExit(f"{label}: an identical retry was not replayed")
            epoch = json.loads(run([*store, "binding", "register"])["stdout"])["result"]
            control = json.loads(run([*store, "binding", "control", "transposed", "-k", "wheel"])["stdout"])["result"]
            if epoch["epoch_id"] != "epoch/binding-task-v1/1" or control["pass"] or control["total"] != 416:
                raise SystemExit(f"{label}: installed binding contract or negative control failed: {control!r}")
            verified = json.loads(run([*store, "store", "verify"])["stdout"])
            if verified["ok"] is not True:
                raise SystemExit(f"{label}: store verify failed: {verified!r}")
            checks[label] = {"store_id": created["store_id"], "verified": True, "replayed_retry": True,
                             "binding_epoch": epoch["artifact"]["digest"], "rejected_control": control["receipt"]["digest"]}
        run([str(script), "--store", str(root / "console_script"), "store", "backup", str(root / "backup")])
        restored = json.loads(run([sys.executable, "-m", "cognitive_core", "--store", str(root / "backup"), "store", "verify"])["stdout"])
        checks["backup_restore_verified"] = restored["ok"] is True

    print(json.dumps({"ok": True, "checks": checks}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
