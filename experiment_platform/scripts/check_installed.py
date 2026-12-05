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


def run(command: list[str], *, expect: int = 0, stdin: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "COGNITIVE_CORE_STORE"}
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(command, input=stdin, capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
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
    refine_entry = [e for e in distribution.entry_points
                    if e.group == "console_scripts" and e.name == "cognitive-core-refine"]
    if len(refine_entry) != 1 or refine_entry[0].value != "cognitive_core.refine.cli:main":
        raise SystemExit(f"refinement entry point not registered as expected: {refine_entry!r}")

    script = console_script()
    refine_script = script.with_name("cognitive-core-refine.exe" if sys.platform == "win32"
                                     else "cognitive-core-refine")
    if not refine_script.is_file():
        raise SystemExit(f"refinement console script not found next to {sys.executable}")
    version = distribution.version
    checks: dict[str, object] = {"version": version, "module": str(location), "script": str(script),
                                 "refinement_script": str(refine_script)}

    for label, command in (("console_script", [str(script)]), ("python_m", [sys.executable, "-m", "cognitive_core"])):
        out = run([*command, "--version"])["stdout"]
        if out != f"cognitive-core {version}":
            raise SystemExit(f"{label} --version printed {out!r}")
    run([str(refine_script), "--help"])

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
            pkg = json.loads(run([*store, "core", "compile", "-k", "build"])["stdout"])["result"]
            ref_file = root / (label + ".json")
            ref_file.write_text(json.dumps(pkg), encoding="utf-8")
            model_arg = ["--package", "@" + str(ref_file)]
            events = [{"operation": op, "source": x, "target": y}
                      for op, x, y in (("add", 2, 3), ("add", 1, 2), ("query", 1, 3))]
            for mode in ("scalar", "vector"):
                stream = [*store, "core", "stream", *model_arg, "--engine", mode, "--events"]
                rows = json.loads(run([*stream, json.dumps(events)])["stdout"])["result"]
                reset = json.loads(run([*stream, json.dumps(events[-1:])])["stdout"])["result"]
                if rows != [[1, 0, 0], [1, 0, 0], [1, 1, 1]] or reset != [[1, 1, 0]]:
                    raise SystemExit(f"{label}: {mode} persisted model or episode reset failed")
            measured = json.loads(run([*store, "core", "evaluate", "development", *model_arg, "-k", "dev"])["stdout"])["result"]
            if not measured["pass"] or measured["correct"] != measured["total"] or measured["total"] != 416:
                raise SystemExit(f"{label}: installed package did not pass the frozen evaluator")
            if label == "console_script":
                manifest = root / "manifest"
                run([*store, "artifact", "get", "--ref", "@" + str(ref_file), "--output", str(manifest)])
                doc = json.loads(manifest.read_bytes())
                for field in ("weights", "ir"):
                    run([*store, "artifact", "get", "--ref", json.dumps(doc[field]), "--output", str(root / field)])
                standalone = [str(script.with_name("cognitive-core-stream" + script.suffix)),
                              "--ir", str(root / "ir"), "--weights", str(root / "weights")]
                for rows, expected in ((events, ["[1,0,0]", "[1,0,0]", "[1,1,1]"]), (events[-1:], ["[1,1,0]"])):
                    lines = run(standalone, stdin="\n".join(map(json.dumps, rows)))["stdout"].splitlines()
                    if lines != expected:
                        raise SystemExit(f"installed standalone stream returned {lines!r}, expected {expected!r}")
            verified = json.loads(run([*store, "store", "verify"])["stdout"])
            if verified["ok"] is not True:
                raise SystemExit(f"{label}: store verify failed: {verified!r}")
            checks[label] = {"store_id": created["store_id"], "verified": True, "replayed_retry": True,
                             "numeric_package": pkg["digest"], "compiled_correct": measured["correct"],
                             "binding_epoch": epoch["artifact"]["digest"], "rejected_control": control["receipt"]["digest"]}
        run([str(script), "--store", str(root / "console_script"), "store", "backup", str(root / "backup")])
        restored = json.loads(run([sys.executable, "-m", "cognitive_core", "--store", str(root / "backup"), "store", "verify"])["stdout"])
        checks["backup_restore_verified"] = restored["ok"] is True

    print(json.dumps({"ok": True, "checks": checks}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
