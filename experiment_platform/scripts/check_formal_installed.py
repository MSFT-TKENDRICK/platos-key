"""Run the installed wheel away from the checkout; archive raw proofs and sabotage receipts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--verus", type=Path, required=True)
parser.add_argument("--archive", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
archive_out = args.output.resolve()
if archive_out.exists():
    raise SystemExit("Output archive already exists; choose a new evidence occurrence")
commands = []


def run(argv, cwd, success=True):
    command = [sys.executable, "-I", "-m", "cognitive_core.formal.cli", *argv]
    p = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=900)
    commands.append({"command": command, "cwd": str(cwd), "exit_code": p.returncode,
                     "stdout": p.stdout, "stderr": p.stderr, "expected_success": success})
    if (p.returncode == 0) != success:
        raise RuntimeError(f"Installed check failed: {command}\n{p.stdout}\n{p.stderr}")
    return p


def reseal(folder, doc):
    target = folder / "receipt.json"
    target.write_text(json.dumps(doc, sort_keys=True) + "\n")
    (folder / "receipt.sha256").write_text(hashlib.sha256(target.read_bytes()).hexdigest() + "\n")


with tempfile.TemporaryDirectory(prefix="formal-installed-") as temp:
    work = Path(temp)
    good = work / "checked"
    # -I excludes PYTHONPATH, user site and the checkout from module discovery.
    run(["check", "--verus", str(args.verus.resolve()), "--archive", str(args.archive.resolve()),
         "--out", str(good)], work)
    inspected = run(["inspect", str(good)], work)
    if json.loads(inspected.stdout) != {
        "status": "ARCHIVED_ONLY", "live_authority": False,
        "receipt_sha256": (good / "receipt.sha256").read_text().strip(),
    }:
        raise RuntimeError("Inspection improperly grants authority")
    bad = work / "tampered"
    shutil.copytree(good, bad)
    proof = bad / "core.rs"
    original = proof.read_bytes()
    proof.write_bytes(original + b"\n// changed proof\n")
    run(["inspect", str(bad)], work, success=False)
    proof.write_bytes(original)
    original_receipt = json.loads((good / "receipt.json").read_text())
    for mutation in ("source", "subject", "gate", "assumption"):
        doc = json.loads(json.dumps(original_receipt))
        if mutation == "source":
            doc["source_closure"]["formal/subject.py"] = "0" * 64
        elif mutation == "subject":
            doc["subject"]["subject.bin"] = "0" * 64
        elif mutation == "gate":
            doc["obligations"].pop()
        else:
            doc["assumptions_sha256"] = "0" * 64
        reseal(bad, doc)
        run(["inspect", str(bad)], work, success=False)
    run(["check", "--verus", str(work / "missing"), "--archive", str(args.archive.resolve()),
         "--out", str(work / "missing-tool")], work, success=False)
    failure = json.loads((work / "missing-tool" / "failure.json").read_text())
    if failure["status"] != "UNKNOWN":
        raise RuntimeError("Missing proof tool was not marked UNKNOWN")
    archive_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_out, "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(good.rglob("*")):
            if path.is_file():
                z.write(path, str(path.relative_to(good)).replace("\\", "/"))
        z.writestr("installed-commands.json", json.dumps(commands, sort_keys=True, indent=2))
        z.writestr("missing-tool.json", json.dumps(failure, sort_keys=True, indent=2))
        project = Path(__file__).resolve().parents[1]
        for name in ("pyproject.toml", "README.md", "scripts/setup_formal.py",
                     "scripts/check_formal_installed.py", "scripts/extract_formal_subject.py",
                     "docs/l7-formal-assurance.md"):
            z.write(project / name, "reproduction/" + name)
        runtime = json.loads((good / "runtime.json").read_text())
        z.writestr("reproduction/runtime-constraints.txt",
                   f"numpy=={runtime['numpy']}\npsutil=={runtime['psutil']}\n")
    # Reopen the actual archive, not the original directory.
    reopened = work / "reopened"
    with zipfile.ZipFile(archive_out) as z:
        z.extractall(reopened)
    run(["inspect", str(reopened)], work)
    with zipfile.ZipFile(archive_out, "a", zipfile.ZIP_DEFLATED) as z:
        z.writestr("archive-reopen.json", json.dumps(commands[-1], sort_keys=True, indent=2))
    print(json.dumps({"engineering": "CHECKED", "scientific": "NOT_RUN", "gates": 10,
                      "installed_sabotages_rejected": 6,
                      "archive": str(archive_out),
                      "sha256": hashlib.sha256(archive_out.read_bytes()).hexdigest()}))
