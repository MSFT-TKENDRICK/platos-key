"""Verify the finite instance and require a semantic rejection, not a bad invocation."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("verus", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
pin = json.loads((here.parents[1] / "experiment_platform/src/cognitive_core/formal/toolchain.json").read_bytes())
version = subprocess.check_output([args.verus, "--version"], text=True)
if pin["verus"] not in version:
    raise SystemExit(f"verifier version mismatch: {version}")
proofs = {}
for name, positive in (("rank_one.rs", True), ("false_tail.rs", False)):
    source = here/name
    flags = ["--crate-type=lib", "--num-threads", "1", "--rlimit", "10"]
    run = subprocess.run([args.verus, *flags, source.name], cwd=here, capture_output=True,
                         text=True, timeout=100)
    log = run.stdout+run.stderr
    valid = (run.returncode == 0 and re.search(r"\b[1-9]\d* verified,\s*0 errors", log) if positive else
             run.returncode != 0 and "postcondition not satisfied" in log and
             re.search(r"0 verified,\s*1 errors?", log))
    if not valid:
        raise SystemExit(f"unexpected verifier result for {name}: {log}")
    proofs[name] = {"flags": flags, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "exit": run.returncode, "log": log}
args.output.write_text(json.dumps({"version": version, "proofs": proofs}, indent=2)+"\n",
                       encoding="utf-8", newline="\n")
print("Finite tail obligation verified; false bound rejected.")
