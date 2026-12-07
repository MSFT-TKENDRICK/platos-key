"""Use the pinned L7 process/result checker without editing its ten proof gates."""

import argparse
import json
from pathlib import Path

from cognitive_core.formal.evidence import digest, invoke, result

parser = argparse.ArgumentParser()
parser.add_argument("--verus", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
directory = Path(__file__).resolve().parents[1] / "threshold_proofs"
records = []
for name, count, site in [("signed", 2, None), ("false_unconditional", 1, "else { 0 }) <= 1")]:
    path = directory / (name + ".rs")
    log = invoke([str(args.verus.resolve()), path.name, "--num-threads", "1", "--rlimit", "10",
                  "--output-json"], cwd=directory, timeout=600)
    checked = result(log, positive=site is None, expected_count=count, failure_site=site)
    records.append({"name": name, "source": digest(path.read_bytes()), "result": checked,
                    "exit_code": log["exit_code"], "stdout": log["stdout"], "stderr": log["stderr"]})
args.out.write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
print("Signed row proved; dropping the binarity premise failed the intended postcondition.")
