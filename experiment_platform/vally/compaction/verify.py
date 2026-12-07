"""Independent grader; the stimulus is supplied by grading configuration, not solver output."""

import json
import os
import sys
from pathlib import Path

from cognitive_core import canonical
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.formal.subject import load_subject
from cognitive_core.threshold.checker import certify, require
from cognitive_core.threshold.stimuli import check_walk, development, projection

ws = Path(os.environ.get("EVALUATE_WORKSPACE", "."))
stimulus = sys.argv[1]
ir = canonical.decode_canonical((ws / "subject.ir").read_bytes())
image = (ws / "subject.bin").read_bytes()
metrics = json.loads((ws / "custom_metrics.json").read_bytes())
name = (ws / "name.txt").read_text()
entry = json.loads(Path(__file__).with_name("subjects.json").read_bytes())[name]
if name == "champion-l6":
    load_subject(ir=ir, weights=image)
else:
    certify(ir, image, root=binding_ir())
require(canonical.digest(ir) == entry["ir"] and canonical.sha256_hex(image) == entry["image"], "candidate identity")
cost = projection(image, stimulus, entry["walk"])
require(canonical.encode(cost) == canonical.encode(metrics), f"misreported cost: measured {cost}, claimed {metrics}")
if stimulus == "walk":
    check_walk(image, entry["walk"])
if stimulus == "full-core":
    print(f"development={development(image)}/416", file=sys.stderr)
print(f"{stimulus} {name} verified params={cost['params']}", file=sys.stderr)
