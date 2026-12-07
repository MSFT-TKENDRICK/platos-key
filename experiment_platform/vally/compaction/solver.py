"""Rebuild one named candidate selected in the verified campaign."""

import json
import sys
from pathlib import Path

from cognitive_core import canonical
from cognitive_core.formal.subject import load_subject
from cognitive_core.threshold.stimuli import projection
from cognitive_core.threshold.synthesis import build
from cognitive_core.threshold.tape import emit
from replay import select

strategy = sys.argv[1]
stimulus = Path("stimulus.txt").read_text().strip()
key = "searched-threshold" if strategy in ("wrong", "underreport") else strategy
if key == "champion-l6":
    subject = load_subject()
    ir, image, walk = subject.ir, subject.weights, 458
else:
    policies = json.loads(Path("policies.json").read_bytes())
    policy = select(key) if stimulus == "full-core" else policies[key]
    ir, walk = build(8, policy)
    if strategy == "wrong":
        ir["outputs"][2] = ir["outputs"][1]
    image = emit(ir)
metrics = projection(image, stimulus, walk)
if strategy == "underreport":
    metrics["params"] -= 1
Path("subject.ir").write_bytes(canonical.encode(ir))
Path("subject.bin").write_bytes(image)
Path("name.txt").write_text(key)
Path("custom_metrics.json").write_text(json.dumps(metrics))
print(stimulus, strategy, metrics)
