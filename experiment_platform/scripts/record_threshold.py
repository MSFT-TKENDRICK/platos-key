"""Rebuild and freshly check the winning bytes against the original root and pinned comparator."""

import argparse
import json
from pathlib import Path

from cognitive_core import canonical
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import InvalidPayload
from cognitive_core.formal.subject import PINS, load_subject
from cognitive_core.threshold.checker import certify
from cognitive_core.threshold.stimuli import development
from cognitive_core.threshold.synthesis import build
from cognitive_core.threshold.tape import emit

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
log = json.loads((Path(__file__).resolve().parents[1] / "evidence" / "l8-campaign.json").read_bytes())
best = log["candidates"][log["best"]]
ir, _ = build(8, best["policy"])
image = emit(ir)
cert = certify(ir, image, root=binding_ir())
champion = load_subject()
comparator = [champion.report[k] for k in ("stored_parameters", "affine_rows", "edge_weights", "layers")]
if (cert["ir"] != best["certificate"]["ir"] or cert["image"] != best["certificate"]["image"]
        or cert["objective"] != best["certificate"]["objective"] or cert["objective"] >= comparator):
    raise ValueError("unbound winner or no strict root-checked lexicographic improvement")
try:
    compile_ir(ir, CONFIG)
except InvalidPayload as exc:
    if str(exc) != "unsupported CoreIR schema":
        raise
    refusal = str(exc)
else:
    raise RuntimeError("update promotion path: frozen compiler accepted signed rows")
receipt = {"schema": "threshold.proposal/1", "authority": "experiment only; NOT an L6 release",
           "comparison": {"ir": PINS["subject.ir"], "objective": comparator}, "certificate": cert,
           "development_correct": development(image), "l6_build_precondition": refusal}
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "subject.ir").write_bytes(canonical.encode(ir))
(args.out / "subject.bin").write_bytes(image)
(args.out / "proposal.json").write_bytes(canonical.encode(receipt))
print("Verified proposal", cert["objective"], "vs", comparator, "; L6:", refusal)
