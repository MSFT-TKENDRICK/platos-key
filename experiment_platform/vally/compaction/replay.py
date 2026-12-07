"""Vally searches actual emitted tapes; the offline qualification cache is not release authority."""

import json
from pathlib import Path

from cognitive_core import canonical
from cognitive_core.compiled.runtime import unpack
from cognitive_core.threshold.campaign import campaign
from cognitive_core.threshold.checker import Rejected


def select(strategy):
    qualified = json.loads(Path("qualified.json").read_bytes())

    def measure(ir, image, *, root):
        image_id = canonical.sha256_hex(image)
        ir_id = canonical.digest(ir)
        if qualified.get(image_id) != ir_id:
            raise Rejected(f"no prior full-domain qualification for {image_id}")
        h, _, _ = unpack(image)
        rows, wires = map(sum, zip(*h["layers"], strict=True))
        return {"ir": ir_id, "image": image_id, "objective": [rows+wires, rows, wires, len(h["layers"])]}

    log, static, best = campaign(8, grade=measure, static_only=strategy == "static-greedy-threshold")
    Path("search.json").write_text(json.dumps({"static": static, "best": best, "candidates": log}))
    return log[best]["policy"]
