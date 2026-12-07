"""Probe the real L6 anchored build, before any proposal or confirmation exists."""

import argparse
import json
from pathlib import Path

from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import InvalidPayload
from cognitive_core.refine.service import Refinery
from cognitive_core.threshold.synthesis import build as threshold

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--anchors", type=Path, required=True)
args = parser.parse_args()
log = json.loads((Path(__file__).resolve().parents[1] / "evidence" / "l8-campaign.json").read_bytes())
winner, _ = threshold(8, log["candidates"][log["best"]]["policy"])
with Refinery.open(args.root, anchors=args.anchors) as refinery:
    basis = refinery.proposal_basis()
    if basis["comparator"]["ir"]["digest"] != "dd08589294ca95af3002c661d4be53da553a324df2b74ab727b28ec3615b7b1f":
        raise RuntimeError("not the exact L6 comparator")
    head = refinery.store.ledger.head()
    try:
        with refinery.evidence_session() as session:
            build(session, winner, CONFIG, key="threshold-v1-probe", regime="supplied-coreir")
    except InvalidPayload as exc:
        if str(exc) != "unsupported CoreIR schema":
            raise
        print(f"L6 anchored build refused: {exc}; no importable package")
    else:
        raise RuntimeError("L6 unexpectedly accepted the signed-row schema")
    if head != refinery.store.ledger.head():
        raise RuntimeError("failed probe moved the authority ledger")
