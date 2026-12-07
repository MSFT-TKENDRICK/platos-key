"""Extract only verified IR/image identity pairs from the complete campaign journal."""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
log = json.loads((here.parents[1] / "evidence" / "l8-campaign.json").read_bytes())
cache = {c["image"]: c["ir"] for row in log["candidates"] if (c := row.get("certificate"))
         and c["equivalent"] and c["binary"]}
(here / "qualified.json").write_text(json.dumps(cache, sort_keys=True, indent=2)+"\n", encoding="utf-8")
