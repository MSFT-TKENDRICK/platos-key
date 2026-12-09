"""Parse a blind review panel's answers into per-entry verdicts.

Usage: python scripts/panel_adjudicate.py PANEL            (3 or 4)
       python scripts/panel_adjudicate.py REVIEW_JSON PACKET TOKENS_JSON OUT_JSON
PANEL reads evidence/knowledge/panel<PANEL>-{review.json,packet.txt,tokens.json} and writes
panel<PANEL>-adjudication.json.

Reviewers were asked for one '<entry-id> :: CONFIRM|DISPUTE|CANNOT_VERIFY :: bucket :: reason' line per packet entry
plus 'TOKEN S<n> <token>' lines, but the free-text answers vary: some join the lines with ' || ' inside one string,
some list 'CONFIRM: a (...); b (...)', some write 'DISPUTE on S3 (token) id'. Each parsing mode below collects
verdicts on its own and the mode that recovers the most entries is used; the requested format is tried first, so it
wins ties. A model that answered per claim rather than per entry gets no entry verdicts (coverage 0). token_ok
records, per section, whether the reviewer's answer contains that section's canary token.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "knowledge"
VERD = r"(CONFIRM(?:ED)?|DISPUTE(?:D)?|CANNOT[_ ]VERIFY)"
BUCKET = r"\b(fixed|addressed|rescoped|partial|deferred|acknowledged|rebutted|caveat)\b"


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def norm(v: str) -> str:
    v = v.upper().replace(" ", "_")
    return "CONFIRM" if v.startswith("CONFIRM") else "DISPUTE" if v.startswith("DISPUTE") else "CANNOT_VERIFY"


def packet_entries(packet: str) -> tuple[list[str], dict[str, str]]:
    entries, section_of, section = [], {}, None
    for line in packet.splitlines():
        if m := re.match(r"===== SECTION (S\d) token", line):
            section = m.group(1)
        if (m := re.match(r"## (\S+)", line)) and section:
            entries.append(m.group(1))
            section_of[m.group(1)] = section
    return entries, section_of


def parse_review(res: dict, ids_by_len: list[str]) -> dict:
    text = "\n".join(strings(res))
    modes: dict[str, dict] = {"triple": {}, "finding": {}, "line": {}, "list": {}, "prefix": {}}
    idre = r"(?<![\w-])(" + "|".join(re.escape(e) for e in ids_by_len) + r")(?![\w-])"

    def put(eid: str, v: str, rest: str, how: str, bucket: str | None = None) -> None:
        if eid not in modes[how]:
            if bucket is None and (bm := re.search(BUCKET, rest[:160], re.I)):
                bucket = bm.group(1)
            modes[how][eid] = {"verdict": norm(v), "bucket": bucket.lower() if bucket else None, "reason": rest[:700],
                               "how": how}

    # requested format, one line each or joined by ' || '
    for m in re.finditer(idre + r"\s*::\s*" + VERD + r"\s*::\s*([^:\n|]*?)\s*::\s*(.*?)(?=\s*\|\|\s*|\n|$)", text):
        bm = re.search(BUCKET, m.group(3), re.I)
        put(m.group(1), m.group(2), m.group(4), "triple", bm.group(1) if bm else None)
    # one finding per entry, verdict at the start of the mechanism
    for fnd in res.get("findings") or []:
        if not isinstance(fnd, dict):
            continue
        cid, mech = str(fnd.get("claimId", "")), str(fnd.get("mechanism", ""))
        body = " :: ".join(str(fnd.get(k, "")) for k in ("mechanism", "counterexample", "remedy"))
        if not (mv := re.search(VERD, mech[:40], re.I)):
            continue
        # 'DISPUTE on S2 (token) id-a and id-b [should be ...]: reason' names every disputed id in its header,
        # which ends at the first '[', ':', ';' or '.'; ids mentioned later in the reason are not votes
        named = re.findall(idre, re.split(r"[\[:;.]", mech[mv.end():], maxsplit=1)[0][:240])
        mi = re.search(idre, cid) or re.search(idre, mech[:160])
        for eid in named or ([mi.group(1)] if mi else []):
            put(eid, mv.group(1), body, "finding")
    # 'CONFIRM: a (...); b (...). DISPUTE: c (...)' lists
    hdr = r"\b" + VERD + r"\s*:(?!:)"
    for m in re.finditer(hdr, text):
        region = text[m.end():]
        nxt = re.search(hdr, region)
        region = region[: nxt.start() if nxt else 4000]
        for im in re.finditer(r"(?:^|[;:]\s*|\n\s*)" + idre, region):
            put(im.group(1), m.group(1), region[im.end(): im.end() + 600], "list")
    # 'DISPUTE on S3 (token) id'
    for m in re.finditer(VERD, text):
        window = text[m.end(): m.end() + 60].split("\n")[0]
        if window.lstrip().startswith(":"):
            continue
        if mi := re.search(idre, window):
            put(mi.group(1), m.group(1), text[m.end() + mi.end(): m.end() + mi.end() + 600], "prefix")
    # segments that start at an entry id followed by a verdict word
    for seg in re.split(r"\n|(?<=[.;])\s+(?=(?:\w+\s+)?(?:X-|D-))", text):
        for eid in ids_by_len:
            m = re.search(re.escape(eid) + r"(?![\w-])[^\n]{0,60}?\b" + VERD, seg)
            if m and eid not in modes["line"]:
                put(eid, m.group(1), seg[m.end():].strip(" :-—]"), "line")
                break
    how = max(modes, key=lambda k: len(modes[k]))
    return {"verdicts": modes[how], "mode": how, "extras": re.findall(r"EXTRA\s*::\s*([^\n]+)", text)[:5], "text": text}


def adjudicate(review: dict, packet: str, tokens: dict) -> dict:
    entries, section_of = packet_entries(packet)
    ids_by_len = sorted(entries, key=len, reverse=True)
    per_model, token_ok, statuses = {}, {}, {}
    for rv in review["reviews"]:
        model = rv.get("requestedModel")
        statuses[model] = rv.get("status")
        if not isinstance(res := rv.get("result"), dict):
            continue
        parsed = parse_review(res, ids_by_len)
        token_ok[model] = {s: (t in parsed["text"]) for s, t in tokens.items()}
        per_model[model] = parsed
    agg = {}
    for eid in entries:
        c = defaultdict(list)
        for model, d in per_model.items():
            if v := d["verdicts"].get(eid):
                c[v["verdict"]].append(model)
        agg[eid] = {"section": section_of[eid], "CONFIRM": sorted(c["CONFIRM"]), "DISPUTE": sorted(c["DISPUTE"]),
                    "CANNOT_VERIFY": sorted(c["CANNOT_VERIFY"])}
    return {
        "statuses": statuses, "token_ok": token_ok,
        "coverage": {m: len(d["verdicts"]) for m, d in per_model.items()},
        "parse_mode": {m: d["mode"] for m, d in per_model.items()},
        "entries": entries, "aggregate": agg,
        "disputes": {eid: {m: per_model[m]["verdicts"][eid] for m in a["DISPUTE"]} for eid, a in agg.items() if a["DISPUTE"]},
        "cannot_verify": {eid: {m: per_model[m]["verdicts"][eid]["reason"][:300] for m in a["CANNOT_VERIFY"]}
                          for eid, a in agg.items() if a["CANNOT_VERIFY"]},
        "extras": {m: d["extras"] for m, d in per_model.items() if d["extras"]},
    }


def main(argv: list[str]) -> None:
    if len(argv) == 1:
        review_path, packet_path, tokens_path, out_path = (
            EVIDENCE / f"panel{argv[0]}-{n}" for n in ("review.json", "packet.txt", "tokens.json", "adjudication.json"))
    elif len(argv) == 4:
        review_path, packet_path, tokens_path, out_path = map(Path, argv)
    else:
        raise SystemExit(__doc__)
    out = adjudicate(json.loads(review_path.read_text(encoding="utf-8")), packet_path.read_text(encoding="utf-8"),
                     json.loads(tokens_path.read_text(encoding="utf-8")))
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="")
    bad = {m: [s for s, ok in t.items() if not ok] for m, t in out["token_ok"].items() if not all(t.values())}
    print(json.dumps({"models": len(out["statuses"]), "entries": len(out["entries"]), "token_mismatches": bad,
                      "coverage": out["coverage"]}))


if __name__ == "__main__":
    main(sys.argv[1:])
