import hashlib
import json
import unittest
import unicodedata

from platos_key.law import ROOT, PLAN


class ProofReceiptTest(unittest.TestCase):
    def test_receipt_is_bound_to_both_checked_sources(self):
        receipt = json.loads((ROOT/"evidence/h04-verus.json").read_bytes())
        for name, result in receipt["proofs"].items():
            path = ROOT/"platos_key/formal"/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result["sha256"])
        self.assertEqual(receipt["proofs"]["rank_one.rs"]["exit"], 0)
        self.assertIn("postcondition not satisfied", receipt["proofs"]["false_tail.rs"]["log"])


def validate_population(raw):
    """Audit the independent rows behind the geometric and causal endpoints."""
    facts = raw["facts"]["facts"]
    def norm(text):
        return unicodedata.normalize("NFC", text.strip()).casefold()
    for pair in PLAN["pairs"]:
        r = raw[pair]
        a, b = [raw[k]["rows"] for k in pair.split("-")]
        groups = [set(norm(facts[i]["subject"]) for i in rows) for rows in r["splits"].values()]
        if any(s & t for j, s in enumerate(groups) for t in groups[j+1:]):
            raise ValueError(f"{pair}: subject leakage")
        eligible = [i for i in range(len(facts)) if "target" in a[i] and "target" in b[i]]
        if sorted(sum(r["splits"].values(), [])) != eligible:
            raise ValueError(f"{pair}: split coverage")
        joint = {i for i in r["splits"]["test"] if all(z[i]["argmax"] == z[i]["target"] for z in (a, b))}
        if sorted(r["jointly_recalled_test"]) != sorted(joint):
            raise ValueError(f"{pair}: incorrect recall cohort")
        for i, j, target in r["swaps"]:
            f, h = facts[i], facts[j]
            if (i not in joint or j not in joint or not target or f["relation"] != h["relation"]
                    or norm(f["subject"]) == norm(h["subject"])
                    or norm(f["answer"]).startswith(norm(h["answer"]))
                    or norm(h["answer"]).startswith(norm(f["answer"]))):
                raise ValueError(f"{pair}: invalid swap {(i,j)}")
        if r["anchors"]["identity"] != r["anchors"]["no_swap"]:
            raise ValueError(f"{pair}: failed identity intervention")
