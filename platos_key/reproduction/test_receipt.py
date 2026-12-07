import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path


class SavedPilotTest(unittest.TestCase):
    def test_matched_swaps_rescore_from_saved_generations(self):
        root = Path(__file__).parent / "results"
        raw = (root / "geography-pilot.json").read_bytes()
        geometry = json.loads((root / "geography-geometry.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), geometry["source_sha256"])
        result = json.loads(raw)
        facts = result["facts"]
        splits = result["split_rows"]
        subjects = [{facts[i]["subject"].strip().casefold() for i in rows} for rows in splits.values()]
        self.assertTrue(all(not a & b for k, a in enumerate(subjects) for b in subjects[k+1:]))
        for f in facts:
            for role in ("donor", "recipient"):
                r = f[role]
                if "correct" in r:
                    self.assertEqual(r["correct"], r["generated"].startswith(" " + f["answer"]))
        self.assertEqual(sorted(sum(splits.values(), [])), [
            i for i, f in enumerate(facts) if f["donor"].get("correct") and f["recipient"].get("correct")])
        methods = result["test"]
        baseline = methods["no_swap"]["outputs"]
        self.assertEqual(methods["identity_patch"]["outputs"], baseline)
        for method in methods.values():
            groups = defaultdict(list)
            for o, ref in zip(method["outputs"], baseline, strict=True):
                i, j = o["donor_row"], o["recipient_row"]
                self.assertEqual((i, j), (ref["donor_row"], ref["recipient_row"]))
                self.assertTrue(i in splits["test"] and j in splits["test"])
                self.assertNotEqual(facts[i]["subject"].casefold(), facts[j]["subject"].casefold())
                self.assertNotEqual(facts[i]["answer"].casefold(), facts[j]["answer"].casefold())
                self.assertEqual(facts[i]["relation"], facts[j]["relation"])
                hit = o["generated"].startswith(" " + facts[i]["answer"])
                self.assertEqual(hit, o["hit"])
                groups[facts[i]["relation"]].append(hit)
            scores = {k: [sum(z), len(z)] for k, z in groups.items()}
            self.assertEqual(scores, method["by_relation_hits_n"])
            n = sum(n for _, n in scores.values())
            hits = sum(h for h, _ in scores.values())
            self.assertEqual((hits, n), (method["hits"], method["n"]))
            self.assertAlmostEqual(hits/n, method["micro"])
            self.assertAlmostEqual(sum(h/n for h, n in scores.values())/len(scores), method["macro"])


if __name__ == "__main__":
    unittest.main()
