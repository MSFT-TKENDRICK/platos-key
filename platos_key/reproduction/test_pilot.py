import unittest

import numpy as np

from geometry import describe
from pilot import fit, metrics, norm, split_subjects


class PilotTest(unittest.TestCase):
    def test_map_recovers_rotated_scaled_translated_keys(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 4))
        q, _ = np.linalg.qr(rng.normal(size=(7, 4)))
        y = 2.5 * x @ q.T + 3
        mapper, scale = fit(x, y)
        self.assertAlmostEqual(scale, 2.5)
        unseen = rng.normal(size=(5, 4))
        np.testing.assert_allclose(mapper(unseen), 2.5 * unseen @ q.T + 3, atol=1e-6)

    def test_dimension_reduction_uses_original_donor_spread(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(30, 5))
        y = 3 * x[:, :2]
        _, scale = fit(x, y)
        self.assertAlmostEqual(scale, np.linalg.norm(y - y.mean(0)) / np.linalg.norm(x - x.mean(0)))
        self.assertLess(scale, 3)

    def test_subjects_stay_together_across_relations_and_case(self):
        facts = [{"subject": f"Country {i}"} for i in range(50)]
        facts.extend([{"subject": "COUNTRY 15"}, {"subject": "COUNTRY 25"}])
        parts = split_subjects(facts, range(len(facts)))
        groups = [{norm(facts[i]["subject"]) for i in ids} for ids in parts.values()]
        self.assertFalse(groups[0] & groups[1] or groups[1] & groups[2] or groups[0] & groups[2])
        self.assertEqual(sum(len(x) for x in parts.values()), len(facts))

    def test_macro_is_unweighted_across_scored_relations(self):
        m = metrics([{"relation": "a", "hit": True}] * 3 + [{"relation": "b", "hit": False}])
        self.assertEqual((m["micro"], m["macro"]), (.75, .5))

    def test_energy_outside_span_uses_the_training_mean(self):
        train = np.array([[8., 4.], [10., 4.], [12., 4.]])
        held_out = np.array([[11., 5.], [9., 3.]])
        d = describe(train, held_out)
        self.assertEqual(d["centered_train_rank"], 1)
        self.assertAlmostEqual(d["test_centered_energy_outside_train_span"], .5)


if __name__ == "__main__":
    unittest.main()
