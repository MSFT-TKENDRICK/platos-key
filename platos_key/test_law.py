import unittest

from platos_key.law import compare, crossings


class LawTest(unittest.TestCase):
    def test_holdout_cannot_train_law_or_select_family(self):
        widths = [4, 8, 16, 32, 64, 96, 128]
        def group(poison=False):
            return [{"d": d, "residual": (9 if poison and d in (8, 32, 96) else .3+2/d**.5),
                     "rank": (4/d)**.5, "tail": 1/d, "swap": .2} for d in widths]
        groups = {g: group() for g in ("qwen-smol/pca", "pythia-smol/pca",
                                        "qwen-smol/random_projection", "pythia-smol/random_projection")}
        a = compare(groups)
        self.assertEqual((a["family"], a["verdict"]), ("rank", "SURVIVES"))
        groups["pythia-smol/pca"] = group(True)
        b = compare(groups)
        self.assertEqual(b["verdict"], "KILL")
        for g in groups:
            self.assertEqual(a["groups"][g]["models"], b["groups"][g]["models"])
        del groups["qwen-smol/pca"]
        with self.assertRaises(ValueError):
            compare(groups)

    def test_crossings_do_not_extrapolate_or_drop_non_crossing_resamples(self):
        self.assertEqual(crossings([4, 8, 16], [.82, .81, .80], .75), None)
        self.assertEqual(crossings([4, 8, 16], [.82, .70, .83], .75), 8)
