import unittest

import numpy as np

from platos_key.width import basis, fit_point, row_metrics


class WidthTest(unittest.TestCase):
    def test_target_tail_is_not_removed_from_denominator(self):
        x = np.array([[-2., 0], [2, 0], [0, -1], [0, 1]])
        y = 2*x + 5
        point = fit_point(x, y, basis(x, "pca", 2, 42), basis(y, "pca", 2, 43), 1)
        unseen = np.array([[0., 3.], [1., 0.]])
        errors, energies, cosine = row_metrics(point(unseen), 2*unseen+5, y.mean(0))
        np.testing.assert_allclose(errors, [36, 0])
        np.testing.assert_allclose(energies, [36, 4])
        self.assertAlmostEqual(cosine[1], 1)

    def test_nested_bases_and_exact_full_width_rotation(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 5))
        q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        y = 1.7*x@q+9
        for method in ("pca", "random_projection"):
            a, b = basis(x, method, 5, 42), basis(y, method, 5, 43)
            np.testing.assert_allclose(a.T@a, np.eye(5), atol=1e-12)
            unseen = rng.normal(size=(7, 5))
            np.testing.assert_allclose(fit_point(x, y, a, b, 5)(unseen), 1.7*unseen@q+9)
