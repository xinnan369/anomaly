import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from tools.attribution.p2_metrics import (
    ap_from_tables,
    ap_tables,
    bootstrap_weights,
    integrate_histograms,
)
from tools.attribution.p2_preflight import ap_regression


class P2StatisticsTest(unittest.TestCase):
    def test_ties_and_integer_repeated_objects(self):
        self.assertIn("cpu", ap_regression())
        rng = np.random.default_rng(42010)
        x = rng.integers(-2, 4, (7, 60)).astype(np.float32)
        targets = rng.integers(0, 2, x.shape).astype(np.uint8)
        p, t = ap_tables(x, targets)
        draws = bootstrap_weights([0, 0, 0, 1, 1, 1, 1], rng, 30)
        observed = ap_from_tables(p, t, draws)
        wanted = [
            average_precision_score(
                np.repeat(targets, w, axis=0).ravel(), np.repeat(x, w, axis=0).ravel()
            )
            for w in draws
        ]
        np.testing.assert_allclose(observed, wanted, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(draws[:, :3].sum(1), 3)
        np.testing.assert_array_equal(draws[:, 3:].sum(1), 4)

    def test_invalid_rows_and_probability_weights(self):
        with self.assertRaisesRegex(ValueError, "unaligned"):
            ap_tables(np.ones((2, 3)), np.ones((1, 3)))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ap_tables(np.array([[np.nan]]), np.array([[1]]))
        p, t = ap_tables(np.arange(4).reshape(2, 2), np.ones((2, 2)))
        with self.assertRaisesRegex(ValueError, "invalid"):
            ap_from_tables(p, t, np.array([[0.25, 0.75]]))

    def test_empty_positive_is_undefined(self):
        p, t = ap_tables(np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertTrue(np.isnan(ap_from_tables(p, t, np.array([[1, 1]]))[0]))

    def test_low_fpr_interpolation_keeps_duplicates_separate_in_histogram(self):
        pos = np.array([[0, 1, 1, 0], [0, 0, 2, 0]], float)
        neg = np.array([[0, 2, 0, 0], [0, 2, 0, 0]], float)
        weights = np.array([2, 3])
        for limit in (0.05, 0.30):
            expected = integrate_histograms(
                np.repeat(pos, weights, axis=0).sum(0),
                np.repeat(neg, weights, axis=0).sum(0),
                limit,
            )
            self.assertEqual(
                integrate_histograms(weights @ pos, weights @ neg, limit), expected
            )
            self.assertAlmostEqual(float(expected), 0.8 + 0.1 * limit)
