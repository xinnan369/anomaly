import unittest
import numpy as np
from tools.attribution import risk_audit as r


class Risk(unittest.TestCase):
    def test_strict_ties(self):
        x = np.array([0.5, 1.0, 1.5])
        c = np.array([1.0, 1.0, 0.5])
        np.testing.assert_array_equal(r.flags(x, c), [False, False, True])
        self.assertEqual(r.deletion(c, x, 0)[0], 0)

    def test_loo(self):
        drop, flag = r.deletion(np.arange(1, 7), np.array([5, 6]), 5)
        self.assertEqual(drop, 1 / 6)
        self.assertEqual(flag.tolist(), [False, True])

    def test_paired(self):
        a = np.array([True, False, True, False])
        b = np.array([True, True, False, False])
        self.assertEqual(list(r.four(a, b).values()), [1] * 4)
        self.assertEqual(r.four(a, a)["added"], 0)

    def test_macro(self):
        self.assertAlmostEqual(r.macro([1 / 6] + [0] * 9), 1 / 60)
        self.assertAlmostEqual(r.macro([1 / 5] + [0] * 9), 0.02)
        with self.assertRaises(ValueError):
            r.macro([0] * 9)

    def test_cp(self):
        self.assertAlmostEqual(r.upper(6, 0, 0.05), 1 - 0.05 ** (1 / 6))
        self.assertAlmostEqual(r.cdf(6, 2, r.upper(6, 2, 0.005)), 0.005)
        self.assertEqual(r.upper(5, 5, 0.05), 1)

    def test_multinomial(self):
        # P(1 new, 1 clear, 1 other) via direct permutations versus conditional binomials.
        self.assertAlmostEqual(
            6 * 0.2 * 0.3 * 0.5, 3 * 0.2 * 0.8**2 * 2 * (0.3 / 0.8) * (0.5 / 0.8)
        )
        a, b = r.sample(
            np.random.default_rng(42), 3, np.array([1.0, 0.0]), np.array([0.0, 1.0])
        )
        np.testing.assert_array_equal(a + b, [3, 3])

    def test_old(self):
        for j in range(3):
            w = r.weight(j, 0, 6)
            self.assertTrue((w.sum(1) == 6).all())
            np.testing.assert_array_equal(r.ci(w @ np.zeros(6)), [0, 0])
            np.testing.assert_allclose(
                r.ci(w @ np.array([1, 1, 0, 0, 0, 0]) / 60), [0, 4 / 60]
            )
