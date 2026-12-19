import unittest
import itertools
import numpy as np
from sklearn.metrics import average_precision_score
from tools.attribution import miispr_math as mm
from tools.attribution.fixed_area_math import (
    transfer,
    budget,
    replay,
    maps,
    equation,
    ties,
)


class TestFixedArea(unittest.TestCase):
    def test_constant(self):
        a = np.ones(7)
        np.testing.assert_array_equal(transfer(a, np.arange(7)), a)

    def test_identity(self):
        a = np.array([3, 2, 3, 0, 0])
        np.testing.assert_array_equal(transfer(a, a), a)

    def test_optimum(self):
        a = np.array([1, 2, 3, 1, 4])
        b = np.array([3, 4, 3, 3, 2])
        p = transfer(a, b)
        self.assertEqual(p @ b, max(np.dot(x, b) for x in itertools.permutations(a)))
        self.assertEqual(
            ((p - b) ** 2).sum(),
            min(((x - b) ** 2).sum() for x in itertools.permutations(a)),
        )

    def test_ties(self):
        rng = np.random.default_rng(420122)
        for _ in range(30):
            a, b = rng.integers(0, 5, (2, 40))
            p = transfer(a, b)
            rank = sorted(range(len(a)), key=lambda i: (b[i], a[i], i))
            np.testing.assert_array_equal(p[rank], np.sort(a))
            for t in np.unique(a):
                self.assertEqual((p > t).sum(), (a > t).sum())

    def test_inverse(self):
        a = np.arange(10)
        np.testing.assert_array_equal(transfer(a, -a), a[::-1])

    def test_peak_move(self):
        a = np.zeros((12, 5, 5))
        a[0, 0, 0] = 1
        b = a[::-1]
        d = maps(a, b, b)
        np.testing.assert_array_equal(d["P"], b)
        np.testing.assert_array_equal(d["V"], a)

    def test_isolated(self):
        a = np.arange(24).reshape(2, 3, 4)
        p = maps(a, -a, a)["P"]
        maps(a * 3, a, a)
        np.testing.assert_array_equal(p, maps(a, -a, a)["P"])
        with self.assertRaises(ValueError):
            maps(a[None], a[None], a[None])

    def test_index(self):
        with self.assertRaises(ValueError):
            transfer(np.ones((2, 3)), np.ones((3, 2)))

    def test_nan(self):
        for v in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                transfer(np.ones(1), np.array([v]))

    def test_budget(self):
        x = np.array([1, 2, 2, 2, 4], np.float32)
        for k, n in enumerate([0, 1, 1, 1, 4, 5]):
            self.assertEqual((x > budget(x, k)).sum(), n)

    def test_equation(self):
        rng = np.random.default_rng(1)
        for j in range(100):
            a, b = rng.integers(0, 12, (2, 50))
            p = transfer(a, b)
            m = a % 3 == 0
            self.assertAlmostEqual(
                equation(a, p, m),
                average_precision_score(m, p) - average_precision_score(m, a),
                12,
            )

    def test_counterexample(self):
        b = np.ones(3)
        a = np.arange(3)
        p = transfer(a, b)
        m = np.array([0, 0, 1])
        self.assertNotEqual(
            average_precision_score(m, b), average_precision_score(m, p)
        )
        self.assertEqual(ties(b, p, 1)["crossing"], 1)

    def test_pseudo(self):
        base = np.random.default_rng(1).random((2, 10, 32, 32), dtype=np.float32)
        avg = base.mean(1)
        ys = [mm.lift(base)[..., *mm.slot(s)] for s in (1, 2, 3)]
        d = mm.design(base, 0, 0)
        b, s, _, _ = replay(base, avg, ys, d)
        np.testing.assert_array_equal(b, s)
        self.assertFalse(np.allclose(s, mm.lift(avg)))
        np.testing.assert_array_equal(b, mm.reconstruct(base, avg, ys, d)[2])

    def test_weights(self):
        x = np.ones((1, 10, 32, 32), np.float32)
        y = [mm.lift(x)[..., *mm.slot(s)] * (s + 1) for s in (1, 2, 3)]
        d = mm.design(x, 0, 0)
        b, s, bal, full = replay(x, x.mean(1), y, d)
        for v in [b, bal]:
            np.testing.assert_allclose(v, (10 + 6 + 9 + 16) / 20)
        np.testing.assert_allclose(full, 2.5)
        np.testing.assert_allclose(s, 1)
        d["random"] = [0] * 10
        with self.assertRaises(ValueError):
            replay(x, x.mean(1), y, d)
