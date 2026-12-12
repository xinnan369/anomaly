import unittest
import numpy as np
from tools.attribution.ap_diagnosis import (
    groups,
    project,
    tables,
    exact,
    direct,
    top,
    operating_rows,
)


class TestLoss(unittest.TestCase):
    def test_boundary(self):
        m = np.zeros((2, 2, 3, 32), bool)
        m[1, 0, 0, 0] = 1
        g, d = groups(m, [0, 1])
        self.assertEqual(len(d), 1)
        self.assertEqual(
            g[1, 0, 0, [0, 7, 8, 14, 15, 28, 29]].tolist(), [0, 6, 5, 5, 4, 4, 3]
        )
        self.assertTrue(np.all(g[0] == 1) and np.all(g[1, 1] == 2))

    def test_ties(self):
        x = np.array([[2, 2, 1], [2, 1, 0], [3, 2, 1]], float)
        g = np.array([[1, 1, 1], [0, 3, 4], [0, 5, 6]])
        k, h = tables(x, g)
        w = np.array([[1, 1, 1], [2, 0, 2], [0, 2, 0]])
        a = exact(h, w)
        np.testing.assert_allclose(a, direct(x, g, w))
        np.testing.assert_allclose(a[:, 0], [0.7, 1, 1])
        for r in (7, 14, 28):
            np.testing.assert_allclose(project(a, r).sum(1), 1)
        self.assertEqual(
            operating_rows(k, h.sum(1), np.bincount(g.ravel()))[-1]["A"], 2
        )
        self.assertEqual(top(x * 0, g)["fraction"], 1)


class TestRechecks(unittest.TestCase):
    def test_threshold_compression(self):
        from tools.attribution.ap_crosscheck import compressed_ap
        from sklearn.metrics import average_precision_score

        p = np.array([2, 2, 1, 4])
        n = np.array([0, 1, 1, 3, 4, 6])
        self.assertAlmostEqual(
            compressed_ap(p, [n]),
            average_precision_score(np.r_[p > 0, n < 0], np.r_[p, n]),
        )

    def test_difference(self):
        from tools.attribution.ap_summary import effect

        a = np.array([0.25, 0, 0.5, 0, 0, 0, 0.25])
        b = np.array([0.5, 0.25, 0, 0, 0, 0, 0.25])
        np.testing.assert_allclose(effect(a, b, 14), [0.25, -0.25, 0.5, 0, 0, 0.25])

    def test_pool_ties(self):
        import tempfile
        from pathlib import Path
        from tools.attribution.ap_summary import CATS, pooled

        with tempfile.TemporaryDirectory() as d:
            for c in CATS:
                p = Path(d) / c
                p.mkdir()
                for k in range(7):
                    np.save(p / f"T2-{k}.npy", np.ones(4))
            for row in pooled(Path(d), "T2"):
                self.assertEqual(row["fraction"], 1)
                self.assertEqual(row["D"], 80)
