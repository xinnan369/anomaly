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
