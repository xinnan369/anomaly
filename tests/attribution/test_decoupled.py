import unittest
from unittest.mock import Mock
import numpy as np
import torch
from tools.attribution import decoupled as d


class Endpoints(unittest.TestCase):
    def test_native(self):
        b = np.zeros((2, 12, 15, 2))
        b[:, :, 2, 0] = np.array([1.0, 2.0])[:, None]
        np.testing.assert_array_equal(d.decide(d.native(b), 1.0), [False, True])

    def scores(self, gate, tied=False, empty=False):
        x = np.array([[3, 0], [2, 1], [0, 0]], float).reshape(3, 1, 1, 2)
        if tied:
            x.fill(1.0)
        m = x.astype(bool)
        m[:] = False
        if not empty:
            m[:2, 0, 0, 0] = True
        p, t = d.r.p2.ap_tables(x, m)
        w = np.array([[1, 1, 1], [2, 1, 1]])
        gate = np.array(gate, bool)
        z = d.aps(
            torch.tensor(p, dtype=torch.float64),
            torch.tensor(t, dtype=torch.float64),
            w,
            gate,
            Mock(),
        )
        np.testing.assert_allclose(
            d.independent(x, m, w, gate), z[:, 1], equal_nan=True
        )
        return z

    def test_open(self):
        np.testing.assert_allclose(self.scores([1, 1, 1]), 1)

    def test_closed(self):
        a = self.scores([0, 0, 0])
        np.testing.assert_array_equal(a[:, 1], 0)
        self.assertTrue(np.isnan(a[:, 2]).all())

    def test_perfect_partial(self):
        a = self.scores([1, 0, 1])
        np.testing.assert_allclose(a[:, 1], [0.5, 2 / 3])
        np.testing.assert_allclose(a[:, 2], 1)

    def test_ties(self):
        np.testing.assert_allclose(
            self.scores([1, 0, 1], True)[0], [1 / 3, 0.125, 0.25, 0.5]
        )

    def test_empty(self):
        self.assertTrue(np.isnan(self.scores([1, 1, 1], empty=True)).all())

    def test_regions(self):
        m = np.zeros((2, 1, 4, 4), bool)
        m[0, 0, 0, 0] = m[0, 0, 1, 1] = m[0, 0, 3, 3] = True
        v = d.totals(m, np.array([1, 0]), np.array([False, True]), d.r.st.surfaces(m))
        np.testing.assert_array_equal(v["all"].sum(0), [0, 2])
        self.assertTrue(np.isnan(d.ratio(*v["large"].sum(0))))

    def test_dice(self):
        self.assertEqual(d.macro([np.array([0.2])] + [np.array([0])] * 9)[0], 0.02)
        self.assertAlmostEqual(float(d.ratio(1, 59)), 1 / 59)

    def test_budget(self):
        x = np.array([2.0, 2.0, 1.0, 0.0])
        self.assertEqual(d.frontier(x, 4, 0.25), 2.0)
        self.assertEqual(d.frontier(x, 4, 0.5), 1.0)
        self.assertIsNone(d.frontier(x, 4, 1))

    def test_empty_trigger(self):
        m = np.zeros((2, 1, 2, 2), bool)
        m[0, 0, 0, 0] = True
        rows = d.operating(
            np.ones_like(m, float),
            m,
            np.array([1, 0]),
            np.zeros(2, bool),
            d.r.st.surfaces(m),
        )
        self.assertTrue(
            all(row["pro"] == row["recall"] == row["fp"] == 0 for row in rows)
        )
