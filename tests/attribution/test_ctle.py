import unittest
from unittest.mock import Mock
import numpy as np
import torch
from tools.attribution import ctle as t


class TestTail(unittest.TestCase):
    def test_ties(self):
        f, tie, sat = t.mid(
            torch.tensor([[[1.0], [1.0], [2.0]]]),
            torch.tensor([[[0.0], [1.0], [1.5], [2.0], [3.0]]]),
        )
        np.testing.assert_allclose(f.flatten(), [0.125, 0.375, 0.625, 0.75, 0.875])
        self.assertEqual(tie.sum(), 2)
        self.assertEqual(sat.sum(), 1)

    def test_constant(self):
        a = torch.ones(1, 9, 4, 10, dtype=torch.double)
        j, c, *_ = t.direction(a, a, a[:, 0])
        self.assertTrue((j == 0.5).all() and torch.equal(j, c))

    def test_support(self):
        self.assertEqual(t.neighbors(0), [0, 1, 16, 17])
        self.assertNotIn(16, t.neighbors(15))
        self.assertEqual(
            [sum(len(t.neighbors(p)) == n for p in range(256)) for n in [4, 6, 9]],
            [4, 56, 196],
        )

    def test_rank(self):
        f = torch.arange(10, dtype=torch.double) / 10
        e = -np.log(1 - f.numpy()[::-1])
        np.testing.assert_allclose(t.profile(f), [e[:k].mean() for k in t.KS])

    def test_membership(self):
        names = [f"{i:02d}" for i in reversed(range(18))]
        ix = t.split(names)
        np.testing.assert_array_equal(ix[0], np.arange(17, 8, -1))
        self.assertFalse(set(ix[0]) & set(ix[1]))
        with self.assertRaises(ValueError):
            t.split(names + ["dev"])
        with self.assertRaises(ValueError):
            t.split(["a"] * 18)

    def test_shift(self):
        b = torch.arange(9).reshape(1, 9, 1, 1).expand(1, 9, 4, 10)
        z = t.shifted(b)
        self.assertTrue(torch.equal(z.sort(1).values, b))
        self.assertTrue(torch.equal(z[..., 0], z[..., 9]))
        self.assertEqual(z[0, 8, 0, 1], 0)

    def test_counterexamples(self):
        # Identical A and B makes the two directions identical. Four legal neighbours.
        b = torch.arange(9, dtype=torch.double).reshape(1, 9, 1, 1).expand(1, 9, 4, 10)
        q = torch.tensor(
            [[8.0] * 10, [8.0] + [0.0] * 9, [5.0] * 10, [0.0] * 10], dtype=torch.double
        )[None]
        j, u, *_ = t.direction(b, b, q)
        v = t.factors(torch.stack([j, j]), torch.stack([u, u]))
        self.assertTrue(((v >= 0.5) & (v <= 1)).all())
        other = t.shifted(b)
        j2, u2, *_ = t.direction(other, other, q)
        v2 = t.factors(torch.stack([j2, j2]), torch.stack([u2, u2]))
        both = torch.cat([v, v2], -1)
        self.assertTrue(all((both[4] != both[k]).any() for k in range(4)))
        self.assertTrue(torch.equal(t.direction(b, b, q[:, :1])[0], j[:, :1]))

    def test_cuda_shape(self):
        q = np.ones((2, 12, 256, 10))
        fit = np.ones((2, 9, 12, 256, 10))
        x = np.ones((2, 12, 256)) * 0.9999999
        a = t.score("virtual", x, q, fit, Mock(), dict(ranks=[], scores=[]))
        np.testing.assert_array_equal(a[0], x)
        np.testing.assert_array_equal(a[4], x * 0.75)

    def test_budget(self):
        guard = t.Guard("fit")
        guard.limit = -1
        with self.assertRaises(ValueError):
            guard.check()

    def test_boundary(self):
        np.testing.assert_array_equal(
            t.flags(np.array([0.99, 1.0, 1.1]), 1.0), [False, False, True]
        )
