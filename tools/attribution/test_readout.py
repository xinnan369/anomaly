import unittest
from unittest.mock import Mock
import numpy as np
import torch
from tools.attribution import readout as r


class Synthetic(unittest.TestCase):
    def test_pool(self):
        x = np.arange(224**2).reshape(224, 224)
        self.assertEqual(r.pool(x)[0, 0], x[:14, :14].mean())
        self.assertEqual(r.pool(x, True)[-1, -1], x.max())
        self.assertTrue((r.up(np.ones((16, 16)), True) == 1).all())

    def test_operator(self):
        a = r.geometry_operator()
        self.assertEqual(a[0, 0], 1)
        self.assertEqual(a[-1, -1], 1)
        self.assertAlmostEqual(a[7, 1], 0.5 / 14)
        np.testing.assert_allclose(a.sum(0), 14)
        x = np.arange(256).reshape(16, 16)
        np.testing.assert_allclose(a @ x @ a.T, r.up(x), atol=4e-5)
        m = np.zeros((224, 224), bool)
        for node in r.oracle_nodes(m):
            self.assertFalse(node.any())
        m[17, 222] = True
        u = np.kron(a, a)
        occ, node = r.oracle_nodes(m)
        np.testing.assert_allclose(node.ravel(), (u.T @ m.ravel()) / u.sum(0))
        self.assertAlmostEqual(occ.sum(), 1 / 196)
        self.assertTrue((node >= 0).all())
        np.testing.assert_allclose(r.oracle_nodes(~np.zeros_like(m))[1], 1)

    def test_isolation(self):
        with self.assertRaises(ValueError):
            r.model(r.ORACLE, None, None)
        with self.assertRaises(ValueError):
            r.oracle_nodes(np.zeros((224, 224)))

    def test_paired(self):
        y = np.array([0, 1, 1])
        w = r.p2.bootstrap_weights(y, np.random.default_rng(42), 260)
        self.assertTrue((w[:, 0] == 1).all() and (w[:, 1:].sum(1) == 2).all())
        x = np.array([[2, 1, 0, 2], [0, 1, 2, 2], [0, 0, 1, 2]], float).reshape(
            3, 2, 1, 2
        )
        m = np.zeros_like(x, bool)
        m[1:, 1] = True
        expected = r.direct(x, m, w)
        for device in ["cpu", "cuda"]:
            v = torch.as_tensor(x, device=device)
            z = torch.as_tensor(m, device=device)
            _, counts, p, t = r.count_tables(v, (~z).byte())
            self.assertEqual(counts[0, -1], 4)
            guard = Mock()
            np.testing.assert_allclose(r.weighted(p, t, w, guard), expected)
            self.assertEqual(guard.check.call_count, 6)
            a = r.row_ap(v.flatten(1), z.flatten(1))
            self.assertTrue(np.isnan(a[0]))
            np.testing.assert_allclose(a[1:], 1)
            np.testing.assert_allclose(
                r.row_ap(torch.ones_like(v).flatten(1), z.flatten(1))[1:], 0.5
            )


if __name__ == "__main__":
    unittest.main()
