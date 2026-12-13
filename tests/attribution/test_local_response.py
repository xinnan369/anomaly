import os
import unittest
import numpy as np
from tools.attribution import local_response as t


class Local(unittest.TestCase):
    def test_neighbors(self):
        self.assertEqual(t.neighbors(0), [1, 16, 17])
        self.assertEqual([len(t.neighbors(p)) for p in (255, 7, 17)], [3, 5, 8])
        self.assertNotIn(16, t.neighbors(15))
        for p in range(256):
            self.assertNotIn(p, t.neighbors(p))

    def test_ring(self):
        a = np.zeros((1, 256, 1))
        a[:, 0] = 999
        self.assertEqual(t.ring(a)[0, 0, 0], 0)
        a[:, 1] = 1
        a[:, 16] = 2
        a[:, 17] = 6
        self.assertEqual(t.ring(a)[0, 0, 0], 2)

    def test_zeros(self):
        x = np.zeros((3, 12, 256, 11))
        np.testing.assert_array_equal(t.slopes(x, x)[2], 0)
        np.testing.assert_array_equal(t.ring(x), 0)
        np.testing.assert_array_equal(t.protect(x, x), 0)

    def test_caps_and_contamination(self):
        x = np.ones((1, 256, 11))
        p = dict(u=np.zeros((256, 11)), beta=np.ones(11))
        full = t.score(x, x[..., -1], p)
        self.assertEqual(full[4, 0, 0], 0.5)
        x[:, 0] = 1.25
        full = t.score(x, x[..., -1], p)
        self.assertEqual(full[4, 0, 0], 0.625)
        p["beta"][:] = 0
        np.testing.assert_array_equal(t.score(x, x[..., -1], p)[4], x[..., -1])

    def test_lamp_permutation(self):
        rng = np.random.default_rng(42)
        x = rng.random((2, 256, 11))
        x[..., -1] = x[..., :10].mean(-1)
        order = np.r_[rng.permutation(10), 10]
        u = rng.random((256, 11))
        b = rng.random(11)
        a = t.score(x, x[..., -1], dict(u=u, beta=b))
        c = t.score(x[..., order], x[..., -1], dict(u=u[:, order], beta=b[order]))
        np.testing.assert_allclose(a, c, atol=1e-14)
        self.assertTrue((a[:5] >= a[0] / 2).all() and (a[:5] <= a[0]).all())

    def test_fit_isolation(self):
        with self.assertRaises(ValueError):
            t.estimate(np.zeros(6), t.FOLDS["Bird"]["development"], "Bird")

    def test_clip(self):
        x = np.ones((2, 3, 4, 3))
        np.testing.assert_allclose(t.slopes(x, x * [-1, 0.3, 2])[2], [0, 0.3, 1])

    @unittest.skipUnless(os.name == "nt", "native Windows")
    def test_native(self):
        old = t.old
        for m in (13, 15):
            x = np.random.default_rng(10).random((6, 12, m, 256))
            np.testing.assert_array_equal(old.native(x), t.ordered(x[:, :, 2]))
            a, b = old.flags(x[:, :, 2], old.native(x), [1, old.native(x).max()])
            self.assertFalse(a.any() or b.any())
        self.assertFalse(old.cube()["native_gt"])


@unittest.skipIf(os.name == "nt", "WSL statistics")
class Statistics(unittest.TestCase):
    def test_ties(self):
        from tools.attribution import local_statistics as s

        m = np.array([[1, 0], [1, 0], [0, 0]], bool)
        x = np.array([[2, 2], [3, 1], [2, 1]], float)
        w = np.array([[1, 1, 1], [2, 0, 1], [0, 2, 1]])
        np.testing.assert_allclose(s.direct(x, m, w), [0.75, 0.4, 1])
        np.testing.assert_allclose(
            s.paired_auc(np.array([1.0, 2.0, 1.0]), np.array([1, 1, 0]), w),
            [0.75, 0.5, 1],
        )

    def test_partition(self):
        from tools.attribution import ap_diagnosis as ap

        m = np.zeros((2, 2, 2, 31), bool)
        m[1, 0, 0, 0] = 1
        g, _ = ap.groups(m, [0, 1])
        self.assertEqual(
            g[1, 0, 0, [0, 7, 8, 14, 15, 28, 29]].tolist(), [0, 6, 5, 5, 4, 4, 3]
        )
        self.assertTrue((g[0] == 1).all() and (g[1, 1] == 2).all())

    def test_exact(self):
        from tools.attribution import local_statistics as s

        m = np.zeros((4, 12, 16, 16), bool)
        m[2:, 0, 4:7, 5:7] = 1
        y = np.array([0, 0, 1, 1])
        v = np.random.default_rng(1).integers(0, 4, size=m.shape).astype(float)
        w = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [0, 2, 2, 0]])
        from unittest.mock import Mock

        g, _ = s.ap.groups(m, y)
        data = s.stats(
            v.astype(np.float32),
            m,
            g,
            y,
            w,
            v.reshape(4, 12, 256),
            v.max((1, 2, 3)),
            [1, 1],
            Mock(),
        )[0]
        np.testing.assert_allclose(data[:, 0], s.direct(v, m, w))
