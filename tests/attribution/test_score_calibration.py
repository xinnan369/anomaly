import unittest
from unittest.mock import patch
import numpy as np
from tools.attribution import score_calibration as s


class Contracts(unittest.TestCase):
    def test_flat(self):
        p = s.fit(np.ones((18, 12)))
        self.assertEqual(p["lambdas"], [0, 0])
        self.assertEqual(p["full_floor"], 12)
        np.testing.assert_allclose(p["s"], 1e-6)

    def test_clip(self):
        np.testing.assert_allclose(
            s.shrink(np.array([0, 1e-12, 1, 1, 1]), np.array([0, 0, 3, 0.8, 0])),
            [0, 0, 0, 0.2, 0.5],
        )

    def test_affine(self):
        d = np.random.default_rng(21).random((18, 12, 256))
        p = s.fit(d.mean(-1))
        for k in s.METHODS:
            x, z = s.transform(d, p, k)
            self.assertTrue(
                (np.diff(s.transform(np.sort(d), p, k)[0], axis=-1) >= 0).all()
            )
            if k in ("C0", "C1"):
                np.testing.assert_array_equal(x, d)
            if k == "C2":
                np.testing.assert_allclose(
                    z, (d - np.array(p["mu"])[:, None]) / np.array(p["s"])[:, None]
                )

    def test_strict(self):
        d = np.ones((6, 12, 256))
        d[0, 0, 0] = 2
        t = s.threshold(d)
        self.assertEqual(t, [1, 13 / 12])
        a, b = s.risk(d, t)
        self.assertEqual(a.sum(), 1)
        self.assertFalse(b.any())

    def test_margins(self):
        a = np.array([1, 2, 3, 4])
        b = np.array([1, 1, 2, 1])
        valid, flip, new, safe, bad = s.flips(a, b, np.array([0, 1, 0, 3]), b)
        self.assertEqual(
            [x.sum() for x in [valid, flip, new, safe, bad]], [3, 1, 1, 1, 0]
        )

    def test_identity(self):
        with self.assertRaises(ValueError):
            s.identities(
                "fit",
                "Bird",
                dict(fit=[1] * 18, calibration=[2] * 6, development=[3] * 6),
                {1, 2, 3},
            )

    def test_tolerance(self):
        s.close(0, 2e-6, 2e-6)
        with self.assertRaises(ValueError):
            s.close(0, 2.001e-6, 2e-6)

    def test_bootstrap(self):
        pairs, w = s.sample(5, 0)
        np.testing.assert_array_equal(w.sum(1), 5)
        np.testing.assert_array_equal(s.sample(5, 0)[0], pairs)
        self.assertEqual(pairs.shape, (5, 66, 256, 2))
        self.assertTrue(np.isnan(s.ratio(np.array([0.0]), np.array([0.0]))[0]))
        self.assertNotIn("lo975", s.interval(np.array([0.0, np.nan])))
        d = np.arange(5 * 12 * 256).reshape(5, 12, 256)
        self.assertTrue(all(a["all_flip"] == 0 for a in s.rank(d, d, pairs, 1)))

    def test_budget(self):
        with patch.object(s.shutil, "disk_usage") as disk, patch.object(s, "OUT", s.R):
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "RESOURCE"):
                s.Budget().check()

    def test_batch(self):
        guard = unittest.mock.Mock()
        w = np.array([[1, 1], [2, 0]])
        m = np.arange(24).reshape(2, 12)
        v = np.array([[0.5, 0, 0], [0.1, 1, 1]])
        r = s.summarize("fake", {k: (m, v) for k in s.METHODS}, w, 1, guard)
        np.testing.assert_allclose(r["H1"], 0)
        np.testing.assert_allclose(r["C0_flip"], [0.3, 0.5])
        self.assertEqual(guard.check.call_count, 2)
