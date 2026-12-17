import unittest
import itertools
import numpy as np
import torch
from tools.attribution import miispr_math as m, miispr as run


class Geometry(unittest.TestCase):
    def test_distinct(self):
        counts = np.zeros((63, 63))
        for s, shape in enumerate([(32, 32), (32, 31), (31, 32), (31, 31)]):
            ix = m.slot(s)
            self.assertEqual(counts[ix].shape, shape)
            counts[ix] += 1
        np.testing.assert_equal(counts, 1)

    def test_images(self):
        y, x = torch.meshgrid(torch.arange(448), torch.arange(448), indexing="ij")
        for a in [
            (x == 120) & (y == 132),
            (x + y) % 2,
            x >= 200,
            y >= 300,
            (x == 0) & (y == 0),
            torch.rand((448, 448), generator=torch.Generator().manual_seed(123)),
        ]:
            for s, (dx, dy) in enumerate(m.PHASES):
                v = m.shift(a.float()[None, None], s)[0, 0]
                torch.testing.assert_close(
                    v[: 448 - 14 * dy, : 448 - 14 * dx],
                    a.float()[7 * dy : 448 - 7 * dy, 7 * dx : 448 - 7 * dx],
                )
                self.assertEqual(v[-1, -1], a[-1 - 7 * dy, -1 - 7 * dx])

    def test_centers(self):
        u = (np.arange(224) + 0.5 - 3.5) / 3.5
        for axis in [0, 1]:
            a = np.indices((63, 63))[axis].astype("f")
            target = np.broadcast_to(u.clip(0, 62), (224, 224))
            np.testing.assert_allclose(
                m.pixels(a.reshape(1, -1))[0],
                target.T if axis == 0 else target,
                atol=1e-5,
            )

    def test_null(self):
        b = np.random.default_rng(7).random((3, 10, 32, 32), dtype=np.float32)
        avg = b.mean(1)
        d = m.design(b, 0, 0)
        ys = [m.lift(b)[..., *m.slot(s)] for s in range(1, 4)]
        out = m.reconstruct(b, avg, ys, d)
        for j in (4, 5):
            np.testing.assert_array_equal(
                m.pixels(avg.reshape(3, -1)), m.pixels(out[j].reshape(3, -1))
            )

    def test_ordinary(self):
        b = np.zeros((1, 10, 32, 32))
        ys = [np.full(m.lift(b)[..., *m.slot(s)].shape, s) for s in range(1, 4)]
        a = m.reconstruct(b, b.mean(1), ys, m.design(b, 1, 2))
        np.testing.assert_allclose(a[2], (3 + 6 + 12) / 20)
        np.testing.assert_equal(a[3][..., 1::2, 1::2], 3)


class Sampling(unittest.TestCase):
    def test_probabilities(self):
        x = np.arange(10)[None, :, None, None] ** 2
        d = m.design(x, 1, 3)
        self.assertEqual(d, m.design(x, 1, 3))
        r, h, cyc = m.validate(d)
        self.assertEqual(len(d["loss"]), 64)
        self.assertEqual(sorted(np.concatenate(h)), list(range(10)))
        for j, n in enumerate(m.NS):
            result = m.stats(x, x * 0.7, cyc[j], r[j], h[j])
            means = [x[:, idx].mean() for idx in itertools.combinations(range(10), n)]
            self.assertAlmostEqual(np.var(means), result["direct"].item())
            self.assertAlmostEqual(result["cv"].item(), np.var(means) * 0.09)
            actual = [x[:, idx].mean() for idx in cyc[j]]
            self.assertAlmostEqual(np.var(actual) * 0.09, result["balanced_cv"].item())
            self.assertAlmostEqual(np.mean(actual), x.mean())

    def test_corrupt(self):
        d = m.design(np.ones((2, 10, 1, 1)), 1, 1)
        d["candidates"][d["winner"]] = [0] * 10
        with self.assertRaises(ValueError):
            m.validate(d)

    def test_loo(self):
        b = torch.eye(3)[:, None, None, None].expand(-1, 10, 4, 3, -1)
        a, _ = run.match(b, b, 0.5, True)
        np.testing.assert_equal(a, 2.0)

    def test_lamps(self):
        b = torch.eye(10)[None, :, None, None].expand(3, 10, 4, 3, 10)
        a, _ = run.match(b, b.flip(1), 0.5)
        np.testing.assert_equal(a, 2.0)

    def test_r2(self):
        b = run.unit(torch.randn(3, 10, 32, 32, 9))
        z, a = run.match(b, b, 0.02, True)
        old = run.old.match(b.flatten(2, 3), b.flatten(2, 3), 0.02, True)
        np.testing.assert_array_equal(old, a.reshape(3, -1))
        np.testing.assert_allclose(z.mean(1), a, atol=1e-6)

    def test_risk(self):
        data = np.zeros((6, 7, 3))
        data[:, 5, 1] = 0.0011
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            self.assertEqual(
                run.normal_summary({"A": data}, "development", {}, run.Path(tmp)),
                "STOP_MIISPR_NORMAL_RISK",
            )

    def test_subset(self):
        from unittest.mock import patch

        x = torch.ones(10, 3, 448, 448)
        group = m.groups(np.arange(10))
        banks = [torch.ones(1, 10, 32, 32, 768)] + [
            torch.ones(1, len(r), 32 - m.PHASES[s][1], 32 - m.PHASES[s][0], 768)
            for s, r in enumerate(group, 1)
        ]

        def fake(net, x):
            return torch.ones(len(x), 1024, 768)

        with patch.object(run.old, "encode", fake):
            out = run.subset_run(None, x, banks, [0.01] * 4, group)
            self.assertEqual(out.shape, (1, 1, 224, 224))
            self.assertLess(abs(out).max(), 1e-5)

    def test_stream_geometry(self):
        from unittest.mock import patch

        with patch.object(run, "images") as mock:
            run.stream_images(None, "Bird", [], 0, 42)
            mock.assert_called_once_with(None, "Bird", [], 0, 588)
