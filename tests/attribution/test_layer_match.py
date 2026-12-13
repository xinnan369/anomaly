import unittest
import numpy as np
from tools.attribution import layer_match as lm
from tools.attribution import st_nrc_math as math


class LayerMatching(unittest.TestCase):
    def test_norm_and_distance(self):
        a, norm = math.normalize(np.array([[3, 4]], np.float16))
        self.assertEqual(norm[0], 5)
        np.testing.assert_allclose(a, [[0.6, 0.8]])
        q = np.broadcast_to(a, (1, 10, 2))
        ref = np.broadcast_to(a, (256, 10, 2, 2))
        d, valid = math.squared_distances(q, ref, np.array([0]))
        np.testing.assert_allclose(d, 0, atol=1e-6)
        self.assertEqual(valid.sum(), 4)
        with self.assertRaises(ValueError):
            math.normalize(np.zeros((2, 2)))

    def test_boundaries(self):
        ix, mask = math.offsets(np.array([0, 15, 17, 255]))
        np.testing.assert_array_equal(mask.sum(1), [4, 4, 9, 4])
        self.assertNotIn(16, ix[1, mask[1]])
        self.assertIn(17, ix[2, mask[2]])
        np.testing.assert_array_equal(ix[:, 4], [0, 15, 17, 255])

    def test_loo(self):
        ids = list(range(18))
        self.assertEqual(len(math.reference_indices(ids, 1, True)), 17)
        self.assertNotIn(1, math.reference_indices(ids, 1, True))
        self.assertEqual(len(math.reference_indices(ids, 18, False)), 18)
        with self.assertRaises(ValueError):
            math.reference_indices(ids, 3, False)

    def test_penalty(self):
        raw = np.ones((1, 10, 2, 9), np.float32)
        raw[..., 0] = raw[..., 8] = 0
        _, mask = math.offsets(np.array([0]))
        a, b = lm.reduce(raw, mask, 0.1)
        np.testing.assert_allclose(b, 0.2)
        np.testing.assert_allclose(a, 0.2)
        raw[..., 4] = 0.05
        np.testing.assert_allclose(lm.reduce(raw, mask, 0.1)[0], 0.05)

    def test_float32_order(self):
        rng = np.random.default_rng(10)
        raw = rng.random((256, 10, 17, 9), dtype=np.float32)
        _, mask = math.offsets(np.arange(256))
        for i in range(0, 256, 64):
            a, b = lm.reduce(raw[i : i + 64], mask[i : i + 64], 0.002)
            cur = mask[i : i + 64]
            for slots in math.offset_types():
                where = (cur == np.isin(np.arange(9), slots)).all(1)
                if not where.any():
                    continue
                block = (
                    raw[i : i + 64] + np.float32(0.002) * math.RING.astype(np.float32)
                )[where][..., slots]
                np.testing.assert_array_equal(a[where], math.decompose(block)[0])
                np.testing.assert_array_equal(b[where], block.min((-1, -2)))

    def test_mix(self):
        x = np.arange(64, dtype=float)
        s = dict.fromkeys(lm.LAYERS, 2.0)
        v = lm.mix(dict.fromkeys(lm.LAYERS, x), s)
        for k in lm.METHODS:
            np.testing.assert_array_equal(v[k], x)
        a = {k: x**j for j, k in enumerate(lm.LAYERS, 1)}
        for k, v in lm.mix({k: 2 * y + 3 for k, y in a.items()}, s).items():
            np.testing.assert_allclose(v, 2 * lm.mix(a, s)[k] + 3)

    def test_strict(self):
        a = np.ones((6, 12, 256))
        s = lm.ordered(a)
        cut = lm.t.cut("virtual", "R0", a, s, list(range(6)), None)
        self.assertEqual(cut["equal_patch_count"], a.size)
        self.assertEqual(cut["equal_object_count"], 6)
        self.assertFalse(any(v.any() for v in lm.t.flags(a, s, [1.0, 1.0])))
        a[0, 0, 0] = 2.0
        self.assertAlmostEqual(lm.ordered(a)[0], 13 / 12)
