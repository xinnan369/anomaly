import unittest

import cv2
import numpy as np

from tools.attribution.nrc_alignment import CONFIG, alignment, gradients
from tools.attribution.nrc_math import scores
from tools.attribution.vicr_inventory import read_json


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(CONFIG)["alignment"]
        self.native = np.random.default_rng(42011).integers(
            16, 220, (224, 224), dtype=np.uint8
        )

    def compare(self, dx, dy):
        desc = gradients(self.native, self.config)
        shifted = cv2.warpAffine(
            self.native, np.float32([[1, 0, dx], [0, 1, dy]]), (224, 224)
        )
        transformed = np.clip(shifted.astype(np.float32) * 0.8 + 17, 0, 255).astype(
            np.uint8
        )
        return alignment(desc, gradients(transformed, self.config), self.config)

    def test_correct_small_displacement(self):
        value = self.compare(2, -1)
        self.assertTrue(value["pass"])
        self.assertAlmostEqual(value["median_px"], np.sqrt(5), delta=0.15)

    def test_large_displacement_and_texture_loss(self):
        value = self.compare(6, -2)
        self.assertFalse(value["pass"])
        self.assertLess(value["within_valid"], 0.1)
        blank = np.zeros((224, 224), dtype=np.float32)
        none = alignment(blank, blank, self.config)
        self.assertEqual(none["valid"], 0)
        self.assertIsNone(none["within_valid"])

    def test_gate_keeps_boundary_and_invalid_cells(self):
        value = self.compare(0, 0)
        self.assertEqual(value["anchors"], 256)
        self.assertGreater(value["boundary"], 0)
        self.assertEqual(value["coverage"], value["valid"] / 256)


class MathTests(unittest.TestCase):
    def test_target_is_excluded_and_shared_renaming_invariant(self):
        d = np.random.default_rng(42011).uniform(0.01, 2, (18, 10, 5))
        real = scores(d, 0.4, 2)
        changed = d.copy()
        changed[:, 2] += np.linspace(0.0, 20.0, 18)[:, None]
        with_changed = scores(changed, 0.4, 2)
        np.testing.assert_array_equal(real["q"], with_changed["q"])
        target = np.arange(18 * 5).reshape(18, 5)
        np.testing.assert_array_equal(
            (np.exp(real["q"]) * target).sum(0),
            (np.exp(with_changed["q"]) * target).sum(0),
        )
        perm = np.roll(np.arange(18), 3)
        common = scores(d[perm], 0.4, 2)
        wrong = scores(d, 0.4, 2, perm)
        for signal in ("L", "C", "A", "minimum"):
            np.testing.assert_allclose(real[signal], common[signal], rtol=0, atol=2e-15)
        np.testing.assert_allclose(real["A"], wrong["A"], rtol=0, atol=2e-15)
        np.testing.assert_array_equal(real["minimum"], wrong["minimum"])
        self.assertGreater(float(np.max(abs(real["L"] - wrong["L"]))), 0.01)
        np.testing.assert_allclose(
            real["conditional"] - real["A"], -0.4 * real["L"], rtol=0, atol=2e-15
        )

    def test_uniform_context_no_conflict_and_bad_numbers_stop(self):
        distance = np.ones((17, 10, 2))
        distance[:, 1, 0] = np.linspace(0, 1, 17)
        np.testing.assert_allclose(scores(distance, 1e-6, 1)["C"], 0, atol=1e-12)
        distance[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid"):
            scores(distance, 0.1, 0)
