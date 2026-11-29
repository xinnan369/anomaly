import subprocess
import sys
import unittest

import numpy as np

from tools.attribution.analyze import auc, contrast, grouped_metric, pixel_pool
from tools.attribution.development import observations, validate_split
from tools.attribution.summarize import summarize_gaps


class AttributionTest(unittest.TestCase):
    def test_patch_area_and_contrast(self):
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[0, 0] = 1
        pooled = pixel_pool(mask)
        self.assertAlmostEqual(float(pooled.sum()) * 196, 1)
        response = np.zeros((16, 16))
        response[0, 0] = 2
        foreground_minus_background, _ = contrast(response, pooled)
        self.assertGreater(foreground_minus_background, 1.9)
        np.testing.assert_allclose(contrast(np.ones((2, 16, 16)), pooled[None, ...])[0], [0, 0])

    def test_identity_includes_anomaly_flag_and_ties_get_half_credit(self):
        keys = [("Car", "001", flag, str(view)) for flag in (0, 1) for view in range(12)]
        self.assertEqual(grouped_metric(keys, np.arange(len(keys))), 100)
        self.assertEqual(auc([0, 1], [1, 1]), 50)

    def test_development_rejects_object_overlap(self):
        validate_split({"a", "b"}, {"c"}, {"a"}, {"b"})
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_split({"a", "b"}, {"b"}, {"a"}, {"b"})
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_split({"a", "b"}, {"c"}, {"a", "b"}, {"b"})

    def test_conditioning_controls_keep_axes_and_scale(self):
        fitted = np.array([[[[[1., 0.]]], [[[0., 1.]]]]])
        result = observations(fitted, fitted)
        np.testing.assert_allclose(result["conditioned"], 0)
        np.testing.assert_allclose(result["light_permuted"], 2)
        np.testing.assert_array_equal(result["scaled_x2"], 2 * result["conditioned"])
        self.assertTrue((result["unconditioned"] > result["conditioned"]).all())

    def test_missing_baseline_never_becomes_zero(self):
        rows = [{"category": "Doll", "method": method, "O-AUROC": v, "I-AUROC": v, "AUPRO": v}
                for method, v in [("B6", "80"), ("Dinomaly", ""), ("INP-Former", "90")]]
        zero, known = summarize_gaps(rows)
        self.assertIsNone(zero["B6_minus_official_AUPRO_pp"])
        self.assertEqual(known["B6_minus_official_AUPRO_pp"], -10)

    def test_offline_guard_blocks_dns_before_resolver(self):
        code = ("import socket; from tools.comprehensive.offline import enable_offline; "
                "enable_offline(); socket.getaddrinfo('invalid.example', 443)")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prohibits DNS lookups", result.stderr)
