"""Synthetic evaluator-side regressions; no historical assets are opened."""
import unittest

import numpy as np

from tools.attribution.phase_diagnostics import (
    PredictionSeal, ap_comparisons, diagnostics, fit_o_p99, seal_predictions,
)


class DiagnosticsTests(unittest.TestCase):
    def fixture(self):
        base = np.arange(16).reshape(1, 4, 4).astype(np.float32)
        maps = {"B40": base, "B": base + 2, "C20": base - 1}
        mask = np.zeros(base.shape, bool)
        mask[0, 0, :4] = True
        hist = np.zeros((1, 10, 4, 4))
        for col, n in enumerate((0, 3, 4, 10)):
            hist[0, :n, 0, col] = 2
        hist[0, 4, 0, 1] = 1  # strict threshold: equality not high
        return maps, mask, hist

    def test_sealed_evaluation_and_no_feedback(self):
        maps, mask, hist = self.fixture()
        seal = seal_predictions(maps)
        before = seal.maps["C20"].copy()
        args = dict(historical_o=hist, fit_p99=1, positive=mask,
                    threshold={"C20": 0.}, edge_px=1)
        out = diagnostics(seal, **args)
        self.assertEqual(out["lamp_groups"]["C20"]["0-3"], {"positive_n": 2, "hit_n": 0})
        self.assertEqual(out["lamp_groups"]["C20"]["4-6"], {"positive_n": 1, "hit_n": 1})
        errors = out["error_vs_B40"]
        self.assertEqual(errors["B"]["positive"], {"n": 4, "sq_error_sum": 16.})
        self.assertEqual(errors["C20"]["edge"], {"n": 12, "sq_error_sum": 12.})
        self.assertEqual(errors["C20"]["tail"], {"n": 1, "sq_error_sum": 1.})
        options = dict(args, positive=~mask, historical_o=np.full_like(hist, 3))
        changed = diagnostics(seal, **options)
        self.assertNotEqual(out["lamp_groups"], changed["lamp_groups"])
        self.assertEqual(out["prediction_sha256"], changed["prediction_sha256"])
        maps["C20"][:] = -4
        np.testing.assert_array_equal(seal.maps["C20"], before)
        with self.assertRaises(ValueError):
            seal.maps["C20"].setflags(write=True)
        with self.assertRaises(ValueError):
            diagnostics(maps, **args)
        with self.assertRaises(ValueError):
            diagnostics(PredictionSeal(maps, seal.sha256), **args)

    def test_p99_native_mapping_and_controls(self):
        fit = np.broadcast_to(np.arange(102).reshape(102,1,1,1), (102,10,1,1))
        np.testing.assert_array_equal(fit_o_p99(fit), np.full((10,1,1), 100))
        mask = np.zeros((224,224), bool)
        mask[0, 6] = mask[0, 7] = True
        score = np.ones(mask.shape, np.float32)
        hist = np.zeros((10,32,32))
        hist[:3, 0, 0] = hist[:4, 0, 1] = 1
        seal = seal_predictions(dict(B=score, B40=score, C20=score))
        out = diagnostics(seal,historical_o=hist,fit_p99=0,positive=mask,threshold={"C20":0})
        self.assertEqual(out["lamp_groups"]["C20"]["0-3"], {"positive_n": 1, "hit_n": 1})
        c = ap_comparisons(dict(B=2, B40=3, C20=2.5, Cflip=1.))
        self.assertEqual(c["Cflip-B"], -1.)
        self.assertEqual(c["B40-gain-retained"], .5)
        self.assertIsNone(c["C20-R20"])
        self.assertIsNone(ap_comparisons(dict(B=2, B40=2, C20=2.5))["B40-gain-retained"])
        self.assertIsNone(ap_comparisons(dict(B=2, B40=1, C20=2.5))["B40-gain-retained"])


if __name__ == "__main__":
    unittest.main()
