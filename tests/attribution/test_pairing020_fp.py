import math
import unittest

import numpy as np

from tools.attribution import pairing020_fp as fp


class CounterfactualCountsTests(unittest.TestCase):
    def test_signed_stage_differences_telescope(self):
        values = dict(P=12, Bcal=19, B40=21, C20=17)
        d = fp.diff_counts(values)
        self.assertEqual([d[k] for k in fp.SEGMENTS], [7, 2, -4, 5])
        self.assertEqual(sum(d[k] for k in fp.SEGMENTS[:-1]), d["C20_minus_P"])

    def test_concentration_normalizer_is_positive_part_not_net(self):
        rows = [
            dict(category="Car", object_index=1, fp_C20_minus_P=8, tp_C20_minus_P=0),
            dict(category="Car", object_index=2, fp_C20_minus_P=3, tp_C20_minus_P=-2),
            dict(category="Car", object_index=3, fp_C20_minus_P=-8, tp_C20_minus_P=3),
            dict(category="Car", object_index=4, fp_C20_minus_P=0, tp_C20_minus_P=-1),
        ]
        out, top = fp.concentration(rows)
        self.assertEqual((out["fp_up"], out["fp_tied"], out["fp_down"]), (2, 1, 1))
        self.assertEqual((out["fp_positive_pixels"], out["fp_negative_pixels"], out["fp_net"]), (11, -8, 3))
        self.assertEqual(out["top1_share_of_positive"], 8/11)
        self.assertEqual(out["top5_share_of_positive"], 1)
        self.assertEqual((out["fp_up_tp_not_up"], out["fp_up_tp_not_up_fp"],
                          out["fp_up_tp_not_up_tp"]), (2, 11, -2))
        self.assertEqual((out["tp_down"], out["tp_down_fp"], out["tp_down_tp"]), (2, 3, -3))
        self.assertEqual(top[0]["object_index"], 1)

    def test_concentration_absent_positive_mass_is_undefined(self):
        z = dict(category="Bird", object_index=0, fp_C20_minus_P=-3, tp_C20_minus_P=-1)
        out, top = fp.concentration([z])
        self.assertIsNone(out["top1_share_of_positive"])
        self.assertIsNone(out["top5_share_of_positive"])
        self.assertIsNone(out["top10_share_of_positive"])
        self.assertFalse(top)

    def test_signed_redistribution_keeps_negative_counts_signed(self):
        rows = [{f"{m}_{s}": v for m in fp.METRICS for s in fp.SEGMENTS} for v in (5, -4, 0)]
        r = fp.signed_redistribution(rows)[0]
        self.assertEqual((r["increase"], r["decrease"], r["net"]), (5, -4, 1))
        self.assertEqual((r["objects_up"], r["objects_down"], r["objects_tied"]), (1, 1, 1))

    def test_weighted_rate_denominator_varies_by_sampled_object(self):
        w = np.array([[1, 1], [2, 0], [0, 2]], dtype=np.int64)
        numer = fp.times(w, [20, -10])
        denom = fp.times(w, [100, 50])
        np.testing.assert_allclose(fp.ratio(numer, denom), [1/15, .2, -.2], atol=1e-15, rtol=0)

    def test_micro_not_macro_for_different_background_sizes(self):
        counts, background = np.array([1, 3]), np.array([10, 50])
        macro = fp.ratio(counts, background).mean()
        micro = fp.ratio(counts.sum(), background.sum())
        self.assertAlmostEqual(macro, .08)
        self.assertAlmostEqual(micro, 1/15)
        self.assertNotEqual(micro, macro)

    def test_interval_keeps_identity_and_does_not_drop_undetermined_draw(self):
        self.assertEqual(fp.interval(np.array([7.0, 1., 2., 3.])), (7., 1.05, 2.95))
        self.assertEqual(fp.interval(np.array([5.0, 2., np.nan])), (5., None, None))
        self.assertTrue(math.isnan(fp.ratio(0, 0).item()))
        self.assertIsNone(fp.frac(0, 0))

    def test_order_and_duplicate_coverage_rejected(self):
        rows = [dict(i="2"), dict(i="3")]
        self.assertEqual(len(fp.keyed(rows, ("i",), [("2",), ("3",)], "test")), 2)
        for wrong in (list(reversed(rows)), [rows[0], rows[0]], rows[:1]):
            with self.assertRaisesRegex(ValueError, "wrong order/coverage"):
                fp.keyed(wrong, ("i",), [("2",), ("3",)], "test")

    def test_csv_rejects_missing_values_and_duplicate_columns(self):
        class Source:
            def __init__(self, content):
                self.content = content
            def bytes(self, _path):
                return self.content
        self.assertEqual(fp.csv_rows(Source(b"a,b\n1,2\n"), "fake"), [{"a": "1", "b": "2"}])
        for corrupt in (b"a,a\n1,2\n", b"a,b\n1\n", b"a,b\n1,2,3\n"):
            with self.assertRaises(ValueError):
                fp.csv_rows(Source(corrupt), "fake")


if __name__ == "__main__":
    unittest.main()
