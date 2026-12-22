"""Synthetic fail-closed tests for TASK-021 timing statistics."""
import copy
import unittest

import numpy as np

from tools.attribution import efficiency_stats as s


def ledger(counts, fn):
    return [
        dict(category=c, ordinal=i, round=r, position=p, method=m,
             seconds=fn(c, i, r, m), reads=120, encoded=s.BUDGET[m])
        for c, i, r, p, m in s.schedule(counts)
    ]


class EfficiencyStatsTests(unittest.TestCase):
    def setUp(self):
        self.counts = {"Bird": 2, "Dice": 1}
        self.ledger = ledger(self.counts, lambda c, i, r, m: 20 + i + r)

    def test_full_design_has_1475_rows_and_balanced_positions(self):
        rows = list(s.schedule())
        self.assertEqual(len(rows), 1475)
        self.assertEqual(rows[0][:4], ("Bird", 0, 0, 0))
        self.assertEqual(rows[-1][:4], ("Tube", 5, 4, 4))
        for start in range(0, len(rows), 25):
            obj = rows[start:start + 25]
            for pos in range(5):
                self.assertEqual(set(x[4] for x in obj if x[3] == pos), set(s.METHODS))
            for rep in range(5):
                self.assertEqual(set(x[4] for x in obj if x[2] == rep), set(s.METHODS))

    def test_missing_extra_duplicate_or_reordered(self):
        rows = self.ledger
        for broken in (rows[:-1], rows + rows[-1:], rows[:4] + rows[3:-1],
                       rows[1:2] + rows[:1] + rows[2:]):
            with self.subTest(broken=broken[:2]):
                with self.assertRaises(ValueError):
                    s.summarize(broken, self.counts)

    def test_budget_nonpositive_nonfinite_missing_and_extra_field(self):
        for name, bad in (("reads", 119), ("reads", 121), ("encoded", 0), ("encoded", 600),
                          ("seconds", float("nan")), ("seconds", float("inf")),
                          ("seconds", 0), ("seconds", -1), ("seconds", True), ("ordinal", 0.5)):
            rows = copy.deepcopy(self.ledger)
            rows[0][name] = bad
            with self.subTest(name=name, bad=bad):
                with self.assertRaises(ValueError):
                    s.summarize(rows, self.counts)
        for mutate in (lambda r: r.pop("reads"), lambda r: r.update(specimen_id="private")):
            rows = copy.deepcopy(self.ledger)
            mutate(rows[0])
            with self.assertRaises(ValueError):
                s.summarize(rows, self.counts)

    def test_object_median_equal_class_mean_and_paired_ci(self):
        # Bird contributes 12, Dice 30; not the pooled-object mean 18.
        # Constant paired ratio makes all 10,000 paired draws exactly 0.65.
        def times(c, i, rep, m):
            b40 = (10 + 4*i if c == "Bird" else 30) * (100 if rep == 4 else 1)
            return b40 * (0.65 if m == "C20" else 1.0)
        v = s.summarize(ledger(self.counts, times), self.counts)
        self.assertAlmostEqual(v["overall"]["B40"]["mean_seconds"], 21)
        self.assertEqual(v["overall"]["B40"]["median_seconds"], 14)
        self.assertEqual(v["overall"]["B40"]["p95_seconds"], 30)
        self.assertAlmostEqual(v["overall"]["C20"]["mean_seconds"], 13.65)
        self.assertAlmostEqual(v["overall"]["B40"]["serial_objects_per_second"], 1/21)
        np.testing.assert_allclose(v["saving_pct_paired_ci95"], (35, 35))
        self.assertEqual(v["decision"], "ENGINEERING_POINT_TARGET_MET")
        self.assertTrue(v["ci_lower_meets_30pct"])
        self.assertTrue(v["stable_saving_evidence"])
        self.assertEqual(v["by_category"]["Dice"]["methods"]["B40"]["max_all_repeats_seconds"], 3000)

    def test_nonconstant_pairing_matches_separate_scalar_calculation(self):
        def times(c, i, rep, m):
            b40 = (2 + i if c == "Bird" else 7)
            return b40 - (i + (c == "Bird") if m == "C20" else 0)
        v = s.summarize(ledger(self.counts, times), self.counts)
        rng = np.random.Generator(np.random.PCG64(420211))
        draws = rng.integers(0, 2, size=(10000, 2))
        expect = []
        for i, j in draws:
            c20_macro = (((1 + 1) / 2) + 7) / 2
            b40_macro = (((2 + i + 2 + j) / 2) + 7) / 2
            expect.append(100 * (1 - c20_macro / b40_macro))
        np.testing.assert_allclose(v["saving_pct_paired_ci95"], np.quantile(expect, [.025, .975]))
        self.assertEqual(v["decision"], "ENGINEERING_POINT_TARGET_NOT_MET")
        self.assertTrue(v["stable_saving_evidence"])
        self.assertFalse(v["ci_lower_meets_30pct"])
        self.assertAlmostEqual(v["by_category"]["Bird"]["leave_this_category_out_saving_pct"], 0)

    def test_zero_difference_is_not_evidence_and_does_not_leak_identity(self):
        v = s.summarize(self.ledger, self.counts)
        self.assertEqual(v["saving_pct_paired_ci95"], [0, 0])
        self.assertFalse(v["stable_saving_evidence"])
        self.assertFalse(v["by_category"]["Bird"]["c20_faster"])


if __name__ == "__main__":
    unittest.main()
