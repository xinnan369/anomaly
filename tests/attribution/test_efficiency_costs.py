import unittest

from tools.attribution import efficiency_costs as c


def inputs(c20_setup, b40_setup, c20_query=1.0, b40_query=2.0):
    base = dict(gamma_seconds={"status": "not_applicable"},
                design_seconds={"status": "not_applicable"},
                initial_load_seconds={"status": "included", "in": "bank_seconds"})
    charges = {
        k: {"C20": dict(base, bank_seconds=c20_setup),
            "B40": dict(base, bank_seconds=b40_setup)} for k in c.CATEGORIES
    }
    timing = {"by_category": {
        k: {"methods": {
            m: {"mean_seconds": c20_query if m == "C20" else b40_query} for m in c.METHODS
        }} for k in c.CATEGORIES
    }}
    return charges, timing


class EfficiencyCostsTests(unittest.TestCase):
    def fit(self, *args):
        return c.summarize(*inputs(*args))["by_category"]["Bird"]

    def test_strict_crossing_and_volumes(self):
        result = self.fit(11, 1)
        self.assertEqual(result["c20_vs_b40"]["first_integer_with_durable_saving"], 11)
        row = result["methods"]["C20"]["by_volume"]["10"]
        self.assertEqual(row["total_seconds"], 21)
        self.assertEqual(row["amortized_seconds_per_object"], 2.1)
        self.assertIsNone(result["methods"]["A"]["by_volume"]["10"]["total_seconds"])

    def test_exact_decimal_boundary(self):
        result = self.fit(.7, .1, .1, .3)
        self.assertEqual(result["c20_vs_b40"]["first_integer_with_durable_saving"], 4)

    def test_missing_unknown_and_explicit_shared_cancellation(self):
        charges, timing = inputs(11, 1)
        charges["Bird"]["C20"].pop("gamma_seconds")
        self.assertEqual(c.summarize(charges, timing)["by_category"]["Bird"]["c20_vs_b40"]["status"], "unknown_setup")
        charges["Bird"]["shared"] = {"one_identical_process": None}
        for m in ("C20", "B40"):
            charges["Bird"][m]["gamma_seconds"] = {"shared": "one_identical_process"}
        out = c.summarize(charges, timing)["by_category"]["Bird"]
        self.assertEqual(out["c20_vs_b40"]["first_integer_with_durable_saving"], 11)
        self.assertIsNone(out["methods"]["C20"]["setup_seconds"])
        self.assertIsNone(out["methods"]["B40"]["setup_seconds"])

    def test_finite_discount_can_cease_to_win(self):
        result = self.fit(2, 10, 4, 2)
        self.assertEqual(result["c20_vs_b40"]["status"], "temporary_only")
        self.assertEqual(result["c20_vs_b40"]["last_integer_with_temporary_saving"], 3)
        self.assertEqual(self.fit(10, 10, 4, 2)["c20_vs_b40"]["status"], "no_strict_saving")

    def test_estimate_is_labeled_and_same_charge_is_counted_once(self):
        charges, timing = inputs(11, 1)
        records = charges["Bird"]
        records["shared"] = {"a": {"status": "estimated", "seconds": 2}}
        records["C20"]["gamma_seconds"] = records["C20"]["design_seconds"] = {"shared": "a"}
        out = c.summarize(charges, timing)["by_category"]["Bird"]
        self.assertEqual(out["methods"]["C20"]["setup_seconds"], 13)
        self.assertEqual(out["methods"]["C20"]["setup_status"], "estimated")
        self.assertTrue(out["c20_vs_b40"]["estimate_uses_unmeasured_cost"])

    def test_false_or_malformed_evidence_is_rejected(self):
        charges, timing = inputs(11, 1)
        for invalid in (-1, float("nan"), True, {"shared": "not_declared"}):
            charges["Bird"]["C20"]["design_seconds"] = invalid
            with self.assertRaises(ValueError):
                c.summarize(charges, timing)
        charges["Bird"]["C20"]["design_seconds"] = {"status": "included", "in": "design_seconds"}
        with self.assertRaises(ValueError):
            c.summarize(charges, timing)


if __name__ == "__main__":
    unittest.main()
