"""Synthetic coverage of pairing020 transfer/report implementation."""
import copy
import unittest

import numpy as np

from tools.attribution import pairing020_transfer as t


class Transfer(unittest.TestCase):
    def test_csv_schema_and_duplicate_keys(self):
        for bad in (b'a,a\n1,2\n', b'a,b\n1\n', b'a,b\n1,2,3\n', b'a,b\n'):
            with self.assertRaises(ValueError):
                t.csv_rows(bad)
        self.assertEqual(t.csv_rows(b'a,b\n1,2\n'), [dict(a='1', b='2')])

    def test_bootstrap_strata_and_order(self):
        labels = {c: np.array([1, 0, 1, 0, 1]) for c in reversed(t.CATEGORIES)}
        w = t.bootstrap_weights(labels, draws=25)
        self.assertEqual(tuple(w), t.CATEGORIES)
        for c, a in w.items():
            self.assertEqual(a.shape, (26, 5))
            np.testing.assert_array_equal(a[0], np.ones(5))
            np.testing.assert_array_equal(a[:, labels[c] == 0].sum(1), np.full(26, 2))
            np.testing.assert_array_equal(a[:, labels[c] == 1].sum(1), np.full(26, 3))
        self.assertFalse(np.array_equal(w["Bird"], w["Car"]))
        np.testing.assert_array_equal(w["Bird"], t.bootstrap_weights(labels, draws=25)["Bird"])
        with self.assertRaises(ValueError):
            t.bootstrap_weights({**labels, "Bird": np.ones(5, dtype=int)})

    def test_mismatched_error_order_data_and_references(self):
        rows = [dict(category="Bird", index=i, view=v,
                     **{k: i + v + 1 for k in t.ERROR_COLS})
                for i in range(2) for v in range(t.NV)]
        means = t.view_means(rows, "Bird", 2, view_major=False)
        self.assertEqual(list(means["E_C"]), [6.5, 7.5])
        bad = copy.deepcopy(rows)
        bad[0], bad[1] = bad[1], bad[0]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            t.view_means(bad, "Bird", 2, view_major=False)
        with self.assertRaisesRegex(ValueError, "error views"):
            t.view_means(rows[1:], "Bird", 2, view_major=False)
        bad = copy.deepcopy(rows)
        bad[0]["M_C"] = 4
        with self.assertRaisesRegex(ValueError, "pixel_C20"):
            t.view_means(bad, "Bird", 2, view_major=False)
        for row in rows:
            del row["M_C"], row["M_B"]
        rows.sort(key=lambda r: (r["view"], r["index"]))
        self.assertEqual(list(t.view_means(rows, "Bird", 2, view_major=True, fit=True)["E_C"]),
                         [6.5, 7.5])

    def test_ratio_macro_then_division_preserves_undefined_draws(self):
        vals = {
            "Bird": {"E_C": np.array([1., 4., 1.]), "E_R": np.array([2., 0., 1.])},
            "Car": {"E_C": np.array([12., 1., 4.]), "E_R": np.array([4., 0., 8.])},
        }
        got = t._ratio_series(vals, ("Bird", "Car"), "E_C/E_R")
        self.assertAlmostEqual(got[0], 13/6)
        self.assertTrue(np.isnan(got[1]))
        self.assertAlmostEqual(got[2], 5/9)
        self.assertEqual(t.interval(got), [13/6, None, None])
        self.assertEqual(t.interval(None), [None, None, None])
        self.assertEqual(t.interval(np.array([9., 1., 2., 3.])), [9., 1.05, 2.95])
        self.assertIsNone(t._ratio_series(vals, ("Bird", "Car"), "M_C/M_B"))

    def test_e3_rollup_is_order_sensitive_and_reconciles_gates(self):
        objects, views = [], []
        for method in t.METHODS:
            for i in range(2):
                row = dict(category="Bird", identity=i, label=i, positive=i*12,
                           regions=i*12, tiny=i*12, gate="False", method=method,
                           area=(5+i)*12, tp=i*12, fp=5*12, domains=12, edge=0)
                objects.append(row)
                views.extend(dict(category="Bird", identity=i, method=method, view=v,
                                  area=5+i, tp=i, fp=5, domains=1, edge=0) for v in range(12))
        pop = dict(n=2, category="Bird", normal=1, abnormal=1, positive=12,
                   regions=12, tiny=12, views=24, fp=0, fn=1)
        np.testing.assert_array_equal(t.validate_e3_rollup(objects, views, pop, "Bird"), [0, 1])
        views[0], views[1] = views[1], views[0]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            t.validate_e3_rollup(objects, views, pop, "Bird")
        views[0], views[1] = views[1], views[0]
        objects[3]["label"] = 0
        with self.assertRaisesRegex(ValueError, "metadata drift"):
            t.validate_e3_rollup(objects, views, pop, "Bird")

    def test_ap_identity_and_all_leave_two_combinations(self):
        all_points = {}
        rows, scores = [], {}
        for j, c in enumerate(t.CATEGORIES):
            p = {m: 0.02 * (i+1) + (j/100 if m == "C20" else 0.0)
                 for i, m in enumerate(t.METHODS)}
            all_points[c] = p
            rows.extend(dict(category=c, method=m, AP=p[m]) for m in t.METHODS)
            scores[c] = {"metrics": {m: dict(AP=dict(point=v)) for m, v in p.items()}}
        def dif(a, b):
            d = [100*(p[a]-p[b]) for p in all_points.values()]
            return [sum(d)/10, -1., 5.]
        delta = [100*(p["C20"]-p["B"]) for p in all_points.values()]
        hist = dict(class_c20_b=delta, leave_one=[(sum(delta)-x)/9 for x in delta],
                    p_positive_classes=10, decision={"parts": {"cb_categories": True}},
                    comparisons={m: dif("C20", m) for m in t.METHODS if m != "C20"})
        hist["comparisons"]["Cflip-B"] = dif("Cflip", "B")
        hist["main"] = {k: dict(ordinary=v, adjusted=v) for k, v in (
            ("CB", dif("C20", "B")), ("CB40", dif("C20", "B40")), ("CP", dif("C20", "P")))}
        res, by_class, loo, l2o = t.ap_tables(rows, scores, hist, [])
        self.assertEqual((len(by_class), len(loo), len(l2o)), (10, 10, 45))
        self.assertEqual(res["minimum_leave_two_c20_b"], ["Teapot", "Tube"])
        self.assertLessEqual(res["decomposition_max_abs_pp"], t.ATOL)
        rows[-1]["AP"] += 1e-3
        with self.assertRaisesRegex(ValueError, "archive parity"):
            t.ap_tables(rows, scores, hist, [])

    def test_archived_parity_rejects_endpoint_or_missing_mismatch(self):
        with self.assertRaisesRegex(ValueError, "parity"):
            t._parity([0., 0., 0.], [0., 0., 2e-10], "endpoints", [])
        with self.assertRaisesRegex(ValueError, "undefined"):
            t._parity([None], [0.], "undefined", [])


if __name__ == "__main__":
    unittest.main()
