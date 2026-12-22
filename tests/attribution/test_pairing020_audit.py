"""Synthetic tests of fail-closed independent archive checks."""
import csv
import io
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.attribution import pairing020_audit as a


def csv_bytes(rs):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, list(rs[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rs)
    return out.getvalue().encode()


class TestOutputInventory(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.data = b"safe,archive\n2,3\n"
        (self.path / "a.csv").write_bytes(self.data)
        self.manifest = {"a.csv": a.p.meta(self.data)}
        self.write_index()

    def write_index(self):
        (self.path / "outputs.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_good(self):
        self.assertEqual(a.verified_outputs(self.path, {"a.csv"}), {"a.csv": self.data})

    def test_wrong_bytes_with_valid_length(self):
        (self.path / "a.csv").write_bytes(self.data.replace(b"2", b"9"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            a.verified_outputs(self.path, {"a.csv"})

    def test_no_extra_or_missing_files(self):
        (self.path / "unlisted.csv").write_bytes(b"data")
        with self.assertRaisesRegex(ValueError, "inventory"):
            a.verified_outputs(self.path, {"a.csv"})
        (self.path / "unlisted.csv").unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            a.verified_outputs(self.path, {"a.csv", "b.csv"})

    def test_manifest_does_not_authorize_traversal(self):
        self.manifest["../a.csv"] = a.p.meta(self.data)
        self.write_index()
        with self.assertRaisesRegex(ValueError, "inventory"):
            a.verified_outputs(self.path, {"a.csv"})

    def test_duplicate_and_nonfinite_fields(self):
        (self.path / "outputs.json").write_bytes(b'{"a.csv":0,"a.csv":0}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            a.verified_outputs(self.path, {"a.csv"})
        with self.assertRaisesRegex(ValueError, "ragged"):
            a.rows(b"good,more\n1,2,3\n")
        with self.assertRaisesRegex(ValueError, "finite"):
            a.close(float("nan"), 0.0, "finite")


class APFixture:
    def __init__(self):
        methods = sorted(a.p.METHODS)
        self.expected = {c: {m: (0.25 + i * 0.02 + methods.index(m) * 0.001)
                             for m in methods} for i, c in enumerate(a.CLASSES)}
        self._point = csv_bytes([dict(category=c, method=m, AP=x)
                                 for c, d in self.expected.items() for m, x in d.items()])
        macro = self._record(a.CLASSES)
        dif = a.AP_DELTAS
        self.content = {
            "ap_points.csv": csv_bytes([dict(category=c, **self._record((c,))) for c in a.CLASSES]),
            "ap_leave_one.csv": csv_bytes([dict(omitted_category=c, **self._record(
                tuple(x for x in a.CLASSES if x != c))) for c in a.CLASSES]),
            "ap_leave_two.csv": csv_bytes([dict(omitted_category_1=c, omitted_category_2=d,
                                               **self._record(tuple(x for x in a.CLASSES
                                                                    if x not in (c, d))))
                                           for c, d in combinations(a.CLASSES, 2)]),
        }
        self.result = dict(macro=macro, leave_one_ranges_pp={}, leave_two_ranges_pp={},
                           historical_ordinary_intervals_pp={}, historical_adjusted_intervals_pp={},
                           positive_classes={})
        for k in dif:
            for mode in ("one", "two"):
                rs = a.rows(self.content[f"ap_leave_{mode}.csv"])
                self.result[f"leave_{mode}_ranges_pp"][k] = [min(float(q[k]) for q in rs),
                                                           max(float(q[k]) for q in rs)]
            self.result["positive_classes"][k] = sum(self._record((c,))[k] > 0 for c in a.CLASSES)
        self.hist = dict(comparisons={}, main={})
        for k, m in (("CB", "B"), ("CB40", "B40"), ("CP", "P")):
            x = macro["C20_AP_pct"]-macro[f"{m}_AP_pct"]
            key = "C20_minus_" + m + "_pp"
            self.hist["main"][k] = dict(adjusted=[x, x-0.1, x+0.1])
            self.result["historical_adjusted_intervals_pp"][key] = [x, x-0.1, x+0.1]

    def bytes(self, path):
        assert path == a.p.E3 + "points.csv"
        return self._point

    def json(self, path):
        assert path == a.p.E3 + "summary.json"
        return self.hist

    def _record(self, classes):
        v = {f"{m}_AP_pct": 100*sum(self.expected[c][m] for c in classes)/len(classes)
             for m in self.expected[classes[0]]}
        for d in a.AP_DELTAS:
            left, right = d[:-3].split("_minus_")
            v[d] = v[f"{left}_AP_pct"]-v[f"{right}_AP_pct"]
        return v


class TestNumericalAudit(unittest.TestCase):
    def test_all_exclusion_pairs(self):
        f = APFixture()
        out = a.ap_checks(f.content, f, f.result)
        self.assertEqual((out["classes"], out["leave_one"], out["leave_two"]), (10, 10, 45))

    def test_resealed_wrong_leave_two_rejected(self):
        f = APFixture()
        records = a.rows(f.content["ap_leave_two.csv"])
        records[-1]["C20_minus_R20_pp"] = "5.1"  # checksum alone cannot catch a reseal
        f.content["ap_leave_two.csv"] = csv_bytes(records)
        with self.assertRaisesRegex(ValueError, "absolute error"):
            a.ap_checks(f.content, f, f.result)

    def test_discrete_sign_examples(self):
        self.assertEqual(a.q_int({(1, 2): 1, (1, 3): 3, (2, 3): 5}, (2,)), 3)
        self.assertAlmostEqual(a.p95([0, 10]), 9.5)
        v = a.signed(dict(P=100, Bcal=116, B40=120, C20=117))
        self.assertEqual([v[k] for k in a.SEGMENTS], [16, 4, -3, 17])


if __name__ == "__main__":
    unittest.main()
