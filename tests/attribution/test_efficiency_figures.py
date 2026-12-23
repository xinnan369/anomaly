"""Synthetic-only rendering, not performance evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from tools.attribution import efficiency_figures as f


def synthetic():
    timing = {
        "valid_objects": 59, "valid_timing_rows": 1475,
        "overall": {m: {"mean_seconds": 7 + j / 2} for j, m in enumerate(f.METHODS)},
    }
    by_category = {}
    diagnostics = {}
    for c in f.CATEGORIES:
        by_category[c] = {"methods": {
            m: {"setup_seconds": 300 + j*500,
                "setup_status": "estimated" if m == "C20" else "measured_or_verified_not_applicable",
                "by_volume": {str(n): {"amortized_seconds_per_object": (300 + j*500) / n + 7 + j/2}
                              for n in (1, 10, 100, 1000)}}
            for j, m in enumerate(f.METHODS)
        }}
        diagnostics[c] = {
            m: {s: (k+1)*.2 + j*.03 for k,s in enumerate(f.STAGES) if s not in {"transfer"}}
            for j,m in enumerate(f.METHODS)
        }
    ap = {m: 15 + j*.1 for j,m in enumerate(f.METHODS)}
    return timing, {"by_category": by_category}, ap, diagnostics


class EfficiencyFigureTests(unittest.TestCase):
    def test_incomplete_primary_yields_no_svgs(self):
        inputs = synthetic()
        inputs[0]["valid_timing_rows"] = 1474
        with TemporaryDirectory() as d:
            result = f.render(*inputs, Path(d))
            self.assertTrue(all(x == "BLOCKED_INCOMPLETE_PRIMARY" for x in result.values()))
            self.assertEqual(len(list(Path(d).glob("*.svg"))), 0)

    def test_three_editable_vector_svgs_and_no_invented_zero(self):
        with TemporaryDirectory() as d:
            result = f.render(*synthetic(), Path(d))
            self.assertEqual(result["diagnostic_stages"], "MEASURED_TEN_CLASS_CELLS")
            files = sorted(Path(d).glob("*.svg"))
            self.assertEqual(len(files), 3)
            for file in files:
                root = ET.parse(file).getroot()
                self.assertGreater(len(list(root.iter("{http://www.w3.org/2000/svg}text"))), 10)
                self.assertEqual(len(list(root.iter("{http://www.w3.org/2000/svg}image"))), 0)
            self.assertNotIn("Query transfer", files[1].read_text(encoding="utf-8"))

    def test_missing_bank_and_diagnostics_returns_availability_instead_of_zero(self):
        timing, costs, ap, diagnostics = synthetic()
        costs.clear()
        diagnostics.clear()
        with TemporaryDirectory() as d:
            result = f.render(timing, costs, ap, diagnostics, Path(d))
            self.assertEqual(result["amortization"], "BLOCKED_NO_COMPLETE_METHOD_SETUP")
            self.assertEqual(result["diagnostic_stages"], "BLOCKED_NO_COMPLETE_DIAGNOSTIC_CELL")
            self.assertEqual(len(list(Path(d).glob("*.svg"))), 1)


if __name__ == "__main__":
    unittest.main()
