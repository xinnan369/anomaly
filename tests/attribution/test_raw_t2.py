import unittest
from unittest.mock import Mock, patch
import numpy as np
from tools.attribution import raw_t2 as t


class NativeTests(unittest.TestCase):
    def test_cube(self):
        case = t.cube()
        self.assertFalse(case["native_gt"])
        self.assertTrue(case["continuous_gt"])
        self.assertEqual(
            case["continuous"] - case["native"], 3 * np.spacing(case["native"])
        )

    def test_full_axis(self):
        for width in (13, 15):
            bank = np.zeros((2, 12, width, 256))
            bank[:, :, 2, 1] = np.arange(12)
            np.testing.assert_array_equal(t.native(bank), [5.5, 5.5])

    def test_quantile_and_ties(self):
        x = np.arange(3072.0).reshape(1, 12, 256)
        self.assertEqual(t.p99(x)[0], 3041)
        p, o = t.flags(x, np.array([1.0]), [3041.0, 1.0])
        self.assertEqual(p.sum(), 30)
        self.assertFalse(o.any())

    def test_source(self):
        x = np.ones((6, 12, 256))
        score = np.ones(6)
        row = t.cut("mock", "R0", x, score, list(range(6)), None)
        self.assertEqual(row["equal_patch_count"], 18432)
        self.assertEqual(row["object_sources"], list(range(6)))
        with self.assertRaises(ValueError):
            t.cut("mock", "R1", x, score, list(range(6)), [1.0, 2.0])

    def test_transitions(self):
        self.assertEqual(
            t.changes(np.array([True, False, True]), np.array([False, True, True])),
            (1, 1),
        )

    def test_lamp(self):
        d = np.zeros((1, 12, 256))
        f = {"diagnostics": np.zeros((*d.shape, 38))}
        self.assertEqual(t.lamp_checks(f, d)["max_error"], 0)
        f["diagnostics"][0, 0, 0, 28] = -1
        with self.assertRaises(ValueError):
            t.lamp_checks(f, d)
        self.assertEqual(t.lamp_checks({}, d)["lamps"], "BLOCKED_MISSING")

    def test_pairing(self):
        m = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
        w = np.tile([[2, 0], [0, 2]], (5000, 1))
        guard = Mock()
        with patch.object(t, "weights", return_value=(w, "mock")):
            a, _ = t.draws("mock", m, guard)
        self.assertEqual(guard.check.call_count, 40)
        r = t.interval(a[:, 0] - a[:, 1])
        self.assertEqual((r["lower"], r["upper"], r["point"]), (-1, 1, 0))

    def test_budget(self):
        with patch.object(t, "OUT", t.R), patch.object(t.shutil, "disk_usage") as disk:
            disk.return_value.free = 1
            with self.assertRaisesRegex(ValueError, "RESOURCE"):
                t.Guard().check()
