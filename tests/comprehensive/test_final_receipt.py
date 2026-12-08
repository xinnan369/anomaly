import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.comprehensive.final_receipt import identity_rows


class FinalReceiptTest(unittest.TestCase):
    def test_view_identity_retains_duplicate_names_and_mask_content(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            columns = {
                "names": ["003_01", "003_01", "003_01"],
                "cls_names": ["Bird", "Bird", "Bird"],
                "anomalys": [0, 0, 1],
                "masks": [[[0, 0]], [[0, 0]], [[1, 0]]],
            }
            for key, value in columns.items():
                np.save(output / f"view_instance_{key}.npy", value)
            expected = identity_rows(output, "view")
            self.assertEqual(expected.total(), 3)
            self.assertEqual(len(expected), 2)
            order = [2, 0, 1]
            for key, value in columns.items():
                np.save(output / f"view_instance_{key}.npy", np.asarray(value)[order])
            self.assertEqual(identity_rows(output, "view"), expected)
            changed = np.asarray(columns["masks"])[order]
            changed[0, 0, 0] = 0
            np.save(output / "view_instance_masks.npy", changed)
            self.assertNotEqual(identity_rows(output, "view"), expected)
