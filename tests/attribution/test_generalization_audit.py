import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.attribution.generalization_inventory import canonical, confirm_duplicates
from tools.attribution.generalization_masks import compare
from vicad_syn.data.manifest import Group


class GeneralizationAuditTest(unittest.TestCase):
    def test_shared_release_identity_cannot_cross_split(self):
        record = Group("duplicate", "000", ())
        with self.assertRaisesRegex(ValueError, "same release object"):
            canonical({"train": [record], "test": [record]})

    def test_duplicate_filter_confirms_full_bytes_in_multiple_categories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, content in (
                ("a.png", b"abc"),
                ("b.png", b"abc"),
                ("c.png", b"abd"),
            ):
                (root / name).write_bytes(content)
            fingerprint = ("sample", 3, "sample_sha256")
            data = {
                "A": {"a.png": fingerprint},
                "B": {"b.png": fingerprint, "c.png": fingerprint},
            }
            pairs = confirm_duplicates(data, dict.fromkeys(data, root))
            self.assertEqual(pairs, [[("A", "a.png"), ("B", "b.png")]])
            self.assertEqual(data["B"]["c.png"][2], "full_rgb_sha256")

    def test_mask_identity_supports_reused_names_and_unordered_fusion(self):
        rows = [
            dict(
                cls_name="Tool",
                object_name="01",
                object_anomaly=i,
                image_anomaly=i,
                view="000",
                illumination="01",
            )
            for i in range(2)
        ]
        blank = np.zeros((224, 224), dtype=bool)
        positive = blank.copy()
        positive[0, 0] = True
        raw = {
            "cls_names": ["Tool"] * 2,
            "obj_names": ["01"] * 2,
            "object_anomalys": [0, 1],
            "view_list": ["000"] * 2,
            "illumination_list": ["01"] * 2,
            "image_anomalys": [0, 1],
            "imgs_masks": np.stack([blank, positive])[:, None],
        }
        fused = {
            "cls_names": ["Tool"] * 2,
            "names": ["01_000"] * 2,
            "anomalys": [1, 0],
            "masks": [positive, blank],
        }

        def mask(row):
            return positive if row["image_anomaly"] else blank

        verified = compare(rows, raw, fused, mask)
        self.assertEqual(
            (verified["raw_mask_mismatches"], verified["fused_missing"]), (0, 0)
        )
        fused["masks"] = [blank, blank]
        self.assertEqual(compare(rows, raw, fused, mask)["fused_missing"], 1)

    def test_two_light_top2_equals_mean(self):
        lamps = np.array([[1.0, 0.0, -5.0], [3.0, 0.0, 1.0]])
        np.testing.assert_array_equal(
            np.sort(lamps, axis=0)[-2:].mean(axis=0), lamps.mean(axis=0)
        )
