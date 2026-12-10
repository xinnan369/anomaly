import io
from pathlib import Path
import struct
import tempfile
import unittest

from tools.attribution.vicr_inventory import (
    header,
    LIGHTS,
    VIEWS,
    ordered_groups,
    search_candidates,
)


class VicrInventoryTest(unittest.TestCase):
    def test_header_does_not_read_tensor_payload(self):
        body = b"{'descr': '<f2', 'fortran_order': False, 'shape': (3, 3, 256, 768)}\n"
        buf = io.BytesIO(
            b"\x93NUMPY"
            + bytes([1, 0])
            + struct.pack("<H", len(body))
            + body
            + b"unread"
        )
        hdr, offset = header(buf)
        self.assertEqual((hdr["shape"], offset), ((3, 3, 256, 768), len(body) + 10))
        self.assertEqual(buf.read(), b"unread")

    def test_bounded_metadata(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            header(io.BytesIO(b"\x93NUMPY" + bytes([1, 0]) + struct.pack("<H", 4097)))

    def test_requires_12_complete_ordered_light_groups(self):
        rows = [
            dict(
                img_path=f"Toy/Good/example/A{view}_I{lamp}.png",
                view=view,
                illumination=lamp,
                object_name="example",
                object_anomaly=0,
            )
            for view in VIEWS
            for lamp in LIGHTS
        ]
        ids, order = ordered_groups(reversed(rows), "Toy")
        self.assertEqual(len(ids), 1)
        self.assertEqual(order, [r["img_path"] for r in rows])
        with self.assertRaisesRegex(ValueError, "incomplete lamp"):
            ordered_groups(rows[:-1], "Toy")
        with self.assertRaisesRegex(ValueError, "duplicate lamp"):
            ordered_groups(rows + [rows[0]], "Toy")

    def test_search_is_bounded_to_immediate_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x" / "PIAD_hidden").mkdir(parents=True)
            (root / "Eye-Candies-v1").mkdir()
            scopes, results = search_candidates(
                [("known", root), ("absent", root / "missing")]
            )
            self.assertEqual(
                results, {"eyecandies": ["known/Eye-Candies-v1"], "piad": []}
            )
            self.assertEqual(scopes["absent"], "ABSENT")
