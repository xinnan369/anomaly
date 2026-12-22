"""Root-specific tests: no undeclared bytes, JSON validation, source identity."""
import unittest
from unittest.mock import patch
from tools.attribution import pairing020 as p


class ReadBoundary(unittest.TestCase):
    def test_scope(self):
        manifest = {key: p.meta(b"fixed") for key in p.allowed()}
        src = p.Source(manifest)
        with patch.object(p, "blob", return_value=b"fixed") as git:
            for imposter in ("/tmp/camera.png", "../anything", p.E3 + "Bird-private-hashes.json",
                             p.E3 + "access.json", p.NORMAL + "calibration/replay.json"):
                with self.assertRaises(ValueError):
                    src.bytes(imposter)
            git.assert_not_called()
            name = p.E3 + "points.csv"
            self.assertEqual(src.bytes(name), b"fixed")
            self.assertEqual(src.bytes(name), b"fixed")
            git.assert_called_once_with(name)
            self.assertEqual(src.used, {name: manifest[name]})

    def test_blob_drift(self):
        manifest = {key: p.meta(b"fixed") for key in p.allowed()}
        with patch.object(p, "blob", return_value=b"wrong"), self.assertRaisesRegex(ValueError, "checksum"):
            p.Source(manifest).bytes(p.E3 + "points.csv")

    def test_manifest_extra_missing(self):
        with self.assertRaisesRegex(ValueError, "allowlist"):
            p.Source({"unknown": {}})

    def test_json_duplicate_and_nonfinite(self):
        for s in (b'{"a":0,"a":1}', b'{"a": NaN}', b'{"a": Infinity}'):
            with self.assertRaises(ValueError):
                p.parse(s)


if __name__ == "__main__":
    unittest.main()
