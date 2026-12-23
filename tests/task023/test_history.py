"""Public archive verification and manifest tamper rejection."""
import tempfile
import shutil
import unittest
from pathlib import Path
from tools.task023.audit_history import ARCH, verify, check_hashes, close

class HistoryTests(unittest.TestCase):
    def test_numeric(self):
        close(.1+.2,.3)
        with self.assertRaises(ValueError): close(.1,.2)
    def test_archive(self):
        r=verify()
        self.assertEqual(r["status"],"PASS")
        self.assertEqual(r["new_test_attempts"],0)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"archive"
            shutil.copytree(ARCH,p)
            with (p/"cohort.csv").open("a") as f:f.write("tampered\n")
            with self.assertRaises(ValueError):check_hashes(p)
    def test_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"archive"
            shutil.copytree(ARCH,p)
            (p/"coverage.csv").unlink()
            with self.assertRaises(ValueError):check_hashes(p)

if __name__=="__main__":unittest.main()
