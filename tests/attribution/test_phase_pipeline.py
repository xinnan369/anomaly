"""Exercise the executable task pipeline with strictly virtual archives."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tools.attribution import phase_run as r

class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="task019-fixtures-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"virtual-run"
        self.root.mkdir()
        self.fixture=self.root/"fixture.txt"
        self.fixture.write_text("frozen virtual fixture\n")
        r.write(self.root/"virtual-config.json",dict(head="virtual-only",bindings={"fixture.txt":r.digest(self.fixture,True)}))

    def check_block(self, code, stage, run=r.run, **kw):
        with self.assertRaisesRegex(r.Block, code):
            run(stage,None,None,self.root,True,**kw)

    def test_faults_before_private_assets(self):
        self.check_block("BLOCKED_ASSET","test")
        self.fixture.write_text("corrupt")
        self.check_block("BLOCKED_ASSET","fit")
        self.fixture.write_text("frozen virtual fixture\n")
        def broken(c,j,n):
            z=r.virtual_lights(c,j,n)
            z[0]=np.full(z[0].shape,np.nan,dtype="f")
            # Shape/dtype checking on align raises before any asset adapter.
            return z
        with self.assertRaises(ValueError):
            r.run("fit",None,None,self.root,True,virtual_payload=broken)
        self.assertTrue((self.root/"fit"/"exit.json").is_file())
        self.assertEqual(r.read(self.root/"fit"/"exit.json")["exit"],1)
        self.check_block("BLOCKED_CONFLICT","fit")
        self.check_block("BLOCKED_ASSET","calibration")
        self.assertFalse((self.root/"test").exists())

    def test_full_fixture(self):
        for stage in r.STAGES[:-1]:
            self.assertEqual(r.run(stage,None,None,self.root,True),"PASS",stage)
        self.assertEqual(r.run("test",None,None,self.root,True),"INCONCLUSIVE")
        decision=r.read(self.root/"test-decision.json")
        self.assertIsNone(decision["main"]["ER"]["adjusted"][1])
        self.assertEqual(len(r.rows(self.root/"test-population.csv")),10)
        for c in r.CLASSES:
            d=r.read(self.root/"test"/c/"prediction-seal.json")
            self.assertEqual(len(d["predictions"]),10)
            self.assertEqual(len(d["selected"]),12)
            self.assertTrue(all(len(v["C20"])==20 for v in d["selected"].values()))
        self.check_block("BLOCKED_CONFLICT","test")
        from tools.attribution.phase_audit import audit
        self.assertEqual(audit(self.root)["seals"]["test"],"INCONCLUSIVE")
        diagnostics=r.read(self.root/"test-diagnostic.json")
        self.assertEqual(len(diagnostics["rows"]),20)
        self.assertEqual(len(diagnostics["predictions"]),10)
        self.assertTrue(all("0-3" in x["lamp_groups"]["C20"] for x in diagnostics["rows"]))

if __name__ == "__main__":
    unittest.main()
