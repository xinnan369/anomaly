"""Pipeline seal regression; synthetic-only fixtures, never user data."""
import tempfile, unittest
from pathlib import Path
import numpy as np
from tools.task025c import run

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.w=Path(self.tmp.name)/"job"
        self.w.mkdir();(self.w/"predictions").mkdir();(self.w/"fit_cache").mkdir()
        self.ident="1"*24
        self.rows=[dict(category="gear",object_id=self.ident,view=0)]
        for role,rows in (("fit",[]),("cal",[]),("test",self.rows)):
            run.dump(self.w/f"manifest_{role}.json",rows)
        run.dump(self.w/"code.json",dict(commit="SYNTHETIC_ONLY",files=run.code_manifest()))
        run.dump(self.w/"fit_cache"/"frozen.json",dict(state="SYNTHETIC_ONLY"))
        self.p=self.w/"predictions"/(self.ident+".npz")
        self.fixture={f"{L}-{g}-{m}":np.zeros((8,) if m=="diag" else (23,23),dtype=np.float32)
                      for L,n in run.GROUPS.items() for g in range(n) for m in (*run.METHODS,"diag")}
        self.write_prediction()
    def tearDown(self):self.tmp.cleanup()
    def write_prediction(self):
        run.arrayfile(self.p,self.fixture)
        run.dump(self.p.with_suffix(".json"),dict(sha256=run.sha(self.p),fit=run.sha(self.w/"fit_cache"/"frozen.json")))
    def test_detect_tamper(self):
        run.seal(self.w,self.rows,True)
        self.fixture["6-0-C"][0,0]=1
        self.write_prediction()
        with self.assertRaises(ValueError):run.verify_seal(self.w)
    def test_missing_group(self):
        self.fixture.pop("12-0-R");self.write_prediction()
        with self.assertRaises(ValueError):run.seal(self.w,self.rows,True)
    def test_seal_replay(self):
        s=run.seal(self.w,self.rows,True)
        self.assertEqual(s,run.verify_seal(self.w))
    def test_r4_replay_receipt_tampering_blocks_full_seal_verification(self):
        # Artificial full-shape arrays; uses the real-path receipt checks but no real inputs or outputs.
        run.dump(self.w/"custody_receipt.json",{"synthetic-fixture":"custody"})
        run.dump(self.w/"replay_receipt.json",{"synthetic-fixture":"replay"})
        run.dump(self.w/"fit_cache"/"frozen.json",dict(custody_sha256=run.sha(self.w/"custody_receipt.json"),
                                                       replay_sha256=run.sha(self.w/"replay_receipt.json")))
        self.fixture={k:(v if k.endswith("-diag") else np.zeros((224,224),dtype=np.float32))
                      for k,v in self.fixture.items()}
        self.write_prediction();run.seal(self.w,self.rows,False)
        self.assertEqual(run.verify_seal(self.w)["replay_sha256"],run.sha(self.w/"replay_receipt.json"))
        run.dump(self.w/"replay_receipt.json",{"synthetic-fixture":"changed"})
        with self.assertRaisesRegex(ValueError,"cohort replay seal mismatch"):run.verify_seal(self.w)

    def test_changed_manifest(self):
        run.seal(self.w,self.rows,True)
        run.dump(self.w/"manifest_cal.json",[dict(unexpected=True)])
        with self.assertRaises(ValueError):run.verify_seal(self.w)
    def test_exact_failed_shape(self):
        self.fixture["4-0-Full"]=np.zeros((24,24),np.float32);self.write_prediction()
        with self.assertRaises(ValueError):run.seal(self.w,self.rows,True)

if __name__=="__main__":unittest.main()

