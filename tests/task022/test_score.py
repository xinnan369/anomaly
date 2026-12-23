import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from tools.task022 import statistics as s,score,io,normal,design as d
class Statistics(unittest.TestCase):
    def test_ties_and_repeated_whole_items(self):
        z=np.array([[[1,2],[2,0]],[[2,2],[0,1]],[[2,2],[2,2]]],np.float32)
        m=np.array([[[0,0],[0,0]],[[1,0],[0,1]],[[1,1],[0,0]]],bool)
        w=np.array([[1,1,1],[1,2,0],[1,0,2]])
        got=s.ap(z,m,w)
        for v,n in zip(got,w):
            self.assertAlmostEqual(v,s.direct_ap(np.repeat(z,n,axis=0),np.repeat(m,n,axis=0)),places=14)
    def test_large_key_boundary(self):
        r=np.random.default_rng(50); z=r.random((4,40,40),dtype=np.float32);m=r.random(z.shape)<.5
        ww=np.array([[1,1,1,1],[2,0,0,2],[1,3,0,0]])
        expected=[s.direct_ap(np.repeat(z,v,axis=0),np.repeat(m,v,axis=0)) for v in ww]
        np.testing.assert_allclose(s.ap(z,m,ww),expected,atol=1e-14)
    def test_whole_object_bootstrap_and_streams(self):
        y=np.array([1,0,1,0]);w=s.bootstrap(d.CLASSES[1],y)
        self.assertEqual(w.shape,(10001,4));self.assertTrue((w[:,y==0].sum(1)==2).all() and (w[:,y==1].sum(1)==2).all())
        np.testing.assert_array_equal(w,s.bootstrap(d.CLASSES[1],y))
        self.assertFalse(np.array_equal(w,s.bootstrap(d.CLASSES[0],y)))
    def test_empty_undefined(self):
        z=np.zeros((2,4,4),np.float32);m=z.astype(bool);w=np.ones((2,2))
        self.assertTrue(np.isnan(s.ap(z,m,w)).all());self.assertIsNone(s.near(z,m)[0]["fpr"])
        self.assertIsNone(s.describe(np.array([1.,np.nan]))["ordinary95"])
        self.assertTrue(np.isnan(s.ratios(np.array([1.]),np.array([0.]))[0]))
    def test_threshold_strict_recall_grouped(self):
        z=np.ones((2,8,8),np.float32); m=np.zeros(z.shape,bool);m[1,2,2]=m[1,3,3]=True
        a=s.background(z,m,np.array([0,1]),1.)
        self.assertEqual((a["tp"],a["fp"],a["regions"],a["tiny_regions"]),(0,0,1,1))
        self.assertEqual(a["background"]["normal"]["background"],64);self.assertEqual(a["background"]["abnormal"]["background"],62)
        allrows=s.near(z,m);self.assertTrue(all(r["actual_recall"]==1 and r["fpr"]==1 for r in allrows))
    def test_higher_quantiles(self):
        self.assertEqual(normal.p99(np.arange(100)),99);self.assertEqual(normal.risk(np.arange(50)),47)
    def test_tiny_strict196(self):
        z=np.ones((2,20,20),np.float32);m=np.zeros(z.shape,bool);m[1,:14,:14]=1
        self.assertEqual(s.background(z,m,np.array([0,1]),0)["tiny_regions"],0)
    def test_main_gates_units_and_leave_one(self):
        v=np.ones(101); rows={c:{m:v*.3 for m in d.METHODS} for c in d.CLASSES}
        for c,b in rows.items():
            b["C12"]=v*.304;b["B24"]=v*.305
            for k in ("mse_C12","mse_R12","mse_B12","expected_C","expected_R"):b[k]=v
        ans=s.summary(rows)["contrasts_pp"]
        self.assertAlmostEqual(ans["C12-B12"]["point"],.4)
        self.assertEqual(ans["C12-B12"]["gate"],"PASS");self.assertEqual(ans["C12-B24"]["gate"],"PASS")
        with self.assertRaises(ValueError):s.summary(dict(list(rows.items())[:-1]))
    def test_quantile_levels(self):
        x=np.r_[7,np.arange(101)]
        self.assertEqual(s.describe(x)["ordinary95"],[2.5,97.5])
        self.assertEqual(s.describe(x)["adjusted97_5"],[1.25,98.75])
    def test_official_format_and_vanishing_mask(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);dst=root/d.CLASSES[0]/"test_public"/"data";dst.mkdir(parents=True)
            a=np.zeros((512,512),np.uint8);a[0,0]=255;a[100:120,100:120]=255
            for name in ("bumps","dents","colors","normals"):Image.fromarray(a if name=="bumps" else a*0).save(dst/f"007_{name}_mask.png")
            Image.fromarray(a).save(dst/"007_mask.png");(dst/"007_metadata.yaml").write_text("anomalous: true\n")
            y,m,k=score.label(root,d.CLASSES[0],"007",[512,512])
            self.assertEqual((y,k["raw_regions"],k["vanished"]),(1,2,1))
            self.assertTrue(m.any())
            Image.fromarray(a*0).save(dst/"007_mask.png")
            with self.assertRaisesRegex(ValueError,"mask union"):score.label(root,d.CLASSES[0],"007",[512,512])
    def test_unscored_wrong_label(self):
        z=np.zeros((2,3,3),np.float32);m=z.astype(bool);m[0,0,0]=1
        with self.assertRaises(ValueError):s.metrics(z,m,np.array([0,1]),1,np.ones((1,2)))
    def test_aupro_missing_does_not_invent(self):
        z=np.zeros((2,3,3),np.float32);m=z.astype(bool);m[1,0,0]=1
        def unavailable(*a):raise RuntimeError("no pinned engine")
        out,_=s.metrics(z,m,np.array([0,1]),0,np.ones((1,2)),unavailable)
        self.assertEqual(out["aupro"]["status"],"BLOCKED_METRIC");self.assertAlmostEqual(out["ap_fraction"],1/18)
