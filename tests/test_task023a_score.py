"""Pure synthetic regressions for the new paired entry; never open production evidence."""
import unittest,numpy as np
from PIL import Image
from scipy.ndimage import label
from pathlib import Path
import sys,hashlib
# In the isolated entry /program and cwd=verified pristine source, never an original CLI.
from tools.task023 import scoring as s,score as old
from metrics import area_identity,mask_differences,paired_summary,delta_row,integer_labels

def naive(x,b):
    ss=x.ravel(); yy=b.ravel().astype(bool); n=int(yy.sum())
    if not n:return np.nan
    return sum(int(((ss==k)&yy).sum())*(((ss>=k)&yy).sum()/int((ss>=k).sum())) for k in np.unique(ss[yy]))/n

class TestScore(unittest.TestCase):
    def test_tie_ap(self):
        x=np.asarray([[[[.3,.3,.1],[.1,.2,.7]]],[[[.9,.7,.3],[.1,.2,.3]]]],dtype=np.float32)
        y=np.asarray([0,1]);m=np.zeros_like(x,dtype=bool);m[-1,0,0,1]=m[-1,0,1,2]=True
        ix=np.array([[1,1],[1,2],[2,1],[0,1],[1,0]],dtype=int)
        a,rr,near=s.evaluate_method(x,m,y,.3,ix)
        for i,counts in enumerate(ix):
            ids=np.repeat(np.arange(2),counts);np.testing.assert_allclose(a[i],naive(x[ids],m[ids]),atol=1e-13,equal_nan=True)
        self.assertEqual(rr["tp"],1);self.assertEqual(rr["positive"],2);self.assertEqual(len(near),6)
        self.assertGreater(near[-1]["actual_recall"],.8)
        emp=np.zeros_like(m);self.assertTrue(np.isnan(s.ap_draws(*s.ap_tables(x,emp)[1:],ix)).all())
    def test_fixed_area_not_aggregate(self):
        x=np.array([[[1.,0.]],[[0.,0.]]]);p=x[::-1].copy()
        t=area_identity(x,p,.5,.5);self.assertEqual(t["A_alarm_pixels"],t["P_alarm_pixels"]);self.assertEqual(t["matches"],0)
        self.assertEqual(area_identity(x,x,.5,.5)["matches"],2)
    def test_interpolation_and_boolean_or(self):
        raw=np.zeros((1024,1024),np.uint8);raw[0:10,0:10]=1;raw[13,13]=133;raw[400:420,400:420]=254
        im=Image.fromarray(np.uint8(raw>0)*255)
        a=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR))==255
        b=np.asarray(im.resize((224,224),Image.Resampling.NEAREST))!=0
        self.assertTrue(a.any() and b.any());self.assertTrue((a!=b).any())
        self.assertTrue(np.array_equal(np.logical_or.reduce([a]*10),a))
        aa=np.stack([a,np.zeros_like(a)])[None];bb=np.stack([b,b])[None];r=mask_differences(aa,bb)
        self.assertEqual(r["empty_H_nonempty_N"],1);self.assertEqual(r["union"]-r["intersection"],r["symmetric_difference"])
    def test_cc_empty_boundary_tiny(self):
        m=np.zeros((2,2,32,32),bool);m[1,0,0,0]=m[1,0,1,1]=True;m[1,1,:14,:14]=True
        p=s.population(m,np.array([0,1]));self.assertEqual((p["positive"],p["regions"],p["tiny"],p["empty_views"]),(198,2,1,2))
        with self.assertRaises(ValueError):s.population(m,np.array([1,0]))
    def test_draws_did(self):
        y=np.array([0,0,1,1,1]);rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(420232).spawn(10)[0]))
        w=s.paired_weights(y,rng);self.assertEqual(w.shape,(10001,5));self.assertTrue((w[0]==1).all())
        self.assertTrue((w[:,:2].sum(1)==2).all() and (w[:,2:].sum(1)==3).all())
        z=np.linspace(.1,.2,10001);dm={k:{'x':{m:z.copy() for m in s.METHODS},'y':{m:z.copy() for m in s.METHODS}} for k in ('H','N')}
        dm['N']['x']['C20']+=.04;dm['H']['x']['C20']+=.02
        d=paired_summary(dm)['difference_in_differences']['(C20-B)N-(C20-B)H'];self.assertAlmostEqual(d["point_pp"],1.0)
        self.assertAlmostEqual(d["adjusted97_5"][0],1.0);self.assertAlmostEqual(d["adjusted97_5"][1],1.0)
        self.assertEqual(d["leave_one_pp"]["x"],0)
        self.assertEqual(paired_summary({"H":dm["H"]})["difference_in_differences"]["status"],"NA_ONLY_ONE_TEN_CLASS_MASK_VERIFIED")
    def test_manifest_order_and_pack(self):
        from actor import contract
        def sha(s):return hashlib.sha256(s.encode()).hexdigest()
        c={"hashes":{"index":"1"*64,"freeze":"2"*64},"historical":{},"nearest":{}};ix={"classes":{}}
        yy={"schema":"task023a-labels-v1","prediction_index_sha256":"1"*64,"freeze_sha256":"2"*64,"available":["H","N"],"classes":{},"masks":{"H":{},"N":{}}}
        for cat in s.CLASSES:
            n=old.class_shape(cat)[0];ids=[sha(f'{cat}:{i}') for i in range(n)]
            ix["classes"][cat]={"ids":ids};yy["classes"][cat]={"ids":ids.copy(),"labels":[0]*20+[1]*(n-20)}
            for z in ["H","N"]:
                val=sha(z+cat);c["historical" if z=="H" else "nearest"][cat]={"mask_sha256":val,"npy_file_sha256":val}
                yy["masks"][z][cat]={"path":z+"/"+cat+".npy","sha256":val,"raw_sha256":val}
        self.assertTrue(contract(yy,ix,["H","N"],c))
        yy["classes"]["Tube"]["ids"].reverse()
        with self.assertRaisesRegex(ValueError,"order"):contract(yy,ix,["H","N"],c)
        self.assertFalse(integer_labels([0,True]));self.assertFalse(integer_labels([0,1.0]))

def actual_entry():
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestScore))
    if not r.wasSuccessful():raise RuntimeError("pure synthetic regression")
if __name__=="__main__":unittest.main()
