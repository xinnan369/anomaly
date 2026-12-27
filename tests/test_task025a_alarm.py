"""Small oracle checks: no empirical test assets are used."""
import sys, unittest, subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]/"tools"/"task025a"
sys.path.insert(0,str(HERE))
from core import view_scores, object_scores, regions, tied_curve, paired_weights, at95_draw, calibrate, interval, rates

class Tests(unittest.TestCase):
 def test_empty_strict(self):
    a=np.ones((7,7),np.float32); s,p=view_scores(a,1.)
    np.testing.assert_equal(s,[1,1,0,0]);self.assertFalse(p.any())
    for t in [0,-1,float("nan")]:
        with self.assertRaises(ValueError):view_scores(a,t)
 def test_finite(self):
    a=np.ones((7,7));a[0,0]=np.nan
    with self.assertRaises(ValueError):view_scores(a,1)
 def test_area_and_mass_different_components(self):
    a=np.ones((10,10),np.float32);a[0,0]=a[1,1]=2;a[9,9]=4
    s,_=view_scores(a,1);np.testing.assert_allclose(s,[4,1+5/49,2,3])
 def test_top49_exactly(self):
    a=np.arange(64).reshape(8,8).astype("f4")
    self.assertAlmostEqual(view_scores(a,10)[0][1],np.arange(15,64).mean()/10)
 def test_cross_view(self):
    a=np.ones((2,8,8),np.float32);a[0,0,0]=2
    label=np.zeros((8,8),bool);label[0,0]=True;no=np.zeros_like(label)
    # Hot on wrong view is an object alarm but never a hit in the other view.
    s,_,hits=object_scores(a,1,{"N":[regions(no),regions(label)]})
    self.assertGreater(s[0],1);self.assertEqual(hits["N"],0)
    a[1,0,0]=1.1;self.assertEqual(object_scores(a,1,{"N":[regions(no),regions(label)]})[2]["N"],1)
 def test_tiny_196_and_empty(self):
    a=np.zeros((20,20),bool);a[:14,:14]=True;a[19,19]=True
    n,t=regions(a);self.assertEqual((n,len(t)),(2,1));self.assertEqual(regions(np.zeros_like(a)),(0,()))
 def test_ties_zero_all(self):
    y=[1,0,1,0];x=[2,2,0,0];auc,ap,pt=tied_curve(x,y)
    self.assertEqual((auc,ap),(.5,.5));self.assertEqual(pt["R95"],(0,2,2,0,0,True));self.assertTrue(np.isinf(pt["F01"][0]))
 def test_cap_resolution(self):
    y=np.r_[1,0,1,np.zeros(19,int)];x=np.r_[3,2,1,np.zeros(19)]
    auc,ap,pt=tied_curve(x,y);self.assertEqual((pt["F05"][1],pt["F05"][2]),(2,1));self.assertEqual((pt["F01"][1],pt["F01"][2]),(1,0))
    self.assertAlmostEqual(auc,(1+19/20)/2);self.assertAlmostEqual(ap,(1+2/3)/2)
 def test_paired_resample_refits_against_expansion(self):
    y=np.array([1,0,1,0,1,0]);x=np.array([1.,3.,2.,0.,3.,0.])
    w=paired_weights(y,np.random.default_rng(420250),40)
    np.testing.assert_equal(w[:,y==0].sum(1),3);np.testing.assert_equal(w[:,y==1].sum(1),3)
    actual=at95_draw(x,y,w)
    for wi,pi in zip(w,actual):
        ix=np.repeat(np.arange(len(x)),wi); _,_,p=tied_curve(x[ix],y[ix])
        np.testing.assert_equal(pi,x>=p["R95"][0])
 def test_calibration_strict_and_disjoint(self):
    x=np.tile(np.arange(60,dtype=float)[:,None],(1,4));x[58,1]=57
    t=calibrate(x,list(range(60)),[120]);np.testing.assert_equal(t,[57]*4)
    np.testing.assert_equal((x>t).sum(0),[2,1,2,2])
    with self.assertRaises(ValueError):calibrate(x,list(range(60)),[59])
 def test_zero_denominator(self):
    y=np.array([0,1]);p=np.array([[1,1]],bool);w=np.ones((1,2),int);zz=np.zeros(2,int)
    v=rates(y,p,w,zz,zz,zz);self.assertTrue(np.isnan(v["tiny_only"][0]));self.assertEqual(interval([np.nan]),(None,None,1))
 def test_real_cli_entry(self):
    p=subprocess.run([sys.executable,str(HERE/"run.py"),"--help"],capture_output=True,text=True,check=True)
    for k in ("calibration","extract","summarize"):self.assertIn(k,p.stdout)

if __name__=="__main__":unittest.main()
