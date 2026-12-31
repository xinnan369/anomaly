"""Synthetic tests for the TASK-025C aggregate-only evaluation."""
import unittest
import numpy as np
from tools.task025c import score, verify_score


def brute_ap(x,m,w):
    x=np.repeat(x,w,axis=0).ravel()
    y=np.repeat(m,w,axis=0).ravel()
    if not y.any():
        return np.nan
    ans=0.; old=0
    for k in sorted(set(x.tolist()),reverse=True):
        q=x>=k;tp=int(y[q].sum());fp=int(q.sum())-tp
        ans+=(tp-old)/int(y.sum())*tp/(tp+fp)
        old=tp
    return ans


def fixture():
    rng=np.random.default_rng(4)
    cohort={};cuts={}
    for c in score.CLASSES:
        masks=np.zeros((6,12,12),bool)
        masks[3,3:5,4:6]=True
        masks[4,6:9,6:9]=True
        # Deliberately preserve abnormal item with empty resized mask.
        y=np.array([0,0,0,1,1,1])
        pp={};cc={}
        for L,n in score.GROUPS.items():
            pp[L]={};cc[L]={}
            for g in range(n):
                a=rng.integers(0,4,size=masks.shape).astype(np.float32)
                b=rng.integers(0,4,size=masks.shape).astype(np.float32)
                r=rng.integers(0,4,size=masks.shape).astype(np.float32)
                full=r.copy();full[masks]=6.
                p=np.empty_like(a)
                for i in range(len(a)):
                    p[i].ravel()[np.lexsort((a[i].ravel(),b[i].ravel()))]=np.sort(a[i].ravel())
                pp[L][g]=dict(A=a,B=b,R=r,C=full,Full=full,P=p)
                cc[L][g]={k:2.0 for k in score.METHODS}
        cohort[c]=dict(labels=y,masks=masks,predictions=pp);cuts[c]=cc
    return cohort,cuts


class TestScoring(unittest.TestCase):
    def test_ties_and_weighted_ap(self):
        x=np.array([[[.1,.3,.5,.3]],[[.5,.1,.3,.3]],[[.5,.5,.5,.5]]])
        m=np.array([[[0,0,0,0]],[[1,0,1,0]],[[0,0,0,0]]],bool)
        w=np.array([[1,1,1],[2,2,0],[5,0,1],[0,3,0]])
        actual=score.ap_draws(*score.ap_tables(x,m),w)
        check=np.array([brute_ap(x,m,a) for a in w])
        np.testing.assert_allclose(actual,check,equal_nan=True,rtol=0,atol=1e-14)
        np.testing.assert_allclose(verify_score.one_arm(x,m,w),check,equal_nan=True,rtol=0,atol=1e-14)

    def test_weights_strata(self):
        y=np.repeat([0,1],5)
        w=score.stratified_weights(y,np.random.Generator(np.random.PCG64(420253)),10000)
        np.testing.assert_array_equal(w[0],np.ones(10))
        np.testing.assert_array_equal(w[:,y==0].sum(1),np.full(len(w),5))
        np.testing.assert_array_equal(w[:,y==1].sum(1),np.full(len(w),5))

    def test_full_two_class_9_group_synthetic(self):
        cohort,cuts=fixture()
        a=score.evaluate(cohort,cuts,synthetic=True,draws=10000)
        self.assertEqual(a["status"],"SYNTHETIC_ONLY")
        self.assertEqual(len(a["rows"]),108)
        self.assertEqual(len(a["macro_mechanism"]),9)
        self.assertEqual(len(a["direction_ranges"]),24)
        self.assertEqual(len(a["object_D3_minus_D0_primary_group_paired_descriptive"]),18)
        self.assertEqual(a["population"]["gear"]["empty_abnormal_items"],1)
        self.assertEqual(a["population"]["gear"]["tiny_only_items"],2)
        self.assertEqual(a["primary"]["contrasts"]["C-Full"]["verdict"],"INCONCLUSIVE_UNDEFINED")
        self.assertEqual(a["primary"]["contrasts"]["C-Full"]["point_pp"],0.)
        self.assertGreater(a["primary"]["contrasts"]["C-Full"]["undefined"],0)
        result=verify_score.verify_primary(cohort,a["primary"],draws=10000)
        self.assertEqual(result["status"],"PASS")
        # Unchanged scores must not accidentally claim ratio=0 if 0/0.
        for z in a["macro_mechanism"]:
            self.assertEqual(z["equal_class_MSE"]["C"]["all"],0.)
        import json
        json.dumps(a,allow_nan=False)
        with self.assertRaises(ValueError):
            score.evaluate(cohort,cuts,synthetic=False)
        
    def test_aupro_known_curve(self):
        m=np.zeros((2,8,8),bool);m[1,2:4,2:4]=True
        p=m.astype(float)
        out=score.aupro(p,m)
        self.assertAlmostEqual(out["AUPRO30"],1.,places=12)
        self.assertAlmostEqual(out["AUPRO05"],1.,places=12)
        out=score.aupro(np.ones_like(p),m)
        self.assertAlmostEqual(out["AUPRO30"],.15,places=12)
        self.assertAlmostEqual(out["AUPRO05"],.025,places=12)
        self.assertIsNone(score.aupro(p,np.zeros_like(m))["AUPRO30"])
        # Independent explicit thresholds, tied levels and region weights.
        p=np.random.default_rng(6).integers(0,6,size=m.shape).astype(float)
        m[1,6,6]=True # second disconnected tiny region
        from scipy.ndimage import label
        labs,n=label(m[1],structure=np.ones((3,3)))
        fp=[0.]
        pro=[0.]
        for key in sorted(set(p.ravel()),reverse=True):
            hit=p>=key
            fp.append(float(hit[~m].mean()))
            pro.append(float(np.mean([hit[1][labs==i].mean() for i in range(1,n+1)])))
        for cap,k in ((.3,"AUPRO30"),(.05,"AUPRO05")):
            z=0.
            for x0,x1,y0,y1 in zip(fp[:-1],fp[1:],pro[:-1],pro[1:]):
                if x1==x0 or x0>=cap:continue
                xx=min(x1,cap); yy=y0+(y1-y0)*(xx-x0)/(x1-x0)
                z+=(xx-x0)*(y0+yy)/2
            self.assertAlmostEqual(score.aupro(p,m)[k],z/cap,places=12)

    def test_d3_zero_tie_and_no_fractional_fps(self):
        y=np.array([0]*19+[1]*19)
        auc,ap,pts=score.tied_curve(np.zeros(38),y)
        self.assertEqual((auc,ap),(.5,.5))
        self.assertTrue(pts["R95"]["all_selected_zero_tie"])
        self.assertEqual(pts["R95"]["fp"],19)
        for k in ("F05","F01"):
            self.assertEqual(pts[k]["fp"],0)
            self.assertTrue(pts[k]["not_selected_endpoint"])
        a=np.ones((8,8),np.float32)
        v,hot=score.view_scores(a,1)
        np.testing.assert_equal(v,[1,1,0,0]);self.assertFalse(hot.any())
        a[1,1]=3;a[2,2]=2;a[6,6]=5
        v,hot=score.view_scores(a,1.)
        self.assertEqual((v[0],v[2],v[3]),(5.,2.,4.))
    
    def test_calibration_and_gates(self):
        a=np.arange(6*100,dtype=float).reshape(6,10,10)
        self.assertEqual(score.calibrate(a),a.max())
        with self.assertRaises(ValueError):score.calibrate(np.zeros_like(a))
        cohort,cuts=fixture()
        # P requires A cut and exact stable B rank / A multiset.
        cuts["gear"][6][0]["P"]=3.
        with self.assertRaises(ValueError):score.evaluate(cohort,cuts,synthetic=True,draws=9)

    def test_undefined(self):
        cohort,_=fixture()
        cohort["screw"]["masks"][:]=False
        q=score.primary(cohort,draws=40,synthetic=True)
        self.assertEqual(q["contrasts"]["C-B"]["undefined"],40)
        self.assertIsNone(q["contrasts"]["C-B"]["point_pp"])
        self.assertEqual(q["contrasts"]["C-B"]["verdict"],"INCONCLUSIVE_UNDEFINED")
        self.assertEqual(verify_score.verify_primary(cohort,q,draws=40)["status"],"PASS")

    def test_complete_primary_gate(self):
        cohort,_=fixture()
        for entry in cohort.values():
            entry["masks"][5,1,1]=True
            for group in entry["predictions"][6].values():
                group["C"][5,1,1]=6.
        q=score.primary(cohort,draws=10000,synthetic=True)
        self.assertEqual(q["contrasts"]["C-B"]["verdict"],"PASS")
        self.assertEqual(q["contrasts"]["C-Full"]["verdict"],"PASS")
        self.assertEqual(verify_score.verify_primary(cohort,q,draws=10000)["status"],"PASS")


if __name__=="__main__":
    unittest.main()
