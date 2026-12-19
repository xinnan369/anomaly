import itertools
import unittest
import numpy as np
from tools.attribution.bounded_area_math import project,prefix,budget,cuts

class TestBound(unittest.TestCase):
    def test_exhaustive(self):
        for a,b in itertools.product(itertools.product([0.,1.,2.],repeat=3),repeat=2):
            a=np.array(a); b=np.array(b)
            for d in range(4):
                p,c,pi=project(a,b,1.,1.,d)
                av=np.sort(a)[::-1]; bv=b[pi]; u=np.full(3,np.inf); u[d:]=av[:3-d]
                for t in np.unique(np.r_[a,b,c,[-1.,3.]]):
                    ka=np.count_nonzero(a>t); kz=np.count_nonzero(b>t)
                    self.assertEqual(np.count_nonzero(c>t),ka+min(d,max(0,kz-ka)))
                    self.assertFalse(np.any((p>t)&(c<=t)))
                self.assertTrue(np.array_equal(pi,np.array(sorted(range(3),key=lambda i:(b[i],a[i],i),reverse=True))))
                self.assertTrue(np.array_equal(c[pi],np.minimum(u,np.maximum(av,bv))))
                candidates=[v for v in itertools.product([0.,1.,2.],repeat=3) if np.all(np.diff(v)<=0) and np.all(np.array(v)>=av) and np.all(np.array(v)<=u)]
                self.assertLessEqual(np.square(c[pi]-bv).sum(),min(np.square(np.array(v)-bv).sum() for v in candidates))
                if d==0: np.testing.assert_array_equal(p,c)
    def test_subset_and_isolation(self):
        rng=np.random.default_rng(42)
        for _ in range(100):
            a=rng.integers(-2,20,30).astype(np.float32); b=rng.integers(-2,20,30).astype(np.float32)
            p,c,pi=project(a,b,7.,4.,3)
            _,c0,_=project(a,b,7.,8.,3)
            self.assertFalse(np.any((c0>7)&(c<=7)))
            np.testing.assert_array_equal(c>7,prefix(pi,int((c>7).sum()),a.shape))
            np.testing.assert_array_equal(project(a,b,7.,4.,3)[1],c)
    def test_nonfinite_scale(self):
        for a,b,tr in [([np.nan],[1],1),([1],[np.inf],1),([1],[1],0),([1],[1],np.inf)]:
            with self.assertRaises(ValueError): project(np.array(a),np.array(b),1,tr,1)
    def test_budget(self):
        a=np.array([1,1,2,3],np.float32)
        for k in range(5):
            t=budget(a,k); self.assertLessEqual((a>t).sum(),k)
    def test_ranking_can_decline(self):
        # Search deterministic toy counterexample pooled over two objects.
        def ap(s,m):
            return sum((m&(s>=v)).sum()/(s>=v).sum() for v in s[m])/m.sum()
        a=np.array([[1.,3.],[1.,2.]])
        b=np.array([[1.,3.],[6.,1.]])
        p,c=map(np.concatenate,zip(*[project(x,y,2.,1.,1)[:2] for x,y in zip(a,b)]))
        m=np.array([False,True,False,False])
        self.assertLess(ap(c,m),ap(p,m))
if __name__=='__main__': unittest.main()
