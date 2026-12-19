import itertools
import unittest
import numpy as np
from tools.attribution import paired_local_math as q

GROUPS = [np.arange(3),np.arange(3,6),np.arange(6,10)]


class PairingTests(unittest.TestCase):
    def test_contrast(self):
        x = np.arange(21.0)
        r = x[:,None]+x
        self.assertTrue(np.all(q.contrast(np.ones_like(r))==0))
        self.assertTrue(np.all(q.contrast(r)[7:-7,7:-7]==0))
        self.assertAlmostEqual(q.contrast(r)[-1,-1], 5.25)
        p = np.zeros((21,21));p[10,10]=.75
        self.assertEqual(q.contrast(p).sum(),.75)
        self.assertTrue(np.all(q.contrast(-p)>=0))
        with self.assertRaises(ValueError): q.contrast(np.array([[np.nan]]))
        with self.assertRaises(ValueError): q.contrast(np.array([0.]))

    def test_exact_permutation(self):
        rng=np.random.default_rng(9)
        e,f=rng.uniform(size=(2,10,2,3))
        j,i,h=q.reward(e,f,GROUPS)
        enum=np.zeros_like(i)
        for group in GROUPS:
            enum+=np.mean([np.minimum(e[group],f[list(p)]).sum(axis=0)
                           for p in itertools.permutations(group)],axis=0)/10
        np.testing.assert_allclose(i,enum,rtol=0,atol=1e-15)
        re=np.concatenate([g[::-1] for g in GROUPS])
        for a,b in zip((j,i,h),q.reward(e[re],f[re],GROUPS)):
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-15)
        j2,i2,h2=q.reward(e,f[re],GROUPS)
        np.testing.assert_allclose(i,i2,rtol=0,atol=1e-15)
        np.testing.assert_allclose(h,h2,rtol=0,atol=1e-15)
        self.assertFalse(np.allclose(j,j2))

    def test_stable_and_swapped_peaks(self):
        e=np.zeros((10,2));f=e.copy()
        e[0]=[.9,1];f[0,0]=.9;f[1,1]=1
        j,i,h=q.reward(e,f,GROUPS)
        np.testing.assert_allclose(np.array([.09,.10])+j,[.18,.10])
        np.testing.assert_allclose(np.array([.09,.10])+i,[.12,2/15])
        self.assertEqual(j[1],0)
        for k in q.reward(np.ones((10,2)),np.ones((10,2)),GROUPS):
            np.testing.assert_allclose(k,1)
        np.testing.assert_allclose(q.reward(e,np.zeros_like(e),GROUPS)[0],0)
        self.assertAlmostEqual(h[0]-j[0],0)

    def test_view_budget_and_counterexample(self):
        a=np.array([[[1.,1.,-1.]],[[.1,.2,.3]]],dtype=np.float32)
        b=np.array([[[.09,.10,.10]],[[.40,.20,.30]]],dtype=np.float32)
        p=q.base_rank(a,b)
        extra=np.array([[.2,0,0]])
        j=q.view_rank(p[0],b[0],a[0],extra)
        for t in [-5., -1.,0.1,0.2,1.,10.]:
            self.assertEqual(np.count_nonzero(j>t),np.count_nonzero(p[0]>t))
        other=q.view_rank(p[1],b[1],a[1],np.zeros_like(p[1]))
        np.testing.assert_array_equal(other,p[1])
        # A one-positive AP drops when its unique highest key is displaced.
        p=np.array([[0.,1.]],dtype=np.float32)
        c=q.view_rank(p,np.array([[.09,.10]]),p,np.array([[.09,0]]))
        self.assertEqual(c[0,1],0)
        self.assertEqual(int((c>.5).sum()),1)
        for v in [np.zeros((2,3)),np.ones((2,3))]:
            np.testing.assert_array_equal(q.view_rank(v,v,v,v),v)
        with self.assertRaises(ValueError):q.view_rank(p,p,p,np.zeros((2,2)))
        with self.assertRaises(ValueError):q.reward(np.full((10,),np.inf),np.zeros(10),GROUPS)

    def test_geometry(self):
        base=np.stack([np.full((32,32),i,dtype=np.float32) for i in range(10)])
        y=[np.stack([np.full((h,w),100*s+i,dtype=np.float32) for i in range(10)])
           for s,(h,w) in enumerate(((32,31),(31,32),(31,31)),1)]
        X,Y=q.paired_readout(base,y,GROUPS)
        np.testing.assert_array_equal(X[:,113,119],np.arange(10))
        np.testing.assert_array_equal(Y[:,0,-1],np.arange(10)+np.repeat([100,200,300],[3,3,4]))
        self.assertEqual(int(q.high_count(base,4.5)[0,0]),5)
        with self.assertRaises(ValueError):q.paired_readout(base,y,[GROUPS[0],GROUPS[0],GROUPS[2]])


if __name__=="__main__":
    unittest.main()
