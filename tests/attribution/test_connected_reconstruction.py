import unittest
import numpy as np
from tools.attribution.connected_reconstruction_math import geometry_bound, matched, reconstruct, retained


def scalar_move(mark, cap):
    h,w=mark.shape
    return np.array([[min(cap[y,x],max(mark[i,k] for i in range(max(0,y-1),min(h,y+2))
                                      for k in range(max(0,x-1),min(w,x+2))))
                      for x in range(w)] for y in range(h)],dtype=mark.dtype)


class ReconstructionTests(unittest.TestCase):
    def test_samples(self):
        p=np.array([[5,4,1,2,0,3]],dtype=np.float32)
        j=np.array([[4,3,1,2,5,0]],dtype=np.float32)
        r,_=reconstruct(p,j)
        self.assertEqual(r.tolist(),[[4,3,1,2,2,0]])
        q=matched(r,j,j,j,p)
        self.assertEqual(q.tolist(),[[3,2,1,2,4,0]])
        ap=lambda a,i: 1/int((a>=a[0,i]).sum())
        self.assertGreater(ap(r,0),ap(q,0))
        self.assertLess(ap(r,4),ap(q,4))
        self.assertEqual(geometry_bound(0,0,0,0,0),(0,0,0))
        self.assertEqual(geometry_bound(5,3,2,3,2),(0,1,2))

    def test_fixtures(self):
        p=np.zeros((5,6),np.float32); j=p.copy()
        p[0,0]=2;j[0,0]=3;j[1,1]=2;j[2,2]=2;j[3,3]=2;j[0,5]=2
        r,_=reconstruct(p,j)
        self.assertEqual(int((r>1).sum()),4)
        self.assertEqual(r[0,5],0)
        self.assertEqual(reconstruct(-np.ones((3,2),np.float32),-np.ones((3,2),np.float32))[0][0,0],-1)
        for x in (np.empty((0,0),np.float32),np.array([[np.nan]],np.float32),np.zeros((1,2,2),np.float32)):
            with self.assertRaises(ValueError): reconstruct(x,x)
        np.testing.assert_array_equal(reconstruct(r,j)[0],r)
        second=np.zeros_like(p)
        self.assertEqual(reconstruct(second,j)[0].sum(),0)

    def test_registered_random(self):
        gen=np.random.default_rng(420170)
        for _ in range(300):
            p=gen.integers(-3,5,size=(7,8)).astype(np.float32)
            j=gen.permutation(p.ravel()).reshape(p.shape)
            r,_=reconstruct(p,j)
            q=matched(r,j,j,j,p)
            np.testing.assert_array_equal(np.sort(q,axis=None),np.sort(r,axis=None))
            for t in range(-4,5):
                for strict in (True,False):
                    gt=lambda x:x>t if strict else x>=t
                    f,components,keep=retained(p,j,t,strict)
                    self.assertTrue(np.array_equal(f,gt(r)))
                    jn=int(gt(j).sum()); shared=int((gt(j)&gt(p)).sum())
                    sizes=np.bincount(components.ravel())[1:]
                    d=len(sizes);m=int(sizes.max(initial=0));u=int((~keep[1:]).sum())
                    lo,hi,_=geometry_bound(jn,jn-shared,d,m,jn-shared)
                    self.assertTrue(lo<=u<=hi)
                    self.assertEqual(int(gt(q).sum()),int(gt(r).sum()))
            expect=np.minimum(p,j)
            while True:
                nxt=scalar_move(expect,j)
                self.assertTrue(np.all(expect<=nxt))
                if np.array_equal(expect,nxt):
                    break
                expect=nxt
            np.testing.assert_array_equal(r,expect)


if __name__=="__main__":
    unittest.main()
