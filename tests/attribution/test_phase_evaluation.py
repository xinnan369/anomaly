import unittest
import numpy as np
from tools.attribution.phase_evaluation import (
    METHODS, ap_draws, ap_tables, evaluate_class, region_integral,
)


class ScoreTests(unittest.TestCase):
    def test_ties_and_reject(self):
        x=np.array([[5,3,1],[5,4,2]])
        m=np.array([[1,0,0],[0,1,0]],bool)
        _, p, t=ap_tables(x,m)
        out=ap_draws(p,t,np.array([[1,1],[2,0],[0,0.]]),np.array([True,False]),lambda:None)
        np.testing.assert_allclose(out[0],[7/12,.5,1,.5])
        np.testing.assert_allclose(out[1],[1,1,1,1])
        self.assertTrue(np.isnan(out[2]).all())

    def test_virtual_end_to_end(self):
        x=np.array([[[[0,1],[1,0]]],[[[0,1],[1,0]]]],dtype=np.float32)
        masks=np.zeros_like(x,dtype=bool)
        masks[1,0,1,0]=True
        y=np.array([0,1])
        def hist(a,b,d):
            h=np.ones((2,52))
            return h,h,region_integral(h.sum(0),h.sum(0),.3)
        cutoff=dict.fromkeys(METHODS,.5)
        cutoff["Bcal"]=1.
        r=evaluate_class("Bird",dict.fromkeys(METHODS,x),masks,y,
            np.array([True,False]),cutoff,np.array([[1,1]]),region_histograms=hist)
        self.assertEqual(r["population"]["tiny"],1)
        np.testing.assert_allclose(r["draws"]["A","AP"],.25)
        np.testing.assert_allclose(r["draws"]["A","recall"],1)
        np.testing.assert_allclose(r["draws"]["B","recall"],0)
        np.testing.assert_allclose(r["draws"]["A","rejection"],0)
        self.assertTrue(np.isnan(r["draws"]["A","conditional"]).all())
        self.assertEqual(r["objects"][0]["domains"],1)
        self.assertEqual(r["near"][0]["recall"],1)
