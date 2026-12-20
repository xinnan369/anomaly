import unittest
import numpy as np
from tools.attribution.phase_revised_metrics import independent_integral,fixtures
from tools.attribution.phase_evaluation import region_integral

class RevisedMetricTests(unittest.TestCase):
    def pair(self,p,n,expected,limit):
        v=independent_integral(p,n,limit)
        w=region_integral(p,n,limit)
        if expected is None:
            self.assertTrue(np.isnan(v) and np.isnan(w))
        else:
            self.assertAlmostEqual(v,expected)
            self.assertAlmostEqual(w,expected)

    def test_zero_area_is_not_undefined(self):
        p,n=np.zeros((2,52))
        p[2]=1
        n[48]=1
        for t in [.30,.05]:
            self.pair(p,n,0,t)
            self.pair(p*0,n,None,t)
            self.pair(p,n*0,None,t)

    def test_vertical_zero_width_tie_and_cut(self):
        p,n=np.zeros((2,52))
        p[49]=1
        n[48]=1
        for t in [.30,.05]:
            self.pair(p,n,1,t)
        p[49],p[48]=0,1
        for t in [.30,.05]:
            self.pair(p,n,t/2,t)

    def test_independent_random(self):
        rng=np.random.default_rng(420190)
        for _ in range(150):
            p,n=rng.integers(0,4,(2,52))
            for t in [.30,.05]:
                self.assertAlmostEqual(independent_integral(p,n,t),region_integral(p,n,t),places=12)

    def test_regression_fixture_shapes_and_hash_inputs(self):
        for side,name,x,m in fixtures():
            self.assertEqual(x.shape,(2,12,side,side))
            self.assertEqual(x[1,4,3,2], np.float32((16*side*side+3*side+2)/x.size)+np.float32(.35 if name=="strong" else 0))
            self.assertEqual(m.sum(),30)
