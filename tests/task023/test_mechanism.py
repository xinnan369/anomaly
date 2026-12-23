import unittest
import numpy as np
from tools.task023 import mechanism as m


def rows(n=3,v=2):
    out=[]
    for i in range(n):
        for j in range(v):
            r=dict(i=i,j=j,**dict.fromkeys(m.FIELDS,0.))
            r.update(E_C=i+j+1.,E_R=2*(i+j+1.),node_C=i+1.,node_R=i+2.,
                     pixel_B=2.,pixel_C20=1.,pixel_R20=2.,dir_C_sd=.1,dir_R_sd=.2,
                     dir_C_min=0.,dir_C_max=10.,dir_R_min=0.,dir_R_max=20.)
            out.append(r)
    return out


class Mechanism(unittest.TestCase):
    def test_coordinates_numeric_and_gates(self):
        good=rows(); data=m.verified_rows(good,3,2)
        self.assertEqual(data.shape,(3,2,len(m.FIELDS)))
        for field,value in (("i",8),("j",-1),("E_C",float("nan")),("E_R",-1),("dir_C_max",0),("F40_node_max",3e-6)):
            bad=rows();bad[0][field]=value
            with self.assertRaises(ValueError):m.verified_rows(bad,3,2)
        bad=rows();bad[-1]=bad[0]
        with self.assertRaises(ValueError):m.verified_rows(bad,3,2)

    def test_paired_equal_class_and_zero_den(self):
        a=m.verified_rows(rows(),3,2)
        b=a.copy(); b[...,m.FIELDS.index("node_C")]=10; b[...,m.FIELDS.index("node_R")]=0
        y=np.array([0,1,1]); w=np.array([[1,1,1],[1,2,0],[1,0,2]])
        ca,ma=m.class_draws(a,y,w); cb,mb=m.class_draws(b,y,w)
        for k in m.STRATA:
            self.assertAlmostEqual(ca[k][0,0]/ca[k][0,1],.5)
            self.assertTrue(np.allclose(ca[k][:,0]/ca[k][:,1],.5))
        o=m.aggregate({"a":ca,"b":cb},{"a":ma,"b":mb})
        r=o["strata"]["all"]["ratios"]["node_C/node_R"]
        self.assertIsNone(r["class_equal_mean_of_ratios"]["point"])
        self.assertIsNotNone(r["ratio_of_class_equal_means"]["point"])
        self.assertIsNone(r["leave_one_ratio_of_equal_means"]["a"])
        self.assertAlmostEqual(o["strata"]["normal"]["ratios"]["E_C/E_R"]["ratio_of_class_equal_means"]["point"],.5)
        with self.assertRaises(ValueError):m.class_draws(a,y,np.array([[2,1,1]]))


if __name__=="__main__":unittest.main()
