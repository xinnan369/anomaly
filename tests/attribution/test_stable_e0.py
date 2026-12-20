"""Guard-level synthetic cases, never scored as library observations."""
import unittest
import numpy as np

from tools.attribution import stable_e0 as s


class Guards(unittest.TestCase):
    def setUp(self):
        self.cut=dict(left=[.25,0.],right=[.5,0.],width=.25,ratio=(.3-.25)/.25,
                      prior=0.,denominator=0.)
        self.event=dict(site=s.SITE,rect_ratio="nan",heights=[0.,0.],fraction=self.cut["ratio"],
                        area=0.,lo=0.,hi=.25,total=.25)
        self.args=[float("nan"),self.cut,[self.event],[s.WARN],0.]

    def reject(self):
        with self.assertRaises(ValueError):
            s.correct(*self.args)

    def test_eligible(self):
        self.assertEqual(s.correct(*self.args),(0.,True))

    def test_nonzero(self):
        self.cut["right"][1]=1.
        self.reject()

    def test_tiny(self):
        self.cut["left"][1]=self.cut["right"][1]=np.nextafter(0.,1.)
        self.reject()

    def test_zero_width(self):
        self.cut["width"]=0.
        self.reject()

    def test_mass(self):
        a,b=np.zeros(52),np.ones(52)
        for p,n in ((a,b),(b,a)):
            with self.assertRaises(ValueError):
                s.curve(p,n)

    def test_frozen_division_site(self):
        from adeval import iterative, iterative_cuda
        for backend in (iterative,iterative_cuda):
            target=backend.EvalAccumulator._aupro.__globals__["_trapezoid_intep"]
            self.assertEqual(s.source_site(target),s.SITE)
        self.args[3]=[["mem_effic.py",301,*s.WARN[2:]]]
        self.reject()

    def test_wrong_site(self):
        self.event["site"]="unknown"
        self.reject()

    def test_multiple_or_absent(self):
        for notes in ([], [s.WARN,s.WARN]):
            self.args[3]=notes
            self.reject()

    def test_infinite(self):
        self.args[0]=float("inf")
        self.reject()
        for val in (np.inf,np.nan,-1):
            with self.assertRaises(ValueError):
                s.check_hist(np.full(52,val))
            with self.assertRaises(ValueError):
                s.check_input(np.full(1,val,np.float32),np.zeros(1,bool))

    def test_shape(self):
        for k in (50,51,53):
            with self.assertRaises(ValueError):
                s.curve(np.ones(k),np.ones(k))

    def test_finite_tolerance(self):
        with self.assertRaises(ValueError):
            s.correct(.1,self.cut,[],[],.100000001)
        self.assertEqual(s.correct(.1,self.cut,[],[],.1),(.1,False))

    def test_nonmonotone(self):
        with self.assertRaises(ValueError):
            s.segment(np.linspace(0,1,51),np.linspace(1,0,51))

    def test_old_32_histograms(self):
        from tools.attribution.phase_evidence import integral
        count=0
        for row in s.load(s.OLD/"metrics.json")["cases"]:
            r=row["revision"]
            p,n=(np.array(r[k]) for k in ("positive","negative"))
            for h in (p,n):
                self.assertEqual(h.shape,(2,52))
                s.check_hist(h)
                count+=len(h)
            for t in (.30,.05):
                s.close(integral(p.tolist(),n.tolist(),t),r[str(t)]["reference"],"v4")
        self.assertEqual(count,32)
