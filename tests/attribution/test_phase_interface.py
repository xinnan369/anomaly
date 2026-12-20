"""E0 layout controls, including the historical CUDA receipts."""
import json
from pathlib import Path
import unittest
import numpy as np

from tools.attribution.phase_evaluation import region_integral
from tools.attribution.phase_revised_metrics import independent_integral
from tools.attribution.phase_evidence import integral


class Interface(unittest.TestCase):
    def check(self, p, n, t, expected):
        from tools.attribution.p2_metrics import integrate_histograms
        for v in (region_integral(p,n,t), independent_integral(p,n,t),
                  integrate_histograms(p,n,t),integral([p.tolist()]*2,[n.tolist()]*2,t)):
            self.assertAlmostEqual(v,expected,delta=1e-10)

    def test_both_endpoints_and_adjacent(self):
        p,n=np.zeros((2,52))
        p[[0,1,50,51]]=[1,2,3,4]
        n[[0,1,50,51]]=[1,7,1,1]
        # (.1,.4) -> (.2,.7) -> (.9,.9), no invented origin.
        self.check(p,n,.05,0)
        self.check(p,n,.30,(.055+.07+.001/.7)/.30)

    def test_bad_layout(self):
        for length in (50,51,53):
            p=np.ones(length)
            with self.assertRaises(ValueError):
                independent_integral(p,p,.3)
            with self.assertRaises(ValueError):
                region_integral(p,p,.3)
            with self.assertRaises(ValueError):
                integral([p,p],[p,p],.3)

    def test_empty_denominator_rejected_by_auditor(self):
        for p,n in (([0]*52,[1]*52),([1]*52,[0]*52)):
            with self.assertRaisesRegex(ValueError,"empty histogram"):
                integral([p,p],[n,n],.3)

    def test_archived_v3_before_live_matrix(self):
        data=json.loads(Path("results/complementary_phases/e0-official-v3/metrics.json").read_bytes())
        count=0
        for row in data["cases"]:
            if row["device"]!="cuda":
                continue
            rec=row["revision"]
            p,n=(np.sum(rec[k],axis=0) for k in ("positive","negative"))
            count+=4
            if row["fixture"]=="ramp":
                self.assertEqual(rec["official_30"],"nan")
                self.assertEqual(n[-1],1)
                expected=(0.,0.)
            else:
                self.assertAlmostEqual(p[-1],1/30)
                expected=(1.,1.) if row["side"]==16 else (.996446559061028,.978679354366168)
            for t,v in zip((.30,.05),expected):
                self.check(p,n,t,v)
        self.assertEqual(count,16)

    def test_cpu_only_without_accelerator(self):
        import os
        import subprocess
        import sys
        code="""
import numpy as np
import torch
from tools.attribution.phase_revised_metrics import region_histograms_bound
assert not torch.cuda.is_available()
x=np.zeros((2,1,4,4),np.float32)
x[1,0,0,0]=.8
x[0,0,0,0]=1.
m=np.zeros_like(x,bool)
m[1,0,0,0]=True
rec={}
p,n,v=region_histograms_bound(x,m,'cpu',rec)
assert rec['backend']=='adeval.iterative' and np.isfinite(v)
assert not torch.cuda.is_initialized()
"""
        subprocess.run([sys.executable,"-B","-c",code],check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
