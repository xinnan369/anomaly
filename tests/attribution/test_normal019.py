import os
import sys
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tools.attribution import normal019 as n, normal019_score as score
from tools.attribution.phase_run import Block
from test_phase_evaluation import ScoreTests
from test_stable_e0 import Guards
from test_phase_revision_stats import RevisedStats


class Scope(unittest.TestCase):
    def test_denied_before_any_access(self):
        with patch.object(Path,"mkdir",side_effect=AssertionError), patch.object(Path,"open",side_effect=AssertionError):
            for stage in ("test","E3","../test","virtual","",None):
                for fn in (n.run,n.gate,n.audit):
                    with self.assertRaises(Block):
                        fn(stage)
            with self.assertRaises(Block):
                n.Normal("fit",None)
            with self.assertRaises(Block):
                n.r.gate("fit",None)

    def test_cli(self):
        for action in ("run","audit"):
            p=subprocess.run([sys.executable,"-B","-m","tools.attribution.normal019",action,"test"],
                             capture_output=True,env=dict(os.environ,TASK019_RELEASE_AUTHORIZED="1"))
            self.assertEqual(p.returncode,2)

    def test_stage_order(self):
        with patch.object(n,"git",side_effect=[n.r.BRANCH,""]),patch.object(n,"producer",return_value=["a"]):
            with self.assertRaises(Block):
                n.gate("development")
        with patch.object(n,"git",side_effect=[n.r.BRANCH,""]),patch.object(n,"producer",return_value=["a","b"]):
            with self.assertRaises(Block):
                n.gate("bridge")

    def test_scope(self):
        for k in ("../Bird-native.npz","Bird-weights.npy","Bird-12-lights.npz","Cube-native.npz","Bird-targets.npz"):
            with self.assertRaises(Block):
                n.check_file("fit","Bird",k,"native")

    def test_fake_pass(self):
        with patch.object(n,"sha",return_value="config"):
            doc=dict(stage="fit",producer="a",previous="z",issue=n.ISSUE,config="config",e3_authorized=False,
                     synthetic=False,release_authorized=False,verdict="PASS",exit=0,outputs={"x":"z"})
            for k,v in (("synthetic",True),("previous","stale"),("exit",1),("producer","b"),
                        ("stage","development"),("outputs",{}),("e3_authorized",True)):
                with self.assertRaises(Block):
                    n.check_predecessor(doc|{k:v},"fit","a","z")

    def test_slot_and_input(self):
        key,maps,m=list(score.cases())[1]
        self.assertEqual(len({n.st.digest(x) for x in maps.values()}),10)
        with self.assertRaises(ValueError):
            score.evaluate_class("Bird",maps,m,[0,0,1,1],np.array([True]*4),
                                 dict.fromkeys(maps,.5),np.array([[0,0,2,2]]),device="cuda")

    def test_decision(self):
        self.assertEqual(n.ps.development(1396,1269,.11,6),"STOP_DEV_FRAGMENTATION")
        self.assertEqual(n.ps.development(1395,1269,.1,5),"PASS")
        self.assertEqual(n.ps.development(1395,1269,.10001,5),"STOP_DEV_RISK")

    def test_counts(self):
        data={a:np.zeros((1,12,4,4)) for a in n.r.OLD+n.r.NEW}
        data["B"][0,0,1,1]=.6
        cuts=dict.fromkeys(data,.7)
        cuts["Bcal"]=.4
        a,b=n.counts("Bird",data,cuts)
        self.assertEqual(len(b),132)
        self.assertEqual({x["method"]:x["K"] for x in a if x["method"].startswith("B")},
                         dict(B=0,Bcal=1,B40=0))
