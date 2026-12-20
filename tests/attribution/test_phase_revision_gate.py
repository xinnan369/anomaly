"""E0-only negative control, launch sentinels and versioned receipt validation."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.attribution import phase_revision as v, phase_run as r


class Gate(unittest.TestCase):
    def test_legacy_accepts_pass_plus_supplemental_failure(self):
        # Load the archived code, not its private CLI. Stub only repository-state lookup
        # and the historic manifest reconstruction. All actual four public receipts are checked.
        source=v.show(v.START,"tools/attribution/phase_run.py")
        old={"__name__":"legacy_phase_run","__package__":"tools.attribution"}
        exec(compile(source,"<archived phase_run>","exec"),old)
        history=v.audit_history()
        self.assertEqual((history["registered"],history["supplemental"],history["release_authorized"]),
                         ("PASS","BLOCKED_IMPLEMENTATION",False))
        lookup={("branch","--show-current"):r.BRANCH,("status","--porcelain"):"",
                ("rev-parse","HEAD~0"):v.START,("merge-base",v.PARENT,v.START):v.PARENT}
        old["git"]=lambda *args:lookup[args]
        old["ART"]=Path("results/complementary_phases")
        old["frozen"]=lambda:r.read(old["ART"]/"freeze.json")
        self.assertEqual(old["gate"]("fit",None)[1],v.START)
        with self.assertRaisesRegex(r.Block,"BLOCKED_UNAUTHORIZED"):
            r.gate("fit",None)

    def test_real_entrypoints_have_no_private_access_or_attempt(self):
        class Sentinel:
            def __getattribute__(self, name):
                raise AssertionError("private path was consulted")
        p=Sentinel()
        with patch.object(Path,"mkdir",side_effect=AssertionError("attempt created")), \
             patch.object(Path,"open",side_effect=AssertionError("private path opened")), \
             patch.object(r,"git",side_effect=AssertionError("consulted self-authorization")):
            for stage in r.STAGES:
                for f in (lambda:r.gate(stage,p),lambda:r.run(stage,p,p,p),
                          lambda:r.run(stage,p,p,p,virtual=True),
                          lambda:r.Archive(stage,p,p,None)):
                    with self.assertRaisesRegex(r.Block,"BLOCKED_UNAUTHORIZED"):
                        f()
            with patch.dict("os.environ",{"TASK019_VIRTUAL_PARENT_KERNEL":"1","TASK019_RELEASE_AUTHORIZED":"1"}):
                with self.assertRaisesRegex(r.Block,"BLOCKED_UNAUTHORIZED"):
                    r.run("fit",p,p,p)
            for args in (["fit","--score-root","private","--output","out"],
                         ["e0","--output","out"],["freeze"]):
                with self.assertRaisesRegex(r.Block,"BLOCKED_UNAUTHORIZED"):
                    r.main(args)
        result=subprocess.run([sys.executable,"-B","results/complementary_phases/audit_e0.py",
                              "--normal-root","private","--e0-root","out"],
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,1)
        self.assertIn("BLOCKED_UNAUTHORIZED",result.stderr)

    def test_versioned_receipt_matrix(self):
        meta=dict(schema=v.SCHEMA,start=v.START,release_authorized=False,bindings={"source":"sha"})
        rcp=dict(schema=v.SCHEMA,producer="commit",base=v.START,config_lf_sha256="config",
                 release_authorized=False,stages={s:"NOT_RUN" for s in v.STAGES},status="BLOCKED_ASSET",
                 audit_exit=1,metric_library_status="BLOCKED_ASSET",private_access_count=0,
                 real_attempt_count=0,inputs=meta["bindings"],outputs={"report":"sha"},
                 finished_utc="2026-12-20T00:00:00+00:00")
        kw=dict(current={"source":"sha"},commit_ref="commit",output={"report":"sha"},config_hash="config")
        self.assertFalse(v.verify_revision(meta,rcp,**kw)["launch_eligible"])
        for key,val in (("producer","stale"),("audit_exit",0),("outputs",{}),
                        ("release_authorized",True),("private_access_count",1),
                        ("real_attempt_count",1),("inputs",{}),
                        ("stages",{"fit":"PASS"}),("status","E0_SYNTHETIC_PASS")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.verify_revision(meta,rcp|{key:val},**kw)
        no_exit=copy.deepcopy(rcp);no_exit.pop("audit_exit")
        with self.assertRaises(ValueError):
            v.verify_revision(meta,no_exit,**kw)
        clean_pass=rcp|dict(status="E0_SYNTHETIC_PASS",metric_library_status="E0_SYNTHETIC_PASS",audit_exit=0)
        self.assertFalse(v.verify_revision(meta,clean_pass,**kw)["launch_eligible"])

    def test_failed_virtual_predecessor_never_opens_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            q=Path(tmp)/"virtual-gate";q.mkdir()
            r.write(q/"virtual-config.json",dict(head="known",bindings={}))
            for s in r.STAGES[:3]:
                verdict="STOP_DEV_RISK" if s=="development" else "PASS"
                e=q/(s+"-exit.json")
                r.write(e,dict(verdict=verdict,exit=0,stage=s))
                r.write(q/(s+"-seal.json"),dict(verdict=verdict,anchor="known",head="known",stage=s,
                        virtual=True,config={},outputs={e.name:r.digest(e,True)}))
            for case in ("failed","tampered","escaped"):
                if case=="tampered":
                    sr=r.read(q/"development-seal.json")
                    sr["verdict"]="PASS"
                    r.write(q/"development-seal.json",sr)
                if case=="escaped":
                    r.write(q/"virtual-config.json",dict(head="known",bindings={"../not-a-fixture":"not-a-hash"}))
                with self.subTest(case=case), self.assertRaisesRegex(r.Block,"BLOCKED_ASSET"):
                    r.run("test",None,None,q,virtual=True)
                self.assertFalse((q/"test").exists())


if __name__=="__main__":
    unittest.main()
