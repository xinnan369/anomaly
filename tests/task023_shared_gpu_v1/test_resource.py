"""CPU-only tests; synthetic/mocked I/O only. No real specimen, graphics context or scientific attempt."""
import argparse,json,hashlib,importlib.util,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tools.task023_shared_gpu_v1 import policy as p, predict as q
from tools import task023_shared_gpu_build_v1 as build
from tools import task023_verify_shared_seals_v1 as ss
from tools.task023 import common as c

class Resource(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(p.parse_snapshot("0, 24576, 12000, 99")["free_MiB"],12000)
    def test_floor(self):
        self.assertEqual(p.parse_snapshot("0, 24576, 4096, 100")["utilization_percent"],100)
        with self.assertRaisesRegex(ValueError,"HEADROOM"):p.parse_snapshot("0, 24576, 4095, 0")
    def test_invalid(self):
        for r in ("","0,24576,1000,0\n1,24576,9999,90","0,N/A,6000,0","0,24576,30000,0",
                  "0,24576,6000,101","0,0,0,0","0,24576,6000,-1","1,24576,9999,0"):
            with self.subTest(r=r),self.assertRaises(ValueError):p.parse_snapshot(r)
    def test_no_pid_admission(self):
        with patch.object(p.subprocess,"run",return_value=argparse.Namespace(stdout="0,24576,23000,99")) as run:
            x=p.snapshot(); self.assertEqual(x["utilization_percent"],99)
            cmd=run.call_args.args[0];self.assertTrue("--query-gpu=index,memory.total,memory.free,utilization.gpu" in cmd)
            self.assertFalse(any("pid" in v or "compute-apps" in v for v in cmd))
    def test_command_failure_closed(self):
        with patch.object(p.subprocess,"run",side_effect=subprocess.CalledProcessError(1,"nvidia-smi")):
            with self.assertRaisesRegex(ValueError,"RESOURCE_TELEMETRY"):p.snapshot()
    def test_model_call_parity(self):
        s=object.__new__(p.SharedSeenSession);s.role="seen-rgb";s.model_source="S";s.weight="W"
        with patch.object(p,"snapshot",return_value=p.parse_snapshot("0,24576,10000,98")),patch.object(p.engine,"model",return_value="same") as m:
            self.assertEqual(s.net(),"same");m.assert_called_once_with("S","W")
    def test_no_other_role(self):
        s=object.__new__(p.SharedSeenSession);s.role="development"
        with self.assertRaisesRegex(ValueError,"only approved"):s.net()
    def test_original_math_kernel_identity(self):
        from tools.task023 import predict as original
        self.assertIs(q.map_class,original.map_class)
        self.assertIs(q.Session.__base__,original.Session)
        self.assertEqual(q.verify_class.__code__.co_code,original.verify_class.__code__.co_code)
    def test_manifest_and_derivation(self):
        r=p.ROOT;expected=p.c.sha(p.MANIFEST);self.assertEqual(p.verify_bundle(expected),expected)
        d=build.derive((r/"tools/task023/predict.py").read_bytes())
        self.assertEqual((p.FOLDER/"predict.py").read_bytes(),d)
        self.assertEqual(p.MANIFEST.read_bytes(),build.binding(r,d))
        with self.assertRaises(ValueError):build.derive(b"unfrozen predicted bytes")
        with self.assertRaisesRegex(ValueError,"digest"):p.verify_bundle("0"*64)
    def test_early_reject_before_job_or_attempt(self):
        a=argparse.Namespace(job=Path("NO-REAL-JOB"),amendment_sha256="x"*64)
        with patch.object(q,"verify_bundle",return_value=a.amendment_sha256),patch.object(q,"snapshot",side_effect=ValueError("no headroom")),patch.object(q,"canonical",side_effect=AssertionError("unexpected data access")):
            with self.assertRaisesRegex(ValueError,"no headroom"):q.entry(a)
    def test_resource_record_and_historical_guard(self):
        s=object.__new__(p.SharedSeenSession)
        s._start=p.parse_snapshot("0,24576,8192,98");s._last=0;s._polls=1;s._failed=0;s._least=8192;s._most=98
        with patch.object(p.Session,"guard") as base,patch.object(p,"snapshot",return_value=p.parse_snapshot("0,24576,3500,100",False)),patch.object(p.time,"monotonic",return_value=61),patch.object(p.Session,"resource",return_value={"online_speed_claim":False}):
            s.guard();base.assert_called_once();sr=s.resource()["shared_gpu"];self.assertEqual((sr["samples"],sr["min_free_MiB"],sr["max_utilization_percent"]),(2,3500,100))
            self.assertIs(sr["exclusive_timing_claim"],False)
    def test_postseal_full_and_tamper(self):
        exp="a"*64
        with tempfile.TemporaryDirectory() as t,patch.object(ss,"verify_bundle",return_value=exp):
            d=Path(t).resolve()
            c.save(d/"attempt.json",dict(producer_commit_sha=p.BASE,runtime_amendment_sha256=exp))
            c.save(d/"resources.json",dict(scientific_producer_commit_sha=p.BASE,runtime_amendment_sha256=exp,online_speed_claim=False,shared_gpu={"exclusive_timing_claim":False}))
            i=dict(resource_policy=p.POLICY,producer_commit_sha=p.BASE,runtime_amendment_sha256=exp,resource_receipt_sha256=c.sha(d/"resources.json"),runtime_class_seals={},class_seals={})
            for k in c.CL:
                f=d/k;f.mkdir();c.save(f/"class-seal.json",{"fixture":"mock"});sc=c.sha(f/"class-seal.json")
                c.save(f/"runtime-seal.json",dict(amendment_sha256=exp,class_seal_sha256=sc))
                i["class_seals"][k]=dict(path=k+"/class-seal.json",sha256=sc)
                i["runtime_class_seals"][k]=dict(path=k+"/runtime-seal.json",sha256=c.sha(f/"runtime-seal.json"))
            c.save(d/"prediction-index.json",i);self.assertEqual(ss.verify(d,exp)["classes"],10)
            (d/c.CL[-1]/"class-seal.json").write_text("changed")
            with self.assertRaisesRegex(ValueError,"mismatch"):ss.verify(d,exp)
if __name__=="__main__":unittest.main()
