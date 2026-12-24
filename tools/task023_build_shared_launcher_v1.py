"""Create the resource-only delta of the already-accepted private input gate and mock verifier.

This helper edits neither isolation controls nor dataset files. It will not run the model.
The four-element GPU fixture still must pass in the unchanged restricted context.
The prior private launcher and all prior receipts remain intact.
"""
import argparse,ast,hashlib,json
from pathlib import Path
SOURCE={
 "wrapper.py":"f7da8f9c3e38db6aa417afa5fed1c219f1dd54e116d58884bb285a4af2fada1e",
 "namespace.py":"7dd0f4de67e7c90d853daeec4792583fd7cb12edb4bcf2e9677a8dff77b5ef7f",
 "intake.py":"0f69be2444c083d51077c6c54f63fed60b2cfe37c7f8ba9d582fb47fd7f9e9bd",
 "probe.py":"26f171b72f9597036cf4e806fea3e878d6d8b8bcb6098534ed08e44037d4588f",
 "synthetic_preflight.py":"b2b2dd343e2b6e070f9543c06c5232f0996e36a2b65d6cdad9eae420d3f72521"}
BIND="47ab7747c368a43245624c0d8a9f00cda2dc0d1a7727d9889f257afb309477c4"
def h(b):return hashlib.sha256(b).hexdigest()
def repl(s,a,b):
 if s.count(a)!=1:raise ValueError("historical launch context mismatch")
 return s.replace(a,b)
def render(n,data):
 if h(data)!=SOURCE[n]:raise ValueError("historical launcher not recognized: "+n)
 if n in ("wrapper.py","namespace.py"):return data
 s=data.decode("utf8")
 if n=="intake.py":
  s=repl(s,"def main():",
      " from tools.task023_shared_gpu_v1.policy import verify_bundle\n verify_bundle('"+BIND+"')\n"
      "def main():")
  s=repl(s," sm=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)\n if {v.strip() for v in sm.stdout.splitlines() if v.strip()}-{str(os.getpid())}:raise ValueError('device occupied')",
        " from tools.task023_shared_gpu_v1.policy import snapshot\n shared_gpu=snapshot()\n"
        " print('TASK023_SHARED_GPU_ADMISSION',json.dumps(shared_gpu,sort_keys=True),flush=True)")
  s=repl(s,"'tools.task023.predict','--job'","'tools.task023_shared_gpu_v1.predict','--amendment-sha256','"+BIND+"','--job'")
 elif n=="probe.py":
  s=repl(s," smi=ck_cmd('frozen_exclusive_gpu_query',['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],src,lambda x:all(int(v.strip())==os.getpid() for v in x.splitlines() if v.strip()))",
      " from tools.task023_shared_gpu_v1.policy import snapshot\n shared_gpu=snapshot()\n"
      " ck('amended_shared_gpu_headroom',shared_gpu['free_MiB']>=4096)")
  s=repl(s,"'device_peak_bytes':torch.cuda.max_memory_allocated(),",
          "'device_peak_bytes':torch.cuda.max_memory_allocated(),'shared_gpu':shared_gpu,'runtime_amendment_sha256':'"+BIND+"',")
 elif n=="synthetic_preflight.py":
  s=repl(s,"vicad-task-023-predict-source-view-v1","vicad-task-023-predict-source-view-shared-v1")
  s=repl(s,"sm=subprocess.run(['/usr/lib/wsl/lib/nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True);assert not sm.returncode and not sm.stdout.strip(),'GPU busy; task stopped'",
      "sm=subprocess.run(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=index,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)\n"
      "v=[z.strip() for z in sm.stdout.strip().split(',')];assert len(v)==4 and all(x.isascii() and x.isdigit() for x in v) and "
      "int(v[0])==0 and int(v[1])>=int(v[2])>=4096 and 0<=int(v[3])<=100,'insufficient GPU headroom or invalid telemetry'")
  s=repl(s,"'preflight_gpu_empty':True","'preflight_gpu_free_MiB':int(v[2]),'runtime_amendment_sha256':'"+BIND+"'")
 ast.parse(s)
 return s.encode("utf8")
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument("previous",type=Path);a.add_argument("destination",type=Path)
 args=a.parse_args();old=args.previous.resolve(strict=True);new=args.destination.absolute()
 if new!=new.resolve() or new==old or new.exists():raise ValueError("fresh canonical output directory required")
 variants={n:render(n,(old/n).read_bytes()) for n in SOURCE}
 new.mkdir(mode=0o700)
 for n,b in variants.items():
  p=new/n
  with p.open("xb") as f:f.write(b)
  if p.read_bytes()!=b:raise IOError("derived private launcher write mismatch")
  p.chmod(0o400)
 print(json.dumps({k:h(v) for k,v in variants.items()},sort_keys=True))
if __name__=="__main__":main()
