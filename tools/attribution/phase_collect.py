"""Collect a fresh synthetic verification in a new directory. No real stage arguments."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import os
import resource
import shutil
import subprocess
import time

from . import phase_revision as rev
from .phase_evidence import validate, PASS

COMMANDS=[
    ["python","-B","-m","unittest","discover","-s","tests/attribution","-p","test_phase_*.py","-v"],
    ["python","-B","-c","import runpy; m=runpy.run_path('tests/attribution/test_phase_math.py'); "
     "[(m[k](),print(k,'PASS')) for k in sorted(m) if k.startswith('test_')]"],
    ["python","-B","-m","tools.attribution.phase_revision","history"],
    ["python","-B","-m","tools.attribution.phase_revised_metrics","--matrix"],
]


def save(path,data):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def collect(output,producer,commands=COMMANDS):
    cfg=Path(rev.CONFIG)
    meta=rev.plain(cfg.read_bytes())
    rev.need(rev.configuration()==meta,"configuration drift")
    output.mkdir(exist_ok=False)
    start=time.monotonic()
    codes=[]
    times=[]
    tests=[]
    size=0
    free=shutil.disk_usage(".").free
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    for i,cmd in enumerate(commands):
        t=time.monotonic()
        r=subprocess.run(cmd,capture_output=True,env=env,timeout=max(1,14400-(t-start)))
        codes.append(r.returncode)
        size+=len(r.stdout)+len(r.stderr)
        times.append(time.monotonic()-t)
        if i<2:
            tests.extend(s for s in (r.stdout+r.stderr).decode().splitlines() if s.startswith("test_"))
        if i==3:
            matrix=json.loads(r.stdout)
        print(i,r.returncode,round(times[-1],2),flush=True)
    validation=dict(producer=producer,commands=commands,command_exit=codes,command_seconds=times,
                    synthetic_exit=int(any(codes[:3])),metrics_exit=codes[3],tests=tests,
                    elapsed_seconds=time.monotonic()-start,free_before=free,
                    free_after=shutil.disk_usage(".").free,output_bytes=size,
                    peak_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
    status=validate(matrix,validation)
    save(output/"metrics.json",matrix)
    save(output/"validation.json",validation)
    receipt=dict(schema=rev.SCHEMA,base=rev.ROUND,producer=producer,inputs=meta["bindings"],
                 outputs={n:rev.lf((output/n).read_bytes()) for n in ("metrics.json","validation.json")},
                 config_lf_sha256=rev.lf(cfg.read_bytes()),release_authorized=False,
                 status=status,metric_library_status=matrix["status"],audit_exit=int(status!=PASS),
                 stages={s:"NOT_RUN" for s in rev.STAGES},private_access_count=0,real_attempt_count=0,
                 finished_utc=datetime.now(timezone.utc).isoformat())
    save(output/"receipt.json",receipt)
    print(status,flush=True)
    return receipt["audit_exit"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    rev.need(not rev.git("status","--porcelain").strip(),"use a clean checkout")
    producer=rev.git("rev-parse","HEAD").decode().strip()
    rev.need(rev.git("rev-parse",producer+"^").decode().strip()==rev.ROUND,"use the producer commit")
    raise SystemExit(collect(args.output,producer))
