"""TASK-021 V3: same deployment runtime, corrected fit witness only."""
import argparse
import time
from pathlib import Path

import torch

from . import efficiency_run as common
from . import efficiency_v2_run as v2
from . import efficiency_v2_runtime as rt
from . import efficiency_v3_fit as witness
from .efficiency_assets import Assets

PARENT='dc478f2705dbd792a834d2ba91d0ca8a96b3da55'


def hashes(repo):
    paths=[p for directory in ('tools/attribution','tests/attribution')
           for p in (repo/directory).glob('*efficiency*.py')]
    paths.extend(repo/'instructions'/n for n in
                 ('TASK-021.md','TASK-021-RECOVERY.md','TASK-021-RECOVERY-V3.md'))
    return {str(p.relative_to(repo)):rt.sha(p) for p in sorted(paths)}


def guard(repo,commit,stage):
    common.production_commit(repo,commit,'probe')
    rt.r(common.git(repo,'merge-base',PARENT,commit)==PARENT,'BLOCKED_FREEZE V3 ancestry')
    changed=common.git(repo,'diff','--name-only',PARENT,commit).splitlines()
    rt.r(not any(s.startswith(('results/inference_efficiency/','results/inference_efficiency_v2/'))
           or s in ('instructions/TASK-021.md','instructions/TASK-021-RECOVERY.md')
           or (s.startswith(('tools/attribution/','tests/attribution/')) and
               'efficiency' in s and 'v3' not in s) for s in changed),
         'BLOCKED_FREEZE historical implementation or evidence')
    if stage!='probe':
        seal=common.read(repo/'results/inference_efficiency_v3/fit-probe.json')
        rt.r(seal['pass'] is True and common.git(repo,'merge-base',seal['production'],commit)==seal['production']
             and seal['code_sha256']==hashes(repo),'BLOCKED_PROBE V3 receipt')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['probe','gate','bench'])
    for k in ('repo','out','rgb','upstream-inputs'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--commit',required=True)
    p.add_argument('--gate',type=Path)
    p.add_argument('--reuse-fit',type=Path)
    p.add_argument('--resume',action='store_true')
    z=p.parse_args()
    repo=z.repo.resolve(strict=True)
    out=z.out.resolve()
    rt.r(all(not out.is_relative_to(x.resolve()) for x in (repo,z.rgb,z.upstream_inputs)),
         'BLOCKED_PATH output')
    if z.reuse_fit:
        rt.r(not out.is_relative_to(z.reuse_fit.resolve()),'BLOCKED_PATH reused fit output')
    guard(repo,z.commit,z.stage)
    if not z.resume:
        out.mkdir()
    else:
        prev=common.read(out/'run.json')
        rt.r(z.stage=='bench' and prev['production']==z.commit and
           prev['gate_sha256']==rt.sha(z.gate/'gate.json'),'BLOCKED_RESUME V3 binding')
    operation=out/(f'resume-{time.time_ns()}.json' if z.resume else 'run.json')
    v2.write(operation,dict(stage=z.stage,production=z.commit,started_utc=common.stamp(),
                           gate_sha256=rt.sha(z.gate/'gate.json') if z.gate else None))
    try:
        start=time.perf_counter()
        a=Assets(repo,z.rgb,z.upstream_inputs)
        v2.resources(out)
        net=rt.v1.load_model(a.model_binding())
        torch.cuda.synchronize()
        model_startup=time.perf_counter()-start
        if z.stage=='probe':
            rt.r(z.reuse_fit is not None,'BLOCKED_ASSET V2 fit source')
            result=witness.probe(net,a,out,repo,z.commit,z.reuse_fit)
            rt.r(isinstance(result,dict) and result.get('pass') is True,'BLOCKED_PROBE V3 witness')
            v2.write(out/'fit-probe.json',dict(result,production=z.commit,
                         code_sha256=hashes(repo),device=common.env(),**v2.peaks()))
        elif z.stage=='gate':
            v2.gate(net,a,out,z.commit)
        else:
            v2.bench(net,a,out,z.commit,z.gate)
        v2.write(out/'execution.json',dict(stage=z.stage,production=z.commit,ended_utc=common.stamp(),
              model_startup_including_binding_s=model_startup,environment=common.env(),**v2.peaks(),
              output_sha256={f.name:rt.sha(f) for f in out.glob('*') if f.is_file()}))
    except Exception as ex:
        msg=str(ex)
        safe=msg if msg.startswith('BLOCKED_') and not any(s in msg for s in '/\\:') else type(ex).__name__
        v2.write(out/f'failure-{time.time_ns()}.json',dict(stage=z.stage,production=z.commit,
                ended_utc=common.stamp(),error=safe,kind=type(ex).__name__,host_rss=common.rss()))
        raise


if __name__=='__main__':
    main()
