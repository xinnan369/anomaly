"""TASK-021 V2 recovery driver; no V1 stage is invoked."""
import argparse
import csv
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import efficiency_run as common, efficiency_runtime as v1
from . import efficiency_v2_runtime as rt, efficiency_stats as stat
from .efficiency_assets import Assets
from . import phase_math as pm

V1_HEAD='ebe2eaf64f43262df655db4d566d76a8738b8fe1'
GIB=2**30
METHODS=rt.METHODS
r=rt.r


def deployed(m):
    return 'B' if m=='P' else m


def write(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


def sha(path):
    return rt.sha(path)


def source_bindings(repo):
    names=('tools/attribution/efficiency_v2_run.py','tools/attribution/efficiency_v2_runtime.py',
           'tools/attribution/efficiency_run.py','tools/attribution/efficiency_runtime.py',
           'tools/attribution/efficiency_assets.py','tools/attribution/efficiency_stats.py',
           'instructions/TASK-021-RECOVERY.md','tools/attribution/efficiency_v2_audit.py',
           'tools/attribution/efficiency_v2_publish.py',
           'tests/attribution/test_efficiency_v2_runtime.py','tests/attribution/test_efficiency_v2_audit.py',
           'tests/attribution/test_efficiency_v2_publish.py')
    return {p:sha(repo/p) for p in names}


def check(repo,commit,stage):
    common.production_commit(repo,commit,'probe')
    r(common.git(repo,'merge-base',V1_HEAD,commit)==V1_HEAD,'BLOCKED_FREEZE V1 ancestry')
    # The sealed V1 files, raw evidence and production code remain unmodified.
    changed=common.git(repo,'diff','--name-only',V1_HEAD,commit).splitlines()
    r(not any(p.startswith('results/inference_efficiency/') or
              p in ('instructions/TASK-021.md','tools/attribution/efficiency_run.py',
                    'tools/attribution/efficiency_runtime.py') for p in changed),'BLOCKED_FREEZE V1 changed')
    if stage!='probe':
        sealed=common.read(repo/'results/inference_efficiency_v2/fit-probe.json')
        r(sealed['pass'] and sealed['code_sha256']==source_bindings(repo)
          and common.git(repo,'merge-base',sealed['production'],commit)==sealed['production'],
          'BLOCKED_PROBE version')


def gammas(a,c):
    return [a.gammas(c,j) for j in range(12)]


def resources(out):
    free=shutil.disk_usage(out).free
    dev=torch.cuda.get_device_properties(0).total_memory
    r(free>=40*GIB and dev>=16*GIB,'BLOCKED_RESOURCE V2 host disk or device')
    return dict(free_bytes=free,gpu_total_bytes=dev)


def peaks():
    return dict(peak_host_rss=common.rss(),allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def build(net,a,c,m,directory):
    directory.mkdir()
    plan=rt.view_plan(a,c,m)
    gamma=gammas(a,c)
    rows,root=a.rows('fit',c),a.rgb_root(c)
    blocks=[]
    traces=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for j in range(12):
        physical,tr,sh=rt.bank_view(net,root,rows,j,plan[j])
        blocks.extend(rt.serialize(directory,j,physical,gamma[j]))
        traces.extend(tr)
        del physical
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    build_peak=peaks()
    r(sum(map(len,traces))==stat.BUDGET[m]*18,'BLOCKED_BUDGET bank encoding')
    t=time.perf_counter()
    rt.verify_library(directory,blocks,plan,gamma)
    validation_s=time.perf_counter()-t
    return blocks,dict(bank_seconds=elapsed,bank_bytes=sum(b.bytes for b in blocks),
                       bank_reads=18*120,bank_encoded=sum(map(len,traces)),bank_batches=len(traces),
                       files=len(blocks),design_seconds=0.,gamma_seconds=None,
                       bank_verification_seconds=validation_s,**build_peak,
                       bank_digests=[(f'{b.view:02d}-{b.phase}.npy',b.sha256) for b in blocks])


def probe(net,a,out,repo,commit):
    c='Bird'
    root=a.rgb_root(c)
    rows=a.rows('fit',c)
    j=0
    fitstats={}
    full=None
    for m in ('B40','A','B','C20'):
        t=time.perf_counter()
        group=rt.view_plan(a,c,m)[j]
        bank,tr,shape=rt.bank_view(net,root,rows,j,group)
        directory=out/m
        directory.mkdir()
        receipts=rt.serialize(directory,j,bank,a.gammas(c,j))
        rt.verify_library(directory,receipts)
        md={}
        if m=='B40':
            full=bank
        for s,(ls,z) in bank.items():
            b=full[s][1][:,[full[s][0].index(l) for l in ls]]
            q=v1.unit(z.cuda())
            d,_=v1.match(q,q,a.gammas(c,j)[s],loo=True)
            u=v1.unit(b.cuda())
            d0,_=v1.match(u,u,a.gammas(c,j)[s],loo=True)
            err=float(np.max(np.abs(d-d0)))
            # For a normal fit match-shape probe exclude the query specimen.
            # Repeating a *reference* that is already in the 17-member minimum
            # preserves the set and exactly exercises the deployment 18-column shape.
            ref=z[[*range(1,18),1]].cuda()
            one=[rt.Feature(j,s,l,feat.cuda()) for l,feat in zip(ls,z[0])]
            block=next(x for x in receipts if x.phase==s)
            padded,_=rt.actual_match(one,block,ref,[rt.key(f) for f in one])
            match_diff=float(np.max(np.abs(padded[0]-d[0])))
            md[str(s)]=dict(fp16_equal=torch.equal(z,b),leave_one_max_abs=err,
                           zero_sentinel_lamp_max_abs=match_diff)
            r(err<=v1.GRID_TOL and match_diff<=v1.GRID_TOL,
              'BLOCKED_NUMERIC fit library or match projection')
        torch.cuda.synchronize()
        fitstats[m]=dict(seconds=time.perf_counter()-t,encoded=sum(map(len,tr)),batches=len(shape),phase=md,
                         stored_bytes=sum(b.bytes for b in receipts),**peaks())
        del bank
    aligned=[]
    gamma_errors=[]
    for s,(ls,z) in full.items():
        b=v1.unit(z.cuda())
        gamma_errors.append(abs(v1.gamma(b)-a.gammas(c,j)[s]))
        d,_=v1.match(b,b,a.gammas(c,j)[s],loo=True)
        aligned.append(np.stack([np.stack([pm.align(l,pm.PHASES[s]) for l in obj]) for obj in d]))
    plan=pm.design(np.stack(aligned,axis=2),0,j)
    r(tuple((l-1,pm.PHASES.index(s)) for l,s in plan['selected'])==tuple(a.selections(c,j)['C20']),
      'BLOCKED_NUMERIC fit frozen design')
    write(out/'fit-probe.json',dict(**{'pass':True},production=commit,code_sha256=source_bindings(repo),
                                    purpose='V2 fit only; no development queries',device=common.env(),
                                    completed_utc=common.stamp(),methods=fitstats,fit_view=0,
                                    gamma_max_abs=max(gamma_errors),frozen_c20_equal=True,
                                    disk_policy=resources(out)))


def ensure_pass(results):
    r(len(results)==50 and all(z['pass'] for z in results),'BLOCKED_GATE incomplete')


def gate(net,a,out,commit):
    results=[]
    bound={}
    for c in stat.CATEGORIES:
        hist=a.archive_first('development',c)
        normal=a.rows('development',c)[0]
        root=a.rgb_root(c)
        keys=common.selection(a,c)
        gamma=gammas(a,c)
        bound[c]={}
        for m in METHODS:
            # B/P use the same physical bank. P gate takes ownership of the
            # exact B directory; every other method gets its own packed library.
            if m!='P':
                sandbox=tempfile.TemporaryDirectory(prefix='gate-',dir=out)
                directory=Path(sandbox.name)/'bank'
                blocks,setup=build(net,a,c,m,directory)
            r(m!='P' or [b.public() for b in blocks]==bound[c]['B'],'BLOCKED_BUDGET P gate bank')
            plan=rt.view_plan(a,c,m)
            run=rt.run_item(net,root,normal,plan,gamma,rt.reader(directory,blocks),m,audit=True)
            err=v1.archive_compare(run,m,keys,hist)
            row=dict(category=c,method=m,**err)
            bound[c][m]=[b.public() for b in blocks]
            write(out/f'gate-{c}-{m}.json',dict(arithmetic=row,trace=run['trace'],bank=bound[c][m]))
            r(err['pass'],f'BLOCKED_NUMERIC V2 historical gate {c} {m}')
            results.append(row)
            if m!='B':
                sandbox.cleanup()
            del run
        print(f'GATE_CLASS {c}',flush=True)
    ensure_pass(results)
    write(out/'bank-gate-bindings.json',bound)
    gatesha=sha(out/'bank-gate-bindings.json')
    write(out/'gate.json',dict(production=commit,**{'pass':True},rows=results,bank_sha256=gatesha))


def fit_design(net,a,c):
    begin=time.perf_counter()
    gs=0.
    trace_images=0
    root,rows=a.rgb_root(c),a.rows('fit',c)
    for j,g in enumerate(rt.view_plan(a,c,'B40')):
        banks,tr,_=rt.bank_view(net,root,rows,j,g)
        trace_images+=sum(map(len,tr))
        aligned=[]
        for s,(_,z) in banks.items():
            u=v1.unit(z.cuda())
            torch.cuda.synchronize()
            t=time.perf_counter()
            v1.gamma(u)
            torch.cuda.synchronize()
            gs+=time.perf_counter()-t
            d,_=v1.match(u,u,a.gammas(c,j)[s],loo=True)
            aligned.append(np.stack([np.stack([pm.align(l,pm.PHASES[s]) for l in obj]) for obj in d]))
        plan=pm.design(np.stack(aligned,axis=2),stat.CATEGORIES.index(c),j)
        r(tuple((l-1,pm.PHASES.index(s)) for l,s in plan['selected'])==tuple(a.selections(c,j)['C20']),
          f'BLOCKED_NUMERIC V2 fit design {c} {j}')
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-begin,gamma_seconds_shared=gs,encoded=trace_images)


def seal(path,obj):
    fd,p=tempfile.mkstemp(dir=path.parent,prefix='partial-')
    with os.fdopen(fd,'w',encoding='utf-8') as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'))
        f.flush()
        os.fsync(f.fileno())
    r(not path.exists(),'BLOCKED_RESUME existing class seal')
    os.replace(p,path)


def trace(run):
    return dict(run['trace'],host_rss=common.rss())


def bench(net,a,out,commit,gate_dir):
    gate=common.read(gate_dir/'gate.json')
    bank_receipt=gate_dir/'bank-gate-bindings.json'
    r(gate['production']==commit and gate['pass'] and gate['bank_sha256']==sha(bank_receipt),'BLOCKED_GATE binding')
    ensure_pass(gate['rows'])
    r([(z['category'],z['method']) for z in gate['rows']]==
      [(c,m) for c in stat.CATEGORIES for m in METHODS],'BLOCKED_GATE order')
    control=common.read(bank_receipt)
    results=[]
    for c in stat.CATEGORIES:
        checkfile=out/f'complete-{c}.json'
        if checkfile.exists():
            saved=common.read(checkfile)
            r(saved['production']==commit and saved['gate_sha256']==sha(gate_dir/'gate.json') and
              saved['category']==c and saved['bindings']==control[c],'BLOCKED_RESUME class binding')
            results.append(saved)
            continue
        resources(out)
        with tempfile.TemporaryDirectory(prefix='class-',dir=out) as tmp:
            tmp=Path(tmp)
            packs={}
            costs={}
            refs={}
            torch.cuda.synchronize()
            for m in ('A','B','C20','B40'):
                folder=tmp/m
                blocks,costs[m]=build(net,a,c,m,folder)
                refs[m]=[b.public() for b in blocks]
                r(refs[m]==control[c][m],f'BLOCKED_LIBRARY differs from gate {c} {m}')
                packs[m]=rt.reader(folder,blocks)
            refs['P']=refs['B']
            r(refs['P']==control[c]['P'],'BLOCKED_LIBRARY P gate')
            packs['P']=packs['B']
            costs['P']=dict(costs['B'],shared_with='B')
            design=fit_design(net,a,c)
            costs['C20']=dict(costs['C20'],fit_design=design,design_seconds=design['seconds'])
            cohorts=a.rows('development',c)
            root=a.rgb_root(c)
            plans={m:rt.view_plan(a,c,m) for m in METHODS}
            gamma=gammas(a,c)
            ledger,budgets=[],[]
            warmups,diagnostics={},{}
            first_class_ready_utc=common.stamp()
            for m in METHODS:
                z=rt.run_item(net,root,cohorts[0],plans[m],gamma,packs[m],m)
                warmups[m]=dict(seconds=z['seconds'],budget=trace(z))
            for _,i,k,pos,m in (z for z in stat.schedule() if z[0]==c):
                z=rt.run_item(net,root,cohorts[i],plans[m],gamma,packs[m],m)
                b=trace(z)
                ledger.append(dict(zip(stat.FIELDS,(c,i,k,pos,m,z['seconds'],b['reads'],b['encoded']))))
                budgets.append(b)
            for m in METHODS:
                z=rt.run_item(net,root,cohorts[0],plans[m],gamma,packs[m],m,diagnostic=True)
                segments=z['diagnostic']
                if m!='P':
                    segments=dict(segments,sort=0.)
                diagnostics[m]=dict(diagnostic_wall=z['seconds'],segments=segments,budget=trace(z),
                                    unassigned=z['seconds']-sum(segments.values()))
            row=dict(category=c,production=commit,gate_sha256=sha(gate_dir/'gate.json'),ledger=ledger,
                     budget=budgets,costs=costs,warmups=warmups,diagnostics=diagnostics,bindings=refs,
                     class_ready_utc=first_class_ready_utc,completed_utc=common.stamp())
            seal(checkfile,row)
            results.append(row)
            print(f'CLASS_SEALED {c}',flush=True)
    led=[q for o in results for q in o['ledger']]
    summary=stat.summarize(led)
    with (out/'latency.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=stat.FIELDS)
        writer.writeheader()
        writer.writerows(led)
    for name,field in [('budgets','budget'),('costs','costs'),('warmups','warmups'),
                       ('diagnostics','diagnostics'),('bank-bindings','bindings')]:
        write(out/(name+'.json'),{o['category']:o[field] for o in results})
    write(out/'bank-gate-bindings.json',control)
    write(out/'timings.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['probe','gate','bench'])
    for k in ('repo','out','rgb','upstream-inputs'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--commit',required=True)
    p.add_argument('--gate',type=Path)
    p.add_argument('--resume',action='store_true')
    z=p.parse_args()
    repo=z.repo.resolve(strict=True)
    out=z.out.resolve()
    r(all(not out.is_relative_to(x.resolve()) for x in (repo,z.rgb,z.upstream_inputs)),
      'BLOCKED_PATH output isolation')
    check(repo,z.commit,z.stage)
    if not z.resume:
        out.mkdir()
    else:
        before=common.read(out/'run.json')
        r(z.stage=='bench' and before['production']==z.commit and
          before['gate_sha256']==sha(z.gate/'gate.json'),'BLOCKED_RESUME run binding')
    operation=out/(f'resume-{time.time_ns()}.json' if z.resume else 'run.json')
    write(operation,dict(stage=z.stage,production=z.commit,started_utc=common.stamp(),
                         gate_sha256=sha(z.gate/'gate.json') if z.gate else None))
    try:
        t=time.perf_counter()
        a=Assets(repo,z.rgb,z.upstream_inputs)
        resources(out)
        net=v1.load_model(a.model_binding())
        torch.cuda.synchronize()
        startup=time.perf_counter()-t
        if z.stage=='probe':
            probe(net,a,out,repo,z.commit)
        elif z.stage=='gate':
            gate(net,a,out,z.commit)
        else:
            bench(net,a,out,z.commit,z.gate)
        write(out/'execution.json',dict(stage=z.stage,production=z.commit,ended_utc=common.stamp(),
              model_startup_including_binding_s=startup,environment=common.env(),**peaks(),
              output_sha256={f.name:sha(f) for f in out.glob('*') if f.is_file()}))
    except Exception as ex:
        msg=str(ex)
        safe=msg if msg.startswith('BLOCKED_') and not any(s in msg for s in '/\\:') else type(ex).__name__
        write(out/f'failure-{time.time_ns()}.json',dict(stage=z.stage,production=z.commit,
              ended_utc=common.stamp(),error=safe,kind=type(ex).__name__,host_rss=common.rss()))
        raise


if __name__=='__main__':
    main()
