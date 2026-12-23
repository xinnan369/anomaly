"""TASK-021 explicit fit probe, independent normal gate, then class-block benchmark."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from . import efficiency_runtime as rt, efficiency_stats as stat
from .efficiency_assets import Assets
from . import phase_math as pm

PARENT='b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9'
GIB=2**30


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def git(repo,*s):
    return subprocess.check_output(['git','-C',str(repo),*s],text=True).strip()


def production_commit(repo, expected, stage):
    rt.require(git(repo,'rev-parse','HEAD')==expected and len(expected)==40 and
               not git(repo,'status','--porcelain'),'BLOCKED_FREEZE dirty or wrong HEAD')
    rt.require(git(repo,'merge-base',expected,PARENT)==PARENT,'BLOCKED_FREEZE parent')
    rt.require(git(repo,'rev-parse','--abbrev-ref','HEAD')=='research/task-021-inference-efficiency',
               'BLOCKED_FREEZE branch')
    if stage!='probe':
        binding=read(repo/'results/inference_efficiency/fit-probe.json')
        rt.require(binding['purpose']=='fit_only_probe' and binding['pass'] and binding['batch']==rt.BATCH,
                   'BLOCKED_PROBE')
        rt.require(git(repo,'merge-base',expected,binding['production'])==binding['production'],
                   'BLOCKED_FREEZE probe ancestry')
        for relative,digest in binding['code_sha256'].items():
            rt.require(sha(repo/relative)==digest,'BLOCKED_FREEZE code after probe')


def signature(repo):
    return {str(p.relative_to(repo)):sha(p) for p in sorted(
        (repo/'tools/attribution').glob('efficiency_*.py')) if p.name not in
        ('efficiency_costs.py','efficiency_audit.py','efficiency_figures.py')}


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def env():
    return dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
                numpy=np.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                threads=torch.get_num_threads(),batch=rt.BATCH,
                ref_policy='per-view/phase method-specific FP16 NPY, page cache uncontrolled',
                primary_clock='perf_counter_ns, CUDA sync at boundaries, host outputs',host_rss_mode='process high-water')


def selection(a,c):
    return [a.selections(c,j) for j in range(12)]


def gammas(a,c):
    return [a.gammas(c,j) for j in range(12)]


def load_bank(a,net,c,method,directory):
    directory.mkdir()
    start=time.perf_counter()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    data,root=a.rows('fit',c),a.rgb_root(c)
    trace=[]
    count_data=0
    for j in range(12):
        group=rt.phase_groups(method,a.selections(c,j)[method])
        banks=rt.fit_bank(net,root,data,j,group,trace)
        count_data+=18*10
        for s,ls in enumerate(group):
            if ls:
                with rt.bank_path(directory,j,s).open('xb') as f:
                    np.save(f,banks[s].numpy(),allow_pickle=False)
        del banks
    torch.cuda.synchronize()
    # Time includes Python/OS serialization and close, not device-level fsync.
    seconds=time.perf_counter()-start
    paths=sorted(directory.glob('*.npy'))
    rt.require(sum(x[0] for x in trace)==stat.BUDGET[method]*18,'BLOCKED_BUDGET bank')
    return dict(bank_seconds=seconds,bank_bytes=sum(p.stat().st_size for p in paths),
                bank_reads=count_data,bank_encoded=sum(z[0] for z in trace),
                bank_batches=len(trace),files=len(paths),peak_host_rss=rss(),allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),design_seconds=0.0,gamma_seconds=None,
                bank_digests=[(p.name,sha(p)) for p in paths])


def select_read(reader, full, keys):
    def get(j,s,ls):
        group=rt.phase_groups('B40',full[j]['B40'])[s]
        data,size=reader(j,s,group)
        return data[:,[group.index(l) for l in ls]],size
    return get


@contextlib.contextmanager
def cwd(path):
    old=Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def probe(repo,a,net,out,expected):
    c='Bird'
    method='B40'
    rows=a.rows('fit',c)
    root=a.rgb_root(c)
    keys=selection(a,c)
    trace=[]
    t=time.perf_counter()
    banks=rt.fit_bank(net,root,rows,0,rt.phase_groups(method,keys[0][method]),trace)
    torch.cuda.synchronize()
    encoding_seconds=time.perf_counter()-t
    t=time.perf_counter()
    gs=[]
    dm=[]
    for s,b in banks.items():
        u=rt.unit(b.cuda())
        gs.append(rt.gamma(u))
        distance,_=rt.match(u,u,a.gammas(c,0)[s],loo=True)
        dm.append(np.stack([np.stack([pm.align(lamp,pm.PHASES[s]) for lamp in z]) for z in distance]))
    aligned=np.stack(dm,axis=2)
    design=pm.design(aligned,0,0)
    torch.cuda.synchronize()
    design_seconds=time.perf_counter()-t
    rt.require(tuple((i-1,pm.PHASES.index(p)) for i,p in design['selected'])==tuple(keys[0]['C20']),
               'BLOCKED_NUMERIC fit pairing')
    # Include a true fit-query timing probe: one held-in fit query with its row removed
    # from the matching pool. Historical match's diagonal masking makes the identical
    # 17-other reference operation; no fit request enters the formal timing ledger.
    theoretical=10*12*sum((32-dy)*(32-dx)*10*18*768*2 for dx,dy in rt.mm.PHASES)
    gpu=int(torch.cuda.get_device_properties(0).total_memory)
    free=shutil.disk_usage(out.parent).free
    rt.require(free>=40*GIB and torch.cuda.max_memory_reserved()<gpu*.9,'BLOCKED_RESOURCE fit')
    write(out/'fit-probe.json',dict(purpose='fit_only_probe',production=expected,code_sha256=signature(repo),
          **{'pass':True},batch=rt.BATCH,device=env(),finished_utc=stamp(),
          probe_category=c,views=1,fit_reference_images=sum(x[0] for x in trace),
          fit_reference_batches=len(trace),fit_encode_seconds=encoding_seconds,
          fit_gamma_leave_one_and_design_seconds=design_seconds,
          frozen_fit_gamma_max_abs=float(np.max(np.abs(np.array(gs)-a.gammas(c,0)))),
          full_B40_all_classes_fp16_payload_bytes=theoretical,free_bytes=free,
          peak_host_rss=rss(),peak_allocated=torch.cuda.max_memory_allocated(),
          peak_reserved=torch.cuda.max_memory_reserved(),
          estimate_seconds={'reference_encode_10class_full_four_phase':encoding_seconds*120,
                            'design_match_10class_full_four_phase':design_seconds*120},
          trial_limitations='One fit view; zero development rows. Runtime depends on measured gate and per-class bank I/O.'))


def gate(a,net,work):
    rows=[]
    for c in stat.CATEGORIES:
        with tempfile.TemporaryDirectory(prefix='gate-',dir=work) as temp:
            temp=Path(temp)
            load_bank(a,net,c,'B40',temp/'full')
            reader=select_read(rt.disk_reader(temp/'full'),selection(a,c),None)
            hist=a.archive_first('development',c)
            for method in rt.METHODS:
                now=rt.run_item(net,a.rgb_root(c),a.rows('development',c)[0],selection(a,c),
                                gammas(a,c),reader,method,audit=True)
                err=rt.archive_compare(now,method,selection(a,c),hist)
                row=dict(category=c,method=method,seconds=now['seconds'],**err)
                rows.append(row)
                write(work/f'gate-{c}-{method}.json',row)
                rt.require(err['pass'],f'BLOCKED_NUMERIC normal archive parity {c} {method}')
    return rows


def bank_design(a,net,c,temp):
    from .efficiency_assets import CLASSES
    keys=selection(a,c)
    # Recompute full four-phase full reference features and leave-one matching once.
    # This deliberately measures standalone full fit design, not the deploy bank.
    start=time.perf_counter()
    gamma_seconds=0.
    torch.cuda.synchronize()
    for j in range(12):
        traces=[]
        bank=rt.fit_bank(net,a.rgb_root(c),a.rows('fit',c),j,rt.phase_groups('B40',keys[j]['B40']),traces)
        maps=[]
        for s,v in bank.items():
            b=rt.unit(v.cuda())
            t=time.perf_counter()
            gamma=rt.gamma(b)
            torch.cuda.synchronize()
            gamma_seconds+=time.perf_counter()-t
            z,_=rt.match(b,b,a.gammas(c,j)[s],loo=True)
            maps.append(np.stack([np.stack([pm.align(l,pm.PHASES[s]) for l in obj]) for obj in z]))
        design=pm.design(np.stack(maps,axis=2),tuple(CLASSES).index(c),j)
        rt.require(tuple((i-1,pm.PHASES.index(p)) for i,p in design['selected'])==tuple(keys[j]['C20']),
                   f'BLOCKED_NUMERIC fit design {c} {j}')
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start,gamma_seconds_shared=gamma_seconds)


def budget_trace(result,method):
    normalized=[]
    method_groups=rt.EXPECTED[method]
    for view,p,ls,size in result['access']:
        rt.require(len(ls)==method_groups[p] and size>0,'BLOCKED_BUDGET reference read')
        normalized.append((view,p,list(ls)))
    by_view=[tuple(s for j,s,_ in normalized if j==i) for i in range(12)]
    rt.require(all(x==tuple(i for i,n in enumerate(method_groups) if n) for x in by_view),
               'BLOCKED_BUDGET reference call sequence')
    expected_batch_shapes=[[n,3,448,448] for n in method_groups if n]*12
    rt.require([list(x) for x in result['batches']]==expected_batch_shapes,'BLOCKED_BUDGET encoder batch')
    return dict(encoded=sum(x[0] for x in result['batches']),reads=result['reads'],
                batch_shapes=expected_batch_shapes,ordered_keys_sha256=hashlib.sha256(
                    json.dumps(normalized,separators=(',',':')).encode()).hexdigest(),
                referenced_bytes=sum(x[3] for x in result['access']),
                allocated=result['allocated'],reserved=result['reserved'],host_rss=rss())


def verify_class_ledger(path,c):
    payload=read(path)
    rt.require(payload['category']==c,'BLOCKED_RESUME class')
    items=[x for x in stat.schedule() if x[0]==c]
    rt.require([(r['category'],r['ordinal'],r['round'],r['position'],r['method'])
                for r in payload['ledger']]==items and len(payload['budget'])==len(items),'BLOCKED_RESUME ledger')
    return payload


def bench(a,net,work):
    totals=[]
    for c in stat.CATEGORIES:
        complete=work/f'complete-{c}.json'
        if complete.exists():
            totals.append(verify_class_ledger(complete,c))
            continue
        with tempfile.TemporaryDirectory(prefix='class-',dir=work) as temp:
            temp=Path(temp)
            paths={m:temp/('B' if m=='P' else m) for m in rt.METHODS}
            costs={m:load_bank(a,net,c,m,paths[m]) for m in ('A','B','C20','B40')}
            costs['P']={**costs['B'],'shared_with':'B'}
            costs['C20']['fit_design']=bank_design(a,net,c,temp)
            costs['C20']['design_seconds']=costs['C20']['fit_design']['seconds']
            warmup={}
            diagnostic={}
            ledger=[]
            budget=[]
            ref=a.rows('development',c)
            keys=selection(a,c)
            gamma=gammas(a,c)
            rt.require(len(ref)==stat.COUNTS[c],'BLOCKED_ROLE development count')
            root=a.rgb_root(c)
            for m in rt.METHODS:
                r=rt.run_item(net,root,ref[0],keys,gamma,rt.disk_reader(paths[m]),m)
                warmup[m]={'seconds':r['seconds'],'budget':budget_trace(r,m)}
            for _,i,k,pos,m in (x for x in stat.schedule() if x[0]==c):
                r=rt.run_item(net,root,ref[i],keys,gamma,rt.disk_reader(paths[m]),m)
                b=budget_trace(r,m)
                ledger.append(dict(zip(stat.FIELDS,(c,i,k,pos,m,r['seconds'],b['reads'],b['encoded']))))
                budget.append(b)
            for m in rt.METHODS:
                r=rt.run_item(net,root,ref[0],keys,gamma,rt.disk_reader(paths[m]),m,diagnostic=True)
                d=r['diagnostic']
                diagnostic[m]=dict(segments=d,diagnostic_wall=r['seconds'],
                                   unassigned=r['seconds']-sum(d.values()),budget=budget_trace(r,m))
            record=dict(category=c,ledger=ledger,budget=budget,costs=costs,warmup=warmup,duration_diagnostic=diagnostic,
                        end_utc=stamp())
            fd,partial=tempfile.mkstemp(dir=work,prefix='sealed-')
            with os.fdopen(fd,'w',encoding='utf-8') as f:
                json.dump(record,f,allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(partial,complete)
            totals.append(verify_class_ledger(complete,c))
            print(f'CLASS_SEALED {c}',flush=True)
    rows=[x for b in totals for x in b['ledger']]
    with (work/'latency.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=stat.FIELDS)
        w.writeheader()
        w.writerows(rows)
    write(work/'timings.json',stat.summarize(rows))
    write(work/'budgets.json',{b['category']:b['budget'] for b in totals})
    write(work/'costs.json',{b['category']:b['costs'] for b in totals})
    write(work/'warmups.json',{b['category']:b['warmup'] for b in totals})
    write(work/'diagnostics.json',{b['category']:b['duration_diagnostic'] for b in totals})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['probe','gate','bench'])
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--commit',required=True)
    p.add_argument('--rgb',type=Path,required=True)
    p.add_argument('--upstream-inputs',type=Path,required=True)
    p.add_argument('--gate',type=Path)
    p.add_argument('--resume',action='store_true')
    x=p.parse_args()
    repo=x.repo.resolve()
    out=x.out.resolve()
    rt.require(not out.is_relative_to(repo) and not out.is_relative_to(x.rgb.resolve()) and
               not out.is_relative_to(x.upstream_inputs.resolve()), 'BLOCKED_PATH output')
    production_commit(repo,x.commit,x.stage)
    if x.stage=='bench':
        g=read(x.gate)
        rt.require(g['production']==x.commit and g['pass'] and
                   [(r['category'],r['method']) for r in g['rows']]==
                   [(c,m) for c in stat.CATEGORIES for m in rt.METHODS] and
                   all(r['pass'] for r in g['rows']),'BLOCKED_GATE receipt')
    if not x.resume:
        out.mkdir()
    else:
        rt.require(x.stage=='bench' and read(out/'run.json')['production']==x.commit and
                   read(out/'run.json')['gate_sha256']==sha(x.gate),'BLOCKED_RESUME binding')
    operation=out/(f'resume-{time.time_ns()}.json' if x.resume else 'run.json')
    write(operation,dict(stage=x.stage,production=x.commit,started_utc=stamp(),
                         gate_sha256=sha(x.gate) if x.gate else None))
    try:
        t=time.perf_counter()
        a=Assets(repo,x.rgb,x.upstream_inputs)
        net=rt.load_model(a.model_binding())
        torch.cuda.synchronize()
        model_startup=time.perf_counter()-t
        if x.stage=='probe':
            probe(repo,a,net,out,x.commit)
        elif x.stage=='gate':
            write(out/'gate.json',dict(production=x.commit,**{'pass':True},rows=gate(a,net,out)))
        else:
            bench(a,net,out)
        write(out/'execution.json',dict(stage=x.stage,production=x.commit,ended_utc=stamp(),
              environment=env(),model_startup_plus_binding_seconds=model_startup,host_rss=rss(),
              output_sha256={q.name:sha(q) for q in sorted(out.glob('*')) if q.is_file()}))
    except Exception as e:
        import re
        msg=str(e)
        # Deliberately omit path- or identity-bearing exception details from exportable evidence.
        sanitized=msg if msg.startswith(('BLOCKED_','INCONCLUSIVE')) and not re.search(r'[/\\:]',msg) else str(type(e).__name__)
        write(out/f'failure-{time.time_ns()}.json',dict(stage=x.stage,production=x.commit,ended_utc=stamp(),
                                                      error=sanitized,kind=type(e).__name__,host_rss=rss()))
        raise


if __name__=='__main__':
    main()
