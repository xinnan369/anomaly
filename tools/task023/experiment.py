"""Offline, stage-isolated S/14 runner building blocks. Never opens labels or sibling artifacts."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
from tools.attribution import phase_math as pm
from . import engine as e, phase as p
from .common import (CFG,CL,METHODS,PHASES,ART,ROOT,require,sha,load,save,inside,digest,
                     frozen_source,historical_groups,safehex)
from .roles import open_catalog,rgb_bytes

GIB=1<<30
STATES={'probe':'probe','fit':'fit','calibration':'calibration','development':'development','seen-rgb':'prediction'}


def canonical(path):
    z=Path(path).absolute()
    require(z==z.resolve() and not z.is_symlink(),'canonical non-symlink path required')
    return z


class Session:
    def __init__(self,job,role,*,seen=None):
        self.role=role;self.producer=frozen_source();self.started=time.monotonic()
        self.cap=CFG['compute_plan']['stage_cap_hours'][role]*3600
        self.job_path=canonical(job);self.job=load(self.job_path)
        require(set(self.job)=={'schema','model_source','weight','private_root','normal_catalogs',
                                'exclusive_resource_window','asset_approval_scope'} and
                self.job['schema']=='task023-normal-job-v1' and
                self.job['exclusive_resource_window']=='dedicated-or-formal-timing-released' and
                self.job['asset_approval_scope']=='existing-reviewed-local-only' and
                set(self.job['normal_catalogs'])=={'fit','calibration','development'},'strict offline job schema')
        self.root=canonical(self.job['private_root'])
        require(self.root.name=='task023-s-reg4-seen-v1' and self.root.is_dir() and
                not self.root.is_relative_to(ROOT),'private state root must be isolated and pre-created')
        self.folder=inside(self.root,STATES[role],must_exist=False)
        self.model_source=canonical(self.job['model_source']);self.weight=canonical(self.job['weight'])
        self.job_sha=sha(self.job_path)
        rec=seen if role=='seen-rgb' else self.job['normal_catalogs']['fit' if role=='probe' else role]
        require(set(rec)=={'root','sha256','proof_sha256','proof'} and safehex(rec['sha256']) and
                safehex(rec['proof_sha256']),'catalog and private attestation required')
        self.cat_root=canonical(rec['root'])
        require(not self.cat_root.is_relative_to(self.root) and not self.root.is_relative_to(self.cat_root),'state/catalog overlap')
        proof=canonical(rec['proof'])
        require(proof.is_file() and sha(proof)==rec['proof_sha256'],'catalog proof hash')
        self.proof=load(proof);self.catalog_sha=rec['sha256']
        require(self.proof.get('schema')=='task023-role-proof-v1' and self.proof.get('release')==CFG['release'] and
                safehex(self.proof.get('task_key_commitment_sha256')) and safehex(self.proof.get('authority_manifest_sha256')),
                'unauthenticated role proof')
        deps={'probe':[],'fit':['probe'],'calibration':['probe','fit'],
              'development':['probe','fit','calibration'],'seen-rgb':['probe','fit','calibration','development']}[role]
        priors={r:self.prev(r) for r in deps}
        require(all(p['task_key_commitment_sha256']==self.proof['task_key_commitment_sha256']
                    for p in priors.values()),'mixed pseudonym keys')
        require(self.proof.get('catalog_sha256')==self.catalog_sha,'role attestation')
        rr='fit' if role=='probe' else role
        require(self.proof.get('role')==rr,'wrong role attestation')
        self.catalog=open_catalog(self.cat_root,rr,self.catalog_sha)
        self.idset=sorted(digest(z.encode()) for c in CL for z in self.identities(c))
        for r,v in priors.items():
            if r=='probe' or r==role: continue
            require(set(self.idset).isdisjoint(v['identity_checksums']), 'overlapping role identities')
        self.read_images=self.enc_images=0
        self.low=shutil.disk_usage(self.root).free;self.rss=0;self.allocated=0

    def identities(self,c): return self.catalog[c]['ids']

    def rgb(self,c,j,lo,hi):
        vals=[]
        for i in range(lo,hi):
            tiles=[]
            for l,rec in enumerate(self.catalog[c]['frames'][i][j],1):
                require((rec['category'],rec['opaque_id'],rec['view_index'],rec['lamp'])==
                        (c,self.identities(c)[i],j,l),'misbound frame')
                tiles.append(e.frame(rgb_bytes(self.cat_root,rec)))
            vals.append(tiles)
        self.read_images+=len(vals)*10
        return np.asarray(vals,dtype=np.uint8)

    def net(self):
        try:
            s=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                             check=True,text=True,capture_output=True,timeout=10)
        except (OSError,ValueError,subprocess.SubprocessError) as ex:
            raise ValueError('BLOCKED_GPU_EXCLUSIVITY_PROBE') from ex
        pids={v.strip() for v in s.stdout.splitlines() if v.strip()}
        require(pids <= {str(os.getpid())},'GPU already in use: do not compete with formal timing')
        return e.model(self.model_source,self.weight)

    def guard(self):
        import psutil
        import torch
        self.low=min(self.low,shutil.disk_usage(self.root).free)
        self.rss=max(self.rss,psutil.Process().memory_info().rss)
        self.allocated=max(self.allocated,torch.cuda.max_memory_allocated())
        require(time.monotonic()-self.started<self.cap,'resource time limit')
        require(self.low>=CFG['compute_plan']['reserve_disk_gib']*GIB and
                psutil.virtual_memory().available>=.5*GIB,'space or memory reserve')

    def resource(self):
        return dict(wall_s=time.monotonic()-self.started,min_disk_free_bytes=self.low,
                    peak_observed_rss_bytes=self.rss,peak_cuda_allocated_bytes=self.allocated,
                    rgb_decodes=self.read_images,physical_query_or_bank_encodings=self.enc_images,
                    online_speed_claim=False)

    def evidence(self):
        return dict(producer_commit_sha=self.producer,job_sha256=self.job_sha,
                    catalog_sha256=self.catalog_sha,identity_checksums=self.idset,
                    task_key_commitment_sha256=self.proof['task_key_commitment_sha256'],resources=self.resource())

    def prev(self,role):
        f=inside(self.root,STATES[role],'receipt.json')
        r=load(f)
        require(r['verdict']=='PASS' and r['producer_commit_sha']==self.producer and
                r['job_sha256']==self.job_sha,'prerequisite incomplete or changed: '+role)
        return r

    def start(self):
        self.folder.mkdir(exist_ok=False)
        save(self.folder/'attempt.json',dict(once=True,stage=self.role,**self.evidence()))

    def fail(self,ex):
        # Private intake path and per-item names never get exported in public receipts.
        save(self.folder/'failure.json',dict(verdict='FAILED_OR_INTERRUPTED',error_type=type(ex).__name__,
             message=str(ex)[:800],**self.evidence()))


def bank_name(c,j,ph): return f'{c}/{j:02d}-{ph}.npy'


def load_bank(s,c,j,ph,par):
    q=par['bank'][ph];expected=bank_name(c,j,ph)
    require(q['category']==c and q['view']==j and q['phase']==ph and
            q['role']=='fit' and q['shape']==[18,10,*e.spec(ph),384] and
            q['path']==expected and q['weight_sha256']==CFG['weight_sha256'] and
            q['producer_commit_sha']==s.producer,'wrong bank type')
    f=inside(s.root,'fit',*Path(expected).parts)
    require(sha(f)==q['sha256'],'bank content identity')
    a=np.load(f,mmap_mode='r',allow_pickle=False)
    require(list(a.shape)==q['shape'] and a.dtype==np.float16 and
            np.isfinite(q['gamma']) and q['gamma']>0,'bank geometry/gamma')
    return a


def aligned_object(pack,c,j):
    keys=[(l,ph) for l in pm.LAMPS for ph in PHASES]
    acc=p.Access(pack,keys,c,j)
    a=p.aligned(acc);acc.closed()
    return a


def probe(s,net):
    import psutil
    import torch
    s.guard(); fp=e.footprint()
    # Computation disk lower bound excludes the separately checked role-only RGB stores.
    # Require working space in the actual experiment filesystem, not the checkout.
    free=shutil.disk_usage(s.root).free;plan=CFG['compute_plan']
    necessary=fp['bank_bytes']+fp['seen_maps_bytes']+plan['reserve_disk_gib']*GIB+2*GIB
    require(free>=max(plan['min_free_disk_gib']*GIB,necessary),'BLOCKED_COMPUTE_DISK')
    ids=s.identities(CL[0])
    t=time.monotonic();rgb=s.rgb(CL[0],0,0,18)
    raw={}
    for ph in PHASES:
        z=e.encode(net,rgb,ph);s.enc_images+=len(rgb)*10
        g=e.gamma(z);raw[ph]=(z,g)
        e.distances(z,z,g,ids,ids,fit=True)
        s.guard()
    torch.cuda.synchronize();fit=time.monotonic()-t
    t=time.monotonic();rgb2=s.rgb(CL[0],0,0,2);arr={}
    for ph,(z,g) in raw.items():
        zz=e.encode(net,rgb2,ph);s.enc_images+=20
        # The two probes are known normal fit items; identify them and reject those exact refs.
        require(np.array_equal(zz,z[:2]),'normal re-encoding parity')
        arr[ph]=e.distances(zz,z,g,ids[:2],ids,fit='probe-loo')
    # Include accurate H/V alignment and 224 projection rather than encoder-only throughput.
    for i in range(2):
        full=aligned_object(e.pack(arr,i,CL[0],0),CL[0],0)
        _=e.readout(full.mean(axis=(0,1)).astype(np.float32))
    torch.cuda.synchronize();q_elapsed=time.monotonic()-t
    est={k:float(plan['probe_safety_factor']*(fit*120 if k=='fit' else
             q_elapsed/2*12*n)) for k,n in CFG['roles'].items()}
    require(all(t<plan['stage_cap_hours'][k]*3600 for k,t in est.items()),'BLOCKED_TIME_ESTIMATE')
    s.guard()
    need_cpu=s.rss+2*GIB
    gpu_total=torch.cuda.get_device_properties(0).total_memory
    require(s.allocated*1.25<gpu_total and need_cpu<psutil.virtual_memory().total,'BLOCKED_MEMORY_ESTIMATE')
    return dict(verdict='PASS',device=torch.cuda.get_device_name(0),torch=torch.__version__,
                cuda=torch.version.cuda,free_start=free,operational_work_space_min=necessary,
                minimum_private_role_stores_additional=True,fit_view_18_seconds=fit,
                query_view_2_seconds=q_elapsed,stage_seconds_estimate=est,forecast_not_timing=True,
                **fp,**s.evidence())


def fit(s,net):
    s.prev('probe')
    summary={}
    for ci,c in enumerate(CL):
        ids=s.identities(c);(s.folder/c).mkdir();cat={}
        arch=load(ROOT/'results/complementary_phases/normal-v1/fit'/(c+'.json'))
        for j in range(12):
            s.guard();rgb=s.rgb(c,j,0,18);native={};banks={}
            for ph in PHASES:
                z=e.encode(net,rgb,ph);s.enc_images+=len(rgb)*10;pen=e.gamma(z)
                native[ph]=e.distances(z,z,pen,ids,ids,fit=True)
                name=bank_name(c,j,ph)
                np.save(s.folder/name,z,allow_pickle=False)
                banks[ph]=dict(path=name,role='fit',shape=list(z.shape),category=c,view=j,phase=ph,
                    gamma=pen,sha256=sha(s.folder/name),producer_commit_sha=s.producer,
                    weight_sha256=CFG['weight_sha256'])
                del z
            al=np.stack([aligned_object(e.pack(native,i,c,j),c,j) for i in range(18)])
            pars=p.make_design(al,ci,j)
            bp=arch[str(j)]['C']['pairs']
            a=set(tuple(x) for x in pars['pairs']);b=set(tuple(x) for x in bp)
            pars['n_pairs_changed_vs_B']=5-len(a&b);pars['bank']=banks
            pars['M234']={k:list(v) for k,v in historical_groups(c,j).items()}
            cat[str(j)]=pars
        f=s.folder/c/'fit.json';save(f,dict(role='fit',ids=ids,views=cat))
        summary[c]=dict(sha256=sha(f),changed_pairs=sum(x['n_pairs_changed_vs_B'] for x in cat.values()),
                        changed_views=sum(x['n_pairs_changed_vs_B']>0 for x in cat.values()))
    return dict(verdict='PASS',classes=summary,settings=e.footprint(),**s.evidence())


def fit_class(s,c):
    prior=s.prev('fit');f=inside(s.root,'fit',c,'fit.json')
    require(sha(f)==prior['classes'][c]['sha256'],'private fit class seal')
    cat=load(f);require(cat['role']=='fit' and len(cat['ids'])==18 and len(cat['views'])==12,'fit role')
    return cat


def map_class(s,net,c,output,*,keep_native=False):
    """Stream view/2-row chunks, never predictions from another role. Output memmaps row-major."""
    order=s.identities(c);n=len(order);fitrec=fit_class(s,c)
    require(len(set(order))==n and set(order).isdisjoint(fitrec['ids']),'new query overlaps fit')
    maps={k:np.lib.format.open_memmap(output/(k+'.npy'),mode='w+',dtype=np.float32,
          shape=(n,12,224,224)) for k in METHODS}
    native_values=({k:[] for k in ('A','B')} if keep_native else None)
    diagnostics=[]
    for j in range(12):
        s.guard();par=fitrec['views'][str(j)];groups=historical_groups(c,j)
        require({k:tuple(v) for k,v in par['M234'].items()}==groups,'M234 changed')
        banks={ph:load_bank(s,c,j,ph,par) for ph in PHASES}
        view_native={k:[] for k in ('A','B')}
        for start in range(0,n,2):
            end=min(start+2,n);ids=order[start:end];rgb=s.rgb(c,j,start,end);dist={}
            for ph,z in banks.items():
                q=e.encode(net,rgb,ph);s.enc_images+=len(rgb)*10
                dist[ph]=e.distances(q,z,par['bank'][ph]['gamma'],ids,fitrec['ids'])
            for i,ix in enumerate(range(start,end)):
                pack=e.pack(dist,i,c,j);a=aligned_object(pack,c,j);wc=(a[:,0]-a[:,1]-a[:,2]+a[:,3])/4
                fc=a.mean(axis=(0,1));nodes={}
                for method in ('A','B','B40','C20','R20'):
                    z=p.native(method,pack,c,j,groups,par,dist['O'][1][i])
                    maps[method][ix,j]=e.readout(z);nodes[method]=z
                    if keep_native and method in view_native:
                        view_native[method].append(z.ravel().copy())
                ref=maps['B40'][ix,j].astype(float)
                pdiff=float(np.max(np.abs(e.readout(fc.astype(np.float32))-ref)))
                ndiff=float(np.max(np.abs(fc-nodes['B40'])))
                require(ndiff<=2e-6 and pdiff<=1e-5,'B40/F40 numerical regression')
                # Use unrounded selected FP64 sums for design actual errors, not rounded score maps.
                samples={m:sum(a[l-1,PHASES.index(ph)] for l,ph in par[sel])/20
                         for m,sel in [('C20','selected'),('R20','random_selected')]}
                diagnostics.append(dict(i=ix,j=j,
                    **p.orientation_diagnostics(wc,par['pairs']),
                    node_C=float(np.mean((samples['C20']-fc)**2)),node_R=float(np.mean((samples['R20']-fc)**2)),
                    **{'pixel_'+m:float(np.mean((maps[m][ix,j].astype(float)-ref)**2))
                       for m in ['B','C20','R20']},F40_node_max=ndiff,F40_pixel_max=pdiff))
        if keep_native:
            for k,v in view_native.items(): native_values[k].append(np.stack(v))
        del banks
    for i in range(n):
        maps['P'][i]=p.transfer(maps['A'][i],maps['B'][i])
        require(np.array_equal(np.sort(maps['A'][i],axis=None),np.sort(maps['P'][i],axis=None)),'P identity')
    for x in maps.values(): x.flush()
    q99=({k:np.quantile(np.stack(vals,axis=1).reshape(n,-1),.99,axis=1,method='higher').tolist()
          for k,vals in native_values.items()} if keep_native else None)
    return maps,diagnostics,q99


def normal(s,net):
    cal=s.role=='calibration'
    prev=s.prev('fit' if cal else 'calibration')
    summary={};dev={};totals={}
    for c in CL:
        with tempfile.TemporaryDirectory(prefix='normal-maps-',dir=s.folder) as temp:
            maps,rows,q99=map_class(s,net,c,Path(temp),keep_native=cal)
            if cal:
                cuts,k=p.normal_cuts(q99,maps)
                summary[c]=dict(cuts=cuts,K=k,native_P99=q99,strict_counts={
                    m:int((maps['B' if m=='Bcal' else m]>t).sum()) for m,t in cuts.items()})
            else:
                cuts=prev['classes'][c]['cuts']
                dev[c]={m:p.object_risk(maps['B' if m=='Bcal' else m],t) for m,t in cuts.items()}
                summary[c]={'risk':dev[c]}
            totals[c]={k:float(np.mean([row[k] for row in rows])) for k in rows[0] if k not in ('i','j')}
            del maps
    ruling=p.gate(dev,CL) if not cal else None
    status='PASS' if cal else ruling['verdict']
    return dict(verdict=status,classes=summary,diagnostics=totals,decision=ruling,**s.evidence())


def freezerecord(s):
    receipts={k:dict(path=STATES[role]+'/receipt.json',sha256=sha(inside(s.root,STATES[role],'receipt.json')))
        for k,role in [('fit','fit'),('cal','calibration'),('dev','development'),('probe','probe')]}
    cal=s.prev('calibration');dev=s.prev('development');s.prev('probe');s.prev('fit')
    cuts={c:{m:float(cal['classes'][c]['cuts'][m]) for m in ['A','Bcal','P','C20','R20','B40']} for c in CL}
    freeze=dict(schema='task023-scoring-freeze-v1',normal_gates=dev['decision']['verdict'],
        resource_probe='PASS',producer_commit_sha=s.producer,backbone=CFG['model'],geometry=[12,224,224],
        map_resize='bilinear',mask_resize='nearest',receipts=receipts,cuts=cuts,
        score_attempt_dir='score',score_budget_seconds=CFG['compute_plan']['stage_cap_hours']['score']*3600)
    save(s.root/'freeze.json',freeze)
    rec=dict(schema='task023-public-normal-freeze-v1',release=CFG['release'],producer_commit_sha=s.producer,
       verdict='PASS',freeze_sha256=sha(s.root/'freeze.json'),
       private_state_root_sha256=digest(str(s.root).encode()),receipt_sha256={k:r['sha256'] for k,r in receipts.items()},
       seen_inputs_opened=False,existing_test_attempts=0)
    save(s.root/'normal-freeze.public.json',rec)
    return rec
