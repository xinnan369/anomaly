"""TASK-022 provenance-limited NORMAL ONLY preparatory lane.
Never creates normal.json, normal-freeze.json, or any public-test/prediction state.
Calls immutable scientific functions. Each class is an independent sealed normal-only unit.
"""
import argparse, hashlib, importlib.metadata, json, os, shutil, subprocess, sys, time
from pathlib import Path
from datetime import datetime, timezone

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for p in ('repo','job','upstream','weights','pause-marker'):a.add_argument('--'+p,type=Path,required=True)
    a.add_argument('--available-seconds',type=int,default=21600)
    o=a.parse_args()
    repo=o.repo.resolve(strict=True);job=o.job.resolve(strict=True);root=(job/'normal_rgb_only').resolve(strict=True);out=job/'preparatory_fit'
    sys.path.insert(0,str(repo))
    import numpy as np
    from tools.task022 import io,normal as n, design as d
    from tools.task022.inference import network,build
    from tools.task022.statistics import ap,metrics,bootstrap,direct_ap
    from tools.comprehensive.offline import enable_offline
    enable_offline()
    require=d.require;code=io.frozen()
    require(io.ROOT.resolve()==repo and code=='7bb7b45beeed80689a6a74751a0d9d2b4564d903','wrong protocol')
    require(root.is_relative_to(job) and not root.is_relative_to(repo),'bad source location')
    verify=io.read(job/'normal-extraction-summary.json')
    require(verify['status']=='PASS_NORMAL_ONLY_CUSTODY_PREPARATION' and verify['normal_files']==66000 and verify['audited_normal_specimens']==11000 and verify['duplicates']==0 and verify['raw_whole_archive_hashes_match']==10,'normal custody incomplete')
    require(verify['public_rgb_members_extracted']==verify['private_members_extracted']==verify['public_mask_or_label_members_extracted']==0,'forbidden payload')
    # Audit the role folders as a closed allowlist without traversing any other member paths.
    require({p.name for p in root.iterdir()}==set(d.CLASSES),'only canonical class roots allowed')
    for c in d.CLASSES:
        cdir=root/c
        require(not cdir.is_symlink() and {p.name for p in cdir.iterdir()}=={'train','val'},'non-normal directory')
        for r in ('train','val'):
            rdir=cdir/r
            require(not rdir.is_symlink() and {p.name for p in rdir.iterdir()}=={'data'},'non-normal data folder')
    sourcehash=io.sha(job/'normal-extraction-summary.json')
    private_hashes={c:io.sha(job/(c+'.normal-private.json')) for c in d.CLASSES}
    readback_path=job/'native-normal-readback-summary.json'
    rb=io.read(readback_path);rb_sha=io.sha(readback_path)
    require(rb['status']=='PASS_ALL_NORMAL_RGB_READBACK' and rb['all_hashes_match'] and rb['normal_files']==66000 and rb['normal_specimens']==11000 and rb['extraction_sha256']==sourcehash and rb['private_manifests_digest']==io.digest(private_hashes) and rb['test_members_opened']==0,'independent native readback insufficient')
    require(set(rb['classes'])==set(d.CLASSES) and all(rb['classes'][c]['private_manifest_sha256']==private_hashes[c] and rb['classes'][c]['files']==6600 for c in d.CLASSES),'native class digests mismatch')
    def equivalent_members(c):
        m=io.read(job/(c+'.normal-private.json'))
        rows={role:io.members(root,c,role) for role in ('train','val')}
        rec={role:{v['id']:[v['lights'][str(i)] for i in range(6)] for v in m['rows'][role].values()} for role in ('train','val')}
        for role in rows:
            expect={int(k):v['id'] for k,v in m['rows'][role].items()}
            require(rows[role]==expect,'actual normal RGB membership differs from native readback')
        pick=d.split(c,list(rows['train']),list(rows['val']))
        pick={k:[rows['train' if k=='reference' else 'val'][i] for i in v] for k,v in pick.items()}
        return rec,pick
    # First class completed the original unoptimized WSL n.gather. Verify exact identity and order equality
    # with independent native full-file readback and actual current filename enumeration.
    first=d.CLASSES[0]
    require((out/first/'sealed-preparatory.json').is_file(),'first full original-gather class must be sealed first')
    rec0,pick0=equivalent_members(first)
    old0=io.read(out/first/'normal-identities.private.json')
    require(old0==dict(records=rec0,roles=pick0),'native equivalent gather disagrees with frozen WSL gather')
    event_equivalence=dict(status='PASS_NATIVE_READBACK_EQUIVALENCE',readback_sha256=rb_sha,first_class=first,identities=1100,files=6600,selection_counts={k:len(v) for k,v in pick0.items()},actual_selected_input_bytes_rehashed_in_frozen_load_imgs=True)
    q=out/'native-gather-equivalence.json'
    if q.exists():require(io.read(q)==event_equivalence,'equivalence record changed')
    else:io.write(q,event_equivalence)
    contract=dict(scope='NORMAL_ONLY_PROVENANCE_LIMITED_NOT_FORMAL_FREEZE',protocol_commit=code,repo_at_run=io.git('rev-parse','HEAD'),
                  extraction_sha256=sourcehash,private_manifests_digest=io.digest(private_hashes),
                  expected_coverage=[180,500,500],formal_public_test_authorized=False,
                  source_revision='8 pinned HF mirror snapshots + 2 repeated official provider copies; exact published cache SHA; no authoritative equality claimed for mirror bytes',
                  rights_record='Author official project and README invite research use and citation; download documentation specifies fit and validation. Only local academic research; no data redistribution.')
    if not out.exists():
        out.mkdir();io.write(out/'contract.json',contract)
    else:
        require(io.read(out/'contract.json')==contract,'same contract required to resume')
    def event(kind,**kw):print(json.dumps(dict(event=kind,utc=datetime.now(timezone.utc).isoformat(),**kw),allow_nan=False),flush=True)
    def sample():
        return list(map(int,subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0].split(',')))
    def pause():return o.pause_marker.exists()
    def available():
        vals=[]
        for _ in range(15):
            if pause():return None
            vals.append(sample())
            if len(vals)>=3 and min(v[0] for v in vals[-3:])>=9216 and max(v[1] for v in vals[-3:])<=60:return vals
            time.sleep(2)
        return None
    def rss():return round(n.rss()/2**20,2)
    # Reconstitute global six-observation identity set from custody manifests to ensure no class/split overlap.
    registry=set(); selections={}
    for c in d.CLASSES:
        m=io.read(job/(c+'.normal-private.json'));rows=m['rows']
        require(set(rows)=={'train','val'},'non-normal roles')
        for role in rows:
            for key,row in rows[role].items():io.add_identity(registry,[row['lights'][str(i)] for i in range(6)])
        pick=d.split(c,[int(z) for z in rows['train']],[int(z) for z in rows['val']])
        require(pick==m['selected'],'membership changed after custody')
        selections[c]=pick
    require(len(registry)==11000,'global identity registry invalid')
    complete={};total_time=time.monotonic()
    for c in d.CLASSES:
        cd=out/c;receipt=cd/'sealed-preparatory.json'
        if receipt.is_file():
            old=io.read(receipt)
            require(old['contract_digest']==io.digest(contract) and all(io.sha(cd/p)==h for p,h in old['artifacts'].items()),'sealed class mismatch')
            complete[c]=old['public_summary'];continue
        require(not cd.exists(),'unsealed partial state: do not overwrite')
    if len(complete)==10:
        event('ALREADY_COMPLETE',classes=10);return
    if pause():event('PAUSED_BEFORE_CUDA',classes=len(complete));return
    samples=available()
    if samples is None:event('DEFER_GPU_BUSY_OR_PAUSE',classes=len(complete));return
    import torch
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.cuda.reset_peak_memory_stats()
    net=network(o.upstream,o.weights)
    versions={p:importlib.metadata.version(p) for p in ('torch','torchvision','numpy','pillow','adeval','scipy','pyyaml')}
    event('CUDA_NORMAL_ONLY_READY',gpu=torch.cuda.get_device_name(),remaining=10-len(complete),resource_samples=samples)
    for c in d.CLASSES:
        if c in complete:continue
        if pause():
            event('PAUSED_AT_CLASS_BOUNDARY',classes=len(complete));return
        quiet=available()
        if quiet is None: event('DEFER_GPU_BUSY_OR_PAUSE',classes=len(complete));return
        require(shutil.disk_usage(job).free>n.DISK_FLOOR,'inadequate remaining state disk')
        require(time.monotonic()-total_time<o.available_seconds,'normal-only time window expired')
        cd=out/c;cd.mkdir();io.write(cd/'started-preparatory.json',dict(category=c,contract_digest=io.digest(contract),native_gather_equivalence_sha256=io.sha(out/'native-gather-equivalence.json'),utc=datetime.now(timezone.utc).isoformat()))
        try:
            t=time.monotonic();rec,pick=equivalent_members(c)
            custody=io.read(job/(c+'.normal-private.json'))
            for role in rec:
                expected={v['id']:[v['lights'][str(i)] for i in range(6)] for v in custody['rows'][role].values()}
                require(rec[role]==expected,'extracted RGB differs from custody digests')
            for k,vals in selections[c].items():
                role='train' if k=='reference' else 'val'
                require(pick[k]==[custody['rows'][role][str(i)]['id'] for i in vals],'role selection drift')
            io.write(cd/'normal-identities.private.json',dict(records=rec,roles=pick))
            event('NORMAL_CLASS_IDENTITIES_VERIFIED',category=c,files=6600,seconds=round(time.monotonic()-t,2),io_variant='independently native all-file readback + current frozen membership and frozen actual load_imgs verification',native_readback_sha256=rb_sha)
            t0=time.monotonic();banks,scales,design,bank_art=build(net,root,c,[(s,rec['train'][s]) for s in pick['reference']],cd/'bank')
            bank_time=time.monotonic()-t0
            event('NORMAL_CLASS_REFERENCE_FIT',category=c,reference=18,loo=17,seconds=round(bank_time,2),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,2))
            pc={m:[] for m in d.METHODS};dev_areas={m:[] for m in d.METHODS};cs=None;cal_sorted={m:[] for m in d.METHODS};cal_areas={};qtime=[];tq=time.monotonic()
            for stage in ('calibration','development'):
                for j,s in enumerate(pick[stage]):
                    require(time.monotonic()-total_time<o.available_seconds,'normal-only time window expired')
                    tq0=time.monotonic();first=not (out/'normal-resource-probe.json').exists() and stage=='calibration' and j==0
                    maps,_=n.peritem(net,root,c,'val',s,rec['val'][s],banks,scales,design,first)
                    qtime.append(time.monotonic()-tq0)
                    if first:
                        # Frozen resource probe on the actual NORMAL query copied to synthetic labels.
                        z=np.stack([maps['A6'],maps['A6']]);mask=np.zeros(z.shape,bool);mask[1,100:104,100:104]=True
                        mt=time.monotonic();met,_=metrics(z,mask,np.array([0,1]),float(np.max(z)),np.ones((1,2),np.int32));require(met['aupro']['status']=='OK','ADEval backend');mt=time.monotonic()-mt
                        z50=np.broadcast_to(maps['A6'],(50,224,224));lab=np.repeat([0,1],25);m50=np.zeros(z50.shape,bool)
                        for k in range(25,50):
                            y=(7*k)%174;x=(13*k)%174;m50[k,y:y+32,x:x+32]=True
                        bt=time.monotonic();ap(z50,m50,bootstrap(c,lab,256));bt=time.monotonic()-bt
                        dt=time.monotonic();direct_ap(z50,m50);dt=time.monotonic()-dt
                        gpu=sample()
                        probe=dict(status='REAL_NORMAL_ONLY_RESOURCE_PROBE_PREPARATORY',class_reference=18,class_loo=17,normal_queries=1,bank_seconds=bank_time,query_all_directions_seconds=qtime[0],ADEval_on_copied_normal_and_synthetic_mask_seconds=mt,bootstrap256_synthetic_mask_seconds=bt,direction_ap_synthetic_mask_seconds=dt,
                                   estimated_normal_fit_and_queries_only_seconds=10*(bank_time+100*qtime[0]),measurement_scope='first real normal specimen; projected normal stage only, not isolated latency, not formal test or full bootstrap',torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2),torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),rss_peak_mib=rss(),disk_free_bytes=shutil.disk_usage(job).free,device_freeMiB_util=gpu,packages=versions)
                        io.write(out/'normal-resource-probe.json',probe);event('REAL_NORMAL_RESOURCE_PROBE',**probe)
                    if stage=='calibration':
                        for m in d.METHODS:pc[m].append(n.p99(maps[m]));cal_sorted[m].append(np.sort(maps[m],axis=None))
                    else:
                        for m in d.METHODS:dev_areas[m].append(int(np.sum(maps[m]>cs[m])))
                        require(dev_areas['A6'][-1]==dev_areas['P12'][-1],'P12 area')
                    if (j+1)%10==0:
                        event('NORMAL_PROGRESS',category=c,stage=stage,count=j+1,elapsed_s=round(time.monotonic()-tq,2),mean_query_s=round(float(np.mean(qtime)),3),gpu=sample())
                if stage=='calibration':
                    cs={m:n.risk(v) for m,v in pc.items()};require(cs['A6']==cs['P12'],'P12 cut mismatch');cs['P12']=cs['A6']
                    cal_areas={m:[int(v.size-np.searchsorted(v,cs[m],side='right')) for v in cal_sorted[m]] for m in d.METHODS}
                    require(cal_areas['A6']==cal_areas['P12'],'P12 calibration area');cal_sorted.clear()
            summary=dict(category=c,fit_loo=18,fit_ref_per_loo=17,calibration=50,development=50,design=design,gammas=scales,cuts=cs,calibration_item_p99=pc,calibration_alarm_pixels=cal_areas,development_alarm_pixels=dev_areas,development_pixels_per_item=224**2,bank_seconds=bank_time,normal_score_seconds=time.monotonic()-tq,mean_query_s=float(np.mean(qtime)),peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
            io.write(cd/'item-statistics.private.json',summary)
            for field in ('calibration_item_p99','calibration_alarm_pixels','development_alarm_pixels'):
                summary[field]={m:dict(n=len(v),minimum=float(np.min(v)),median=float(np.median(v)),maximum=float(np.max(v)),mean=float(np.mean(v))) for m,v in summary[field].items()}
            artifacts={f'bank/{k}':v for k,v in bank_art.items()}
            for name in ('started-preparatory.json','normal-identities.private.json','item-statistics.private.json'):artifacts[name]=io.sha(cd/name)
            io.write(cd/'sealed-preparatory.json',dict(status='SEALED_PREPARATORY_NORMAL_ONLY',contract_digest=io.digest(contract),public_summary=summary,artifacts=artifacts))
            complete[c]=summary;del banks
            torch.cuda.empty_cache();event('NORMAL_CLASS_COMPLETE',category=c,complete_classes=len(complete),elapsed_s=round(time.monotonic()-total_time,2))
        except Exception as e:
            io.write(cd/'failure-preparatory.json',dict(exception=type(e).__name__,reason=str(e),scope='normal only'));raise
    io.write(out/'all-classes-preparatory-summary.json',dict(status='PASS_PREPARATORY_NORMAL_ONLY_NOT_FORMAL_FREEZE',contract=contract,classes=complete,counts=[180,500,500],native_readback_sha256=rb_sha,native_gather_equivalence=event_equivalence,test_specimens_opened=0,formal_normal_freeze_created=False,versions=versions))
    event('COMPLETE_PREPARATORY_NORMAL_ONLY',classes=len(complete),formal_public_test_authorized=False)
if __name__=='__main__':main()
