"""Resume the failed first NORMAL ONLY class from original bank. Never re-encode the whole bank.
The failure was a synthetic-mask ADEval canary, not the reference fit; retain all originals.
"""
import argparse, json, sys, time, subprocess, shutil, importlib.metadata
from pathlib import Path
from datetime import datetime,timezone
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for p in ('repo','job','upstream','weights','diagnostic','pause-marker'):a.add_argument('--'+p,type=Path,required=True)
    o=a.parse_args();repo=o.repo.resolve(strict=True);job=o.job.resolve(strict=True);sys.path.insert(0,str(repo))
    import numpy as np
    from tools.task022 import io,normal as n, design as d
    from tools.task022.inference import network,load_imgs,features,unit,gamma,match
    from tools.task022.statistics import metrics,ap,bootstrap,direct_ap
    from tools.comprehensive.offline import enable_offline
    enable_offline();code=io.frozen();require=d.require
    out=job/'preparatory_fit';root=job/'normal_rgb_only';c=d.CLASSES[0];cd=out/c
    require(not (cd/'sealed-preparatory.json').exists() and not (cd/'recovery-started.json').exists(),'preserve prior state')
    oldfailure=io.read(cd/'failure-preparatory.json')
    require(oldfailure==dict(exception='ValueError',reason='ADEval backend',scope='normal only'),'unexpected original failure')
    diag=io.read(o.diagnostic)
    require(diag['synthetic_only'] and diag['zero_reference']==diag['zero_histogram_integral']==diag['constructive_abs_difference']==0 and diag['constructive_metric_status']=='OK' and not diag['formulas_changed'],'synthetic diagnosis insufficient')
    co=io.read(out/'contract.json');require(co['protocol_commit']==code and co['repo_at_run']==io.git('rev-parse','HEAD') and not co['formal_public_test_authorized'],'wrong contract')
    rbp=job/'native-normal-readback-summary.json';rb=io.read(rbp)
    require(rb['status']=='PASS_ALL_NORMAL_RGB_READBACK' and rb['normal_files']==66000 and rb['normal_specimens']==11000 and rb['private_manifests_digest']==co['private_manifests_digest'] and rb['extraction_sha256']==co['extraction_sha256'] and rb['test_members_opened']==0,'native readback gate')
    rec=io.read(cd/'normal-identities.private.json'); oldpick=rec['roles'];rec=rec['records']
    rows={role:io.members(root,c,role) for role in ('train','val')}
    pick=d.split(c,list(rows['train']),list(rows['val']));pick={k:[rows['train' if k=='reference' else 'val'][i] for i in v] for k,v in pick.items()}
    custody=io.read(job/(c+'.normal-private.json'))
    expected={r:{v['id']:[v['lights'][str(i)] for i in range(6)] for v in custody['rows'][r].values()} for r in ('train','val')}
    require(rec==expected and pick==oldpick and all(rows[r]=={int(k):v['id'] for k,v in custody['rows'][r].items()} for r in rows),'original fresh normal gather and native readback disagree')
    def ev(kind,**kw):print(json.dumps(dict(event=kind,utc=datetime.now(timezone.utc).isoformat(),**kw),allow_nan=False),flush=True)
    ev('ORIGINAL_GATHER_NATIVE_READBACK_EQUIVALENCE',category=c,files=6600,specimens=1100)
    def sample():
        return list(map(int,subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0].split(',')))
    vals=[]
    for _ in range(15):
        if o.pause_marker.exists():ev('PAUSED_BEFORE_RECOVERY');return
        vals.append(sample())
        if len(vals)>=3 and min(v[0] for v in vals[-3:])>=9216 and max(v[1] for v in vals[-3:])<=60:break
        time.sleep(2)
    else:ev('DEFER_RECOVERY_GPU_BUSY');return
    require(shutil.disk_usage(job).free>n.DISK_FLOOR,'disk floor')
    bank_files={p:cd/'bank'/(p+'.npy') for p in d.PHASES}
    bank_sha={p:io.sha(f) for p,f in bank_files.items()}
    io.write(cd/'recovery-started.json',dict(scope='PREPARATORY_NORMAL_RESOURCE_CANARY_RECOVERY_ONLY',original_failure_sha256=io.sha(cd/'failure-preparatory.json'),native_readback_sha256=io.sha(rbp),synthetic_diagnostic_sha256=io.sha(o.diagnostic),bank_sha256_before_recovery=bank_sha,original_genealogy='Retained original gather and first reference encoding; no rebuild',utc=datetime.now(timezone.utc).isoformat()))
    try:
        import torch
        torch.cuda.set_per_process_memory_fraction(.25);torch.cuda.reset_peak_memory_stats()
        net=network(o.upstream,o.weights)
        versions={p:importlib.metadata.version(p) for p in ('torch','torchvision','numpy','pillow','adeval','scipy','pyyaml')}
        banks={};scales={};maps={};check={};t0=time.monotonic()
        reduced_rows=[pick['reference'][0],pick['reference'][-1]]
        ims=[load_imgs(root,c,'train',s,rec['train'][s])[0] for s in reduced_rows]
        shapes=((32,32),(32,31),(31,32),(31,31))
        for p,(hh,ww) in zip(d.PHASES,shapes,strict=True):
            b=np.load(bank_files[p],allow_pickle=False);require(b.shape==(18,6,hh,ww,768) and b.dtype==np.float16 and np.isfinite(b).all(),'invalid original bank')
            for i,im in zip((0,17),ims,strict=True):
                fresh=features(net,im,p);require(np.array_equal(fresh,b[i]),'retained frozen reference independent feature spot-check differed')
            v=unit(b);scales[p]=gamma(v);maps[p],_=match(v,v,scales[p],True);banks[p]=b;check[p]=2
        arr=np.stack([np.stack([np.stack([d.align(maps[p][i,l-1],p) for p in d.PHASES]) for l in d.LAMPS]) for i in range(18)])
        design=d.make(c,d.paircost(d.w_effect(arr)));del maps,arr
        recovery_bank_time=time.monotonic()-t0
        require(all(io.sha(bank_files[p])==bank_sha[p] for p in d.PHASES),'original bank modified')
        io.write(cd/'recovered-design.json',dict(design=design,gammas=scales,original_bank_sha256=bank_sha,spotchecked_reference_images_per_phase=check,actual_reference_samples_in_original_bank=18,recovery_seconds=recovery_bank_time,reference_reencoded_only_for_spotcheck=48,original_bank_reencoded=False))
        ev('ORIGINAL_REFERENCE_BANK_RESTORED',category=c,loo_reference=18,spotchecks=48,seconds=round(recovery_bank_time,2))
        pc={m:[] for m in d.METHODS};dev_areas={m:[] for m in d.METHODS};cs=None;cal_sorted={m:[] for m in d.METHODS};cal_areas={};qtime=[];tq=time.monotonic()
        for stage in ('calibration','development'):
            for j,s in enumerate(pick[stage]):
                first=stage=='calibration' and j==0;t=time.monotonic()
                pred,_=n.peritem(net,root,c,'val',s,rec['val'][s],banks,scales,design,first)
                qtime.append(time.monotonic()-t)
                if first:
                    # Constructive synthetic-positive fixture only; does not alter normal A6 image,
                    # thresholds, metrics implementation, or real label evaluation.
                    z=np.stack([pred['A6'],pred['A6']]);mask=np.zeros(z.shape,bool);mask[1].flat[int(np.argmax(z[1]))]=True
                    mt=time.monotonic();met,_=metrics(z,mask,np.array([0,1]),float(np.max(z)),np.ones((1,2),np.int32));require(met['aupro']['status']=='OK',f"constructive ADEval canary: {met['aupro']}");mt=time.monotonic()-mt
                    z50=np.broadcast_to(pred['A6'],(50,224,224));lab=np.repeat([0,1],25);m50=np.zeros(z50.shape,bool)
                    for k in range(25,50):
                        y=(7*k)%174;x=(13*k)%174;m50[k,y:y+32,x:x+32]=True
                    bt=time.monotonic();ap(z50,m50,bootstrap(c,lab,256));bt=time.monotonic()-bt
                    dt=time.monotonic();direct_ap(z50,m50);dt=time.monotonic()-dt
                    prep_probe=dict(status='REAL_NORMAL_ONLY_RESOURCE_PROBE_PREPARATORY_WITH_CONSTRUCTIVE_SYNTHETIC_MASK',reference=18,loo=17,normal_queries=1,original_reference_bank_seconds=24.26,
                                    recovered_gamma_loo_and_reference_spotcheck_seconds=recovery_bank_time,query_all_directions_seconds=qtime[0],ADEval_on_copied_normal_and_constructive_one_pixel_synthetic_mask_seconds=mt,
                                    AP256_draws_normal_repeat_synthetic_masks_seconds=bt,direction_ap_synthetic_mask_seconds=dt,estimated_normal_fit_and_queries_seconds=10*(24.26+100*qtime[0]),
                                    changed_only='artificial resource mask: deterministic first argmax; no scientific formula changed; original failure retained; true zero official metric remains blocked until resolution',
                                    torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2),torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                                    normal_stage_RSS_peak_mib=round(n.rss()/2**20,2),disk_free_bytes=shutil.disk_usage(job).free,device_freeMiB_util=sample(),packages=versions)
                    io.write(out/'normal-resource-probe.json',prep_probe);ev('REAL_NORMAL_RESOURCE_PROBE_RECOVERED',**prep_probe)
                if stage=='calibration':
                    for m in d.METHODS:pc[m].append(n.p99(pred[m]));cal_sorted[m].append(np.sort(pred[m],axis=None))
                else:
                    for m in d.METHODS:dev_areas[m].append(int(np.sum(pred[m]>cs[m])))
                    require(dev_areas['A6'][-1]==dev_areas['P12'][-1],'P12 area')
                if (j+1)%10==0:ev('NORMAL_PROGRESS',category=c,stage=stage,count=j+1,elapsed_s=round(time.monotonic()-tq,2),mean_query_s=round(float(np.mean(qtime)),3),gpu=sample())
            if stage=='calibration':
                cs={m:n.risk(v) for m,v in pc.items()};require(cs['A6']==cs['P12'],'P12 cut');cs['P12']=cs['A6']
                cal_areas={m:[int(v.size-np.searchsorted(v,cs[m],side='right')) for v in cal_sorted[m]] for m in d.METHODS}
                require(cal_areas['A6']==cal_areas['P12'],'P12 cal area');cal_sorted.clear()
        summary=dict(category=c,fit_loo=18,fit_ref_per_loo=17,calibration=50,development=50,design=design,gammas=scales,cuts=cs,calibration_item_p99=pc,calibration_alarm_pixels=cal_areas,development_alarm_pixels=dev_areas,development_pixels_per_item=224**2,bank_seconds=24.26,
                     recovered_gamma_loo_and_spotcheck_seconds=recovery_bank_time,normal_score_seconds=time.monotonic()-tq,mean_query_s=float(np.mean(qtime)),peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
        io.write(cd/'item-statistics.private.json',summary)
        for field in ('calibration_item_p99','calibration_alarm_pixels','development_alarm_pixels'):
            summary[field]={m:dict(n=len(v),minimum=float(np.min(v)),median=float(np.median(v)),maximum=float(np.max(v)),mean=float(np.mean(v))) for m,v in summary[field].items()}
        artifacts={f'bank/{p}.npy':h for p,h in bank_sha.items()}
        for name in ('started-preparatory.json','normal-identities.private.json','failure-preparatory.json','recovery-started.json','recovered-design.json','item-statistics.private.json'):artifacts[name]=io.sha(cd/name)
        require(all(io.sha(cd/p)==h for p,h in artifacts.items()),'original artifact changed')
        io.write(cd/'sealed-preparatory.json',dict(status='SEALED_PREPARATORY_NORMAL_ONLY',contract_digest=io.digest(co),public_summary=summary,artifacts=artifacts))
        ev('FIRST_CLASS_COMPLETE_PREPARATORY_RECOVERED',category=c,complete_classes=1,formal_test_access=0)
    except Exception as e:
        io.write(cd/'recovery-failure.json',dict(exception=type(e).__name__,reason=str(e),scope='normal only'));raise
if __name__=='__main__':main()
