"""Normal-only identities, reference bank, calibration, development and measured probe."""
import argparse, importlib.metadata, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from .design import CLASSES,METHODS,PHASES,render,require,split
from . import io
from .inference import network,load_imgs,build,native
BANK_BYTES=18*6*3969*768*2
PRED_BYTES=34*224*224*4+6*3969*4+3969*8+32*32*4
DISK_FLOOR=int(1.25*(10*BANK_BYTES+500*PRED_BYTES))+2*2**30
def rss():
    if os.name!="nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    import psutil
    return psutil.Process().memory_info().peak_wset
def risk(items):
    a=np.asarray(items)
    require(a.shape==(50,) and np.isfinite(a).all(),"50 normal item P99 values required")
    return float(np.quantile(a,.95,method="higher"))
def p99(z):
    return float(np.quantile(z,.99,method="higher"))
def gather(root,c,roles,registry):
    records={"train":{},"val":{}}
    for role,rows in roles.items():
        for i,sid in rows.items():
            hashes=io.images_digest(root,c,role,sid)
            io.add_identity(registry,hashes)
            records[role][sid]=hashes
    choice=split(c,list(roles["train"]),list(roles["val"]))
    pick={k:[roles["train" if k=="reference" else "val"][i] for i in v] for k,v in choice.items()}
    return records,pick
def peritem(net,root,c,role,sid,hs,banks,g,design,dirs):
    images,shape=load_imgs(root,c,role,sid,hs)
    raw,avg=native(net,images,banks,g)
    return render(raw,avg,design,directions=dirs),shape
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","state","binding","upstream","weights"): a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--max-seconds",type=float,required=True,
                   help="available wall seconds for complete remaining run; an underestimated fit does not authorize overrunning")
    opts=a.parse_args(argv);root,state=io.workspace(opts.dataset,opts.state)
    rel=io.release(opts.binding);code=io.frozen()
    require(opts.max_seconds>0 and not state.exists(),"fresh dedicated state required")
    state.mkdir(parents=True,exist_ok=False)
    io.marked(state/"normal-started.json",dict(protocol=code,release=io.digest(rel),state_id=io.state_id(state)))
    start=time.monotonic(); probe=None; registry=set(); arts={}; categories={}; export={}
    try:
        require(shutil.disk_usage(state).free>DISK_FLOOR,"BLOCKED_RESOURCE before fitting")
        net=network(opts.upstream,opts.weights)
        import torch
        dev=int(torch.cuda.current_device()); versions={p:importlib.metadata.version(p) for p in
          ("numpy","scipy","pillow","torch","torchvision","pyyaml","adeval")}
        # Original 50-bin implementation has a Linux resource dependency; probe it now, NEVER first on test.
        from tools.attribution.phase_revised_metrics import region_histograms_bound
        from .statistics import bootstrap, metrics, ap, direct_ap
        for c in CLASSES:
            roles={r:io.members(root,c,r) for r in ("train","val")}
            rec,pick=gather(root,c,roles,registry)
            file=state/c/"normal-identities.json"; io.write(file,dict(records=rec,roles=pick))
            arts[str(file.relative_to(state).as_posix())]=io.sha(file)
            t=time.monotonic(); banks,scales,design,files=build(net,root,c,[(s,rec["train"][s]) for s in pick["reference"]],state/c/"bank")
            for n,h in files.items(): arts[f"{c}/bank/{n}"]=h
            bank_time=time.monotonic()-t; pc={m:[] for m in METHODS}; dev_areas={m:[] for m in METHODS}
            cs=None; cal_sorted={m:[] for m in METHODS};cal_areas={}; elapsed_q=[]; normal_t=time.monotonic()
            for stage in ("calibration","development"):
                for j,s in enumerate(pick[stage]):
                    require(time.monotonic()-start<opts.max_seconds,"BLOCKED_RESOURCE normal-stage deadline")
                    t=time.monotonic(); ds=probe is None and j==0
                    maps,_=peritem(net,root,c,"val",s,rec["val"][s],banks,scales,design,ds)
                    elapsed_q.append(time.monotonic()-t)
                    if probe is None:
                        # Synthetic labels on two copies of NORMAL maps for metric dependency/shape/tie checks;
                        # never treated as measured localization or real label access.
                        z=np.stack([maps["A6"],maps["A6"]]); mask=np.zeros(z.shape,bool); mask[1,100:104,100:104]=True
                        pp=np.array([0,1]); weights=np.ones((1,2),np.int32)
                        metric_t=time.monotonic(); test_metrics,_=metrics(z,mask,pp,float(np.max(z)),weights); require(test_metrics["aupro"]["status"]=="OK","BLOCKED_METRIC normal-only ADEval dependency probe"); metric_t=time.monotonic()-metric_t
                        secs=time.monotonic()-start
                        sample=np.broadcast_to(maps["A6"],(50,224,224));labels=np.repeat([0,1],25)
                        pseudo=np.zeros(sample.shape,bool)
                        for k in range(25,50):
                            h=(7*k)%174;v=(13*k)%174;pseudo[k,h:h+32,v:v+32]=1
                        tboot=time.monotonic(); ap(sample,pseudo,bootstrap(c,labels,256)); tboot=time.monotonic()-tboot
                        tdir=time.monotonic();direct_ap(sample,pseudo);tdir=time.monotonic()-tdir
                        scoring_proxy=10*(6*tboot*(10000/256)+28*tdir+6*metric_t*25)
                        projected=10*secs+1499*elapsed_q[0]+scoring_proxy
                        probe=dict(normal_items_loo=18,normal_query_items=1,source="first sorted class, train and calibration only",
                           wall_seconds_observed=secs,fit_loo_seconds=bank_time,query_all_directions_seconds=elapsed_q[0],
                           metric_dependency_toy_mask_seconds=metric_t,estimated_fit_query_and_score_seconds=projected,
                           AP256_draws_normal_repeat_synthetic_masks_seconds=tboot,synthetic_direction_AP_seconds=tdir,
                           extrapolated_scoring_seconds=scoring_proxy,full_bootstrap_seconds=None,
                           projection_excludes="true positive-key density, unseen classes, actual labels, full bootstrap/I/O; no speed claim",
                           rss_peak_bytes=rss(),device=torch.cuda.get_device_name(dev),
                           cuda=torch.version.cuda,torch_gpu_peak_bytes=torch.cuda.max_memory_allocated(dev),
                           available_disk_bytes=shutil.disk_usage(state).free,state_disk_floor_bytes=DISK_FLOOR,versions=versions)
                        io.write(state/"resource-probe.json",probe)
                        require(projected<opts.max_seconds,"BLOCKED_RESOURCE projection exceeds time window")
                    if stage=="calibration":
                        for m in METHODS:
                            pc[m].append(p99(maps[m]));cal_sorted[m].append(np.sort(maps[m],axis=None))
                    else:
                        for m in METHODS: dev_areas[m].append(int(np.sum(maps[m]>cs[m])))
                        require(dev_areas["A6"][-1]==dev_areas["P12"][-1],"P12 does not retain A6 alarm area")
                if stage=="calibration":
                    cs={m:risk(v) for m,v in pc.items()};require(cs["P12"]==cs["A6"],"P12 threshold")
                    cs["P12"]=cs["A6"]
                    cal_areas={m:[int(v.size-np.searchsorted(v,cs[m],side="right")) for v in cal_sorted[m]] for m in METHODS}
                    require(cal_areas["A6"]==cal_areas["P12"],"calibration P12 area")
                    cal_sorted.clear()
            categories[c]=dict(design=design,gammas=scales,cuts=cs)
            export[c]=dict(fit_loo=18,fit_ref_per_loo=17,calibration=50,development=50,gammas=scales,
                design=design,cuts=cs,calibration_item_p99=pc,calibration_alarm_pixels=cal_areas,development_alarm_pixels=dev_areas,
                development_pixels_per_item=224**2,bank_bytes=BANK_BYTES,fit_seconds=bank_time,
                normal_score_seconds=time.monotonic()-normal_t)
            del banks
        io.write(state/"normal-item-statistics.json",export)
        arts["normal-item-statistics.json"]=io.sha(state/"normal-item-statistics.json")
        # No ordered per-item values in the repository: the split is deterministic from public IDs.
        for c,info in export.items():
            for field in ("calibration_item_p99","calibration_alarm_pixels","development_alarm_pixels"):
                info[field]={m:dict(n=len(v),minimum=float(np.min(v)),median=float(np.median(v)),
                                  maximum=float(np.max(v)),mean=float(np.mean(v))) for m,v in info[field].items()}
        arts["resource-probe.json"]=io.sha(state/"resource-probe.json")
        io.write(state/"normal.json",dict(protocol_commit=code,state_id=io.state_id(state),release_digest=io.digest(rel),
                 dataset_path_digest=io.state_id(root),public_test_exposure=rel["public_test_exposure"],artifacts=arts,
                 categories=categories,identity_fingerprints=sorted(registry),max_seconds=opts.max_seconds,
                 remaining_seconds=opts.max_seconds-(time.monotonic()-start)))
        # Copy only this sanitized receipt into the checked-out results; commit before predicting.
        io.write(state/"normal-freeze-for-commit.json",dict(protocol_commit=code,state_id=io.state_id(state),
                 normal_sha256=io.sha(state/"normal.json"),normal_role_counts=[180,500,500],categories=export,
                 resource_probe=probe,versions=versions))
        print("NORMAL_FROZEN_EXTERNALLY; commit only normal-freeze-for-commit.json as normal-freeze.json")
    except Exception as e:
        io.write(state/"normal-failure.json",dict(stage="normal",exception=type(e).__name__,reason=str(e)))
        raise
if __name__=="__main__": main()
