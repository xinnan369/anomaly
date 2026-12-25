"""Bounded integration canary for TASK-022. Never accepts or accesses a real dataset."""
import argparse, hashlib, importlib.metadata, json, os, resource, subprocess, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("repo","upstream","weights"): parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    sys.path.insert(0,str(opt.repo.resolve()))
    from tools.task022 import design as d, inference as inf, io, statistics as st
    from tools.comprehensive.offline import enable_offline
    enable_offline()
    assert io.ROOT.resolve()==opt.repo.resolve()
    commit=io.git("rev-parse","HEAD")
    pin=io.frozen()
    def sample():
        exe="/usr/lib/wsl/lib/nvidia-smi"
        return list(map(int,subprocess.check_output([exe,"--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()[0].split(",")))
    # Gate goes before CUDA/context creation; do not enter a GPU already continuously busy.
    before=[]
    for _ in range(12):
        before.append(sample())
        if len(before)>=3 and min(z[0] for z in before[-3:])>=8192 and max(z[1] for z in before[-3:])<=45: break
        time.sleep(2)
    if len(before)<3 or min(z[0] for z in before[-3:])<8192 or max(z[1] for z in before[-3:])>45:
        raise RuntimeError("DEFER_SYNTHETIC_PROBE_GPU_BUSY: no three quiet samples")
    avail=int(next(z.split()[1] for z in Path("/proc/meminfo").read_text().splitlines() if z.startswith("MemAvailable:")))*1024
    if avail<3*2**30: raise RuntimeError("DEFER_SYNTHETIC_PROBE_LOW_RAM")
    import torch
    torch.cuda.set_per_process_memory_fraction(.125)
    torch.cuda.reset_peak_memory_stats()
    net=inf.network(opt.upstream,opt.weights)
    ts=time.monotonic(); u=[]
    with tempfile.TemporaryDirectory(prefix="task022-generated-only-") as tmp:
        root=Path(tmp); c=d.CLASSES[0]; sid="00000"; folder=root/c/"train"/"data";folder.mkdir(parents=True)
        yy,xx=np.mgrid[:256,:320].astype(np.uint32)
        for i in range(6):
            arr=np.stack(((xx*(i+1)+yy)%256,(yy*(i+2)+xx//3)%256,((xx^yy)+23*i)%256),axis=-1).astype(np.uint8)
            Image.fromarray(arr).save(folder/(sid+"_image_"+str(i)+".png"))
        hs=io.images_digest(root,c,"train",sid); images,size=inf.load_imgs(root,c,"train",sid,hs)
    assert size==[320,256] and len(set(hs))==6 and tuple(images.shape)==(6,3,448,448)
    banks={}; observed={}
    # 18 repeated synthetic reference entries are a shape fixture, NOT normal fit or LOO.
    for p in d.PHASES:
        v=inf.features(net,images.flip(-1),p); observed[p]=list(v.shape)
        banks[p]=np.broadcast_to(v[None],(18,*v.shape))
        torch.cuda.synchronize();u.append(sample())
        if u[-1][0]<8192: raise RuntimeError("DEFER_SYNTHETIC_PROBE_VRAM_HEADROOM")
        time.sleep(.25)
    t0=time.monotonic()
    raw,avg=inf.native(net,images,banks,{p:0.01 for p in d.PHASES})
    torch.cuda.synchronize(); native_time=time.monotonic()-t0
    assert len(raw)==24
    des=d.make(c,{k:1.0 for k in d.EDGES})
    maps=d.render(raw,avg,des,True)
    assert len(maps)==34 and all(m.shape==(224,224) and np.isfinite(m).all() for m in maps.values())
    assert np.array_equal(np.sort(maps["P12"].ravel()),np.sort(maps["A6"].ravel()))
    z=np.stack([maps["A6"]]*2);pseudo=np.zeros(z.shape,bool);pseudo[1,97:105,99:107]=1
    met,_=st.metrics(z,pseudo,np.array([0,1]),float(z.max()),np.ones((1,2),np.int32))
    assert met["aupro"]["status"]=="OK",met["aupro"]
    out=dict(status="PASS_BOUNDED_SYNTHETIC_CUDA_ONLY",utc=datetime.now(timezone.utc).isoformat(),
       repo_commit_at_run=commit,protected_implementation=pin,owner_upstream=io.git("rev-parse","HEAD",cwd=opt.upstream),
       weight_sha256=io.sha(opt.weights),gpu_name=torch.cuda.get_device_name(),torch_cuda=torch.version.cuda,
       packages={p:importlib.metadata.version(p) for p in ("torch","torchvision","pillow","numpy","scipy","adeval")},
       data_source="six deterministic arithmetic RGB PNGs generated in a new temporary directory, removed after input validation",
       generated_png_count=6,real_member_payload_reads=0,real_normal_specimens=0,public_test_specimens=0,private_test_specimens=0,real_fit_or_scoring=False,
       timings_scope="single synthetic shared-device integration canary, unrepresentative fake banks; NOT a real normal-data resource preflight, exclusive timing or runtime estimate",
       six_shapes_source_width_height=size,features_by_phase=observed,generated_reference_encodings=24,generated_query_encodings=24,
       broadcast_reference_count_each=18,measured_ff_query_seconds=round(native_time,6),ff_plus_render_and_metric_seconds=round(time.monotonic()-ts,6),
       scored_maps_shape=[34,224,224],toy_ADEval=met["aupro"]["status"],preserves_synthetic_A6_area=True,
       mem_fraction_cap=.125,gpu_initial_freeMiB_util=before,gpu_after_phase_freeMiB_util=u,
       pytorch_peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,2),pytorch_peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,2),
       wsl_process_peak_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
       scientific_conclusion="NOT_TESTED",test_authorization_consumed=False)
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__": main()
