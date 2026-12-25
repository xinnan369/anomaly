"""One-shot public RGB only. No imports from score.py, no label/mask file access."""
import argparse,time,shutil
from pathlib import Path
import numpy as np
from . import io,custody
from .design import ALL,CLASSES,PHASES,METHODS,allocations,f24,render,require
from .inference import network,load_imgs,native,diagnostics
def verify_class(folder,code,normal_hash,c):
    meta=io.read(folder/"seal.json")
    require(meta["class"]==c and meta["code"]==code and meta["normal_sha256"]==normal_hash and len(meta["rows"])==50,"prediction seal mismatch")
    require(meta["sealed_names"]==list(METHODS)+[f"pair{i:02}" for i in range(8)]+[f"random{i:02}" for i in range(20)],"incomplete methods")
    require(len({x["sid"] for x in meta["rows"]})==50 and len({x["file"] for x in meta["rows"]})==50,"prediction identities")
    for row in meta["rows"]:
        require(io.sha(io.below(folder,row["file"]))==row["sha256"],"sealed predictions changed")
    return meta
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("dataset","state","binding","upstream","weights"): a.add_argument("--"+n,type=Path,required=True)
    opt=a.parse_args(argv);root,state=io.workspace(opt.dataset,opt.state);code=io.frozen()
    normal,r=io.normal_guard(state,code); io.healthy(state,normal)
    require(normal["dataset_path_digest"]==io.state_id(root) and normal["release_digest"]==io.digest(io.release(opt.binding)),"dataset rebound")
    require(all(v["cuts"] and v["design"]["category"]==c for c,v in normal["categories"].items()) and set(normal["categories"])==set(CLASSES),"normal freeze incomplete")
    dest=state/"public-prediction"
    if dest.exists():
        for c in CLASSES:
            folder=dest/c
            require(not folder.is_dir() or (folder/"seal.json").is_file(),"BLOCKED_INTERRUPTED no restart of an unsealed class")
    rgb=custody.rgb_guard(root,state,normal,r,code)
    dest.mkdir(exist_ok=True)
    nh=r["normal_sha256"]; startfile=dest/"attempt.json"; start=time.monotonic()
    if not startfile.exists(): io.marked(startfile,dict(code=code,normal=nh))
    require(io.read(startfile)==dict(code=code,normal=nh),"other one-shot attempt")
    registry=set(normal["identity_fingerprints"]); seals={}; used_seconds=0.
    net=None
    for c in CLASSES:
        folder=dest/c
        if folder.is_dir():
            require((folder/"seal.json").is_file(),"BLOCKED_INTERRUPTED no restart of an unsealed class")
            seal=verify_class(folder,code,nh,c); used_seconds+=seal["duration_seconds"]
            for row in seal["rows"]: io.add_identity(registry,row["rgb_sha256"])
            seals[c]=io.sha(folder/"seal.json");continue
        if net is None: net=network(opt.upstream,opt.weights)
        require(used_seconds+(time.monotonic()-start)<normal["remaining_seconds"],"BLOCKED_RESOURCE before next class")
        require(shutil.disk_usage(state).free>2*2**30,"BLOCKED_RESOURCE prediction storage")
        folder.mkdir(exist_ok=False)
        io.marked(folder/"started.json",dict(code=code,normal=nh,category=c)); t=time.monotonic()
        try:
            groups=io.members(root,c,"test_public")
            require(set(groups.values())==set(rgb["classes"][c]),"RGB custody membership changed")
            des=normal["categories"][c]["design"]; scales=normal["categories"][c]["gammas"]
            banks={p:np.load(io.below(state,c,"bank",p+".npy"),allow_pickle=False,mmap_mode="r") for p in PHASES}
            rows=[]
            for j,sid in enumerate(groups.values()):
                require(used_seconds+(time.monotonic()-start)<normal["remaining_seconds"],"BLOCKED_RESOURCE prediction deadline")
                hs=io.images_digest(root,c,"test_public",sid)
                require(hs==rgb["classes"][c][sid]["light_sha256"],"RGB custody payload changed")
                io.add_identity(registry,hs)
                im,shape=load_imgs(root,c,"test_public",sid,hs)
                raw,avg=native(net,im,banks,scales)
                maps=render(raw,avg,des);diag=diagnostics(raw,avg,maps,des)
                ff=f24(raw)
                require(len(maps)==34 and all(v.shape==(224,224) and v.dtype==np.float32 and np.isfinite(v).all() for v in maps.values()),"invalid prediction")
                file=folder/f"sealed-{j:02}.npz"
                with file.open("xb") as f: np.savez(f,**maps,**{f"n{i}{p}":raw[i,p] for i,p in ALL},F24=ff,O_mean=avg)
                rows.append(dict(sid=sid,rgb_sha256=hs,shape=shape,file=file.name,sha256=io.sha(file),diagnostics=diag))
            names=list(METHODS)+[f"pair{i:02}" for i in range(8)]+[f"random{i:02}" for i in range(20)]
            io.write(folder/"seal.json",dict(code=code,normal_sha256=nh,**{"class":c},rows=rows,
                sealed_names=names,actual_query_encodings=24*len(rows),duration_seconds=time.monotonic()-t))
            seals[c]=io.sha(folder/"seal.json")
            print(f"SEALED {c} {len(seals)}/10; 50 specimens",flush=True)
        except Exception as e:
            io.write(folder/"failure.json",dict(exception=type(e).__name__,reason=str(e)));raise
    receipt=dict(code=code,normal=nh,seals=seals,public_items=500,actual_query_encodings=12000)
    if (dest/"complete.json").exists(): require(io.read(dest/"complete.json")==receipt,"completion drift")
    else:io.write(dest/"complete.json",receipt)
    print("ALL_10_CLASSES_SEALED; scoring may now read matching test_public labels")
if __name__=="__main__": main()
