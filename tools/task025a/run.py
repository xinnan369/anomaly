"""Local file-backed entry point. Export aggregate tables only; cache files are private."""
import argparse, csv, hashlib, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy
from core import require, view_scores, object_scores, regions, calibrate, RULES

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
CLS, METHODS = CFG["classes"], CFG["methods"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    require(not p.exists(),"output already exists; use a new run directory")
    with p.open("x",encoding="utf-8") as f:
        json.dump(x,f,sort_keys=True,indent=2,allow_nan=False); f.write("\n")


def context(root):
    m=read(root)
    idxp,fr=Path(m["index"]),Path(m["freeze"])
    require(sha(idxp)==CFG["index"] and sha(fr)==CFG["freeze"],"index/freeze SHA")
    idx,freeze=read(idxp),read(fr)
    require(set(idx["classes"])==set(CLS) and idx["freeze_sha256"]==CFG["freeze"] and
            idx["producer_commit_sha"]==freeze["producer_commit_sha"]==CFG["producer"] and
            freeze["geometry"]==[12,224,224] and freeze["normal_gates"]=="PASS","index bindings")
    ids=[i for c in CLS for i in idx["classes"][c]["ids"]]
    require(len(ids)==699 and len(set(ids))==699,"duplicate/missing test identity")
    return m,idx,freeze,ids


def calibration(args):
    m,idx,fr,ti=context(args.manifest)
    entry=m.get("calibration_scores")
    data=None
    if entry:
        sp=Path(entry["path"]);require(sha(sp)==entry["expected_sha256"],"calibration stats seal")
        data=read(sp)
        require(data["normal_only"] is True and data["freeze_sha256"]==CFG["freeze"] and data["source_attested"] is True,"unbound calibration")
        require(set(data["class"])==set(CLS) and all(data["class"].count(c)==6 for c in CLS),"calibration class mix")
    out={}
    for method in METHODS:
        if data and method in data["normalized_D0_D3"]:
            out[method]={"status":"FIXED","thresholds":calibrate(data["normalized_D0_D3"][method],data["ids"],ti).tolist()}
        else:
            out[method]={"status":"UNAVAILABLE","reason":"No sealed 60-object calibration maps or equivalent D0-D3 object scores found; pixel cuts and strict pixel counts are insufficient."}
    proof={}
    for label,fn in m.get("calibration_receipts",{}).items():
        require(label in {"original","recovered","projection"},"unsafe receipt label")
        d=Path(fn)
        if d.stat().st_size==0:
            proof[label]={"bytes":0,"status":"EMPTY_PLACEHOLDER_NOT_USED"}; continue
        r=read(d)
        require(set(r["classes"])==set(CLS) and all("cuts" in a and "strict_counts" in a for a in r["classes"].values()),"unexpected calibration receipt")
        require(all(all(r["classes"][c]["cuts"][k]==v for k,v in fr["cuts"][c].items()) for c in CLS),"calibration/freeze mismatch")
        proof[label]={"sha256":sha(d),"retains":"per-class pixel cuts/native P99/strict counts, not candidate object scores"}
    write(args.output,{"schema":"025a-calibration-freeze-v1","created_utc":utc(),"study_freeze":CFG["freeze"],"protocol_sha256":sha(HERE/"protocol.json"),"observed_new_test_scores":False,"n_target":60,"rank":58,"strict":">","receipts":proof,"methods":out})


def labels(q):
    d=Path(q["label_pack"])
    p=d/"labels.json"
    require(sha(p)==CFG["label_pack"],"anonymous labels/order SHA")
    j=read(p)
    require(j["prediction_index_sha256"]==CFG["index"] and j["freeze_sha256"]==CFG["freeze"] and
            set(j["classes"])==set(CLS),"labels binding")
    return d,j


def maskregions(c,var,d,lab,y):
    mr=lab["masks"][var][c];pin=CFG["mask_seals"][c][var]
    require(mr["path"]==f"{var}/{c}.npy" and mr["sha256"]==pin["npy_file_sha256"] and mr["raw_sha256"]==pin["mask_sha256"],"mask reference")
    path=d/mr["path"]; require(sha(path)==mr["sha256"],"mask seal")
    a=np.load(path,allow_pickle=False,mmap_mode="r")
    require(a.shape==(len(y),12,224,224) and a.dtype==np.bool_ and a.flags.c_contiguous,"mask geometry")
    table=[]; stats=[];h=hashlib.sha256(); chain=hashlib.sha256()
    positives=0; empties=0
    for i,row in enumerate(a):
        cur=[]
        for mask in row:
            b=mask.tobytes(order="C");h.update(b);chain.update(hashlib.sha256(b).digest()); positives+=np.count_nonzero(mask)
            cur.append(regions(mask)); empties+=int(cur[-1][0]==0)
        n=sum(k for k,_ in cur); nt=sum(len(t) for _,t in cur)
        require(y[i] or not n,"normal object has mask")
        table.append(cur);stats.append((n,nt))
    s=np.asarray(stats,dtype=int)
    require(h.hexdigest()==pin["mask_sha256"] and chain.hexdigest()==pin["ordered_view_hash_chain_sha256"] and
            int(s[:,0].sum())==pin["regions"] and int(s[:,1].sum())==pin["tiny"] and int(positives)==pin["positive"] and
            empties==pin["empty_views"],"wrong mask population/order")
    return table,s


def extract(args):
    m,idx,fr,ids=context(args.manifest); d,lab=labels(m);rece=read(args.calibration)
    require(rece["schema"]=="025a-calibration-freeze-v1" and rece["protocol_sha256"]==sha(HERE/"protocol.json") and
        rece["study_freeze"]==CFG["freeze"],"missing pre-test calibration gate")
    pr=Path(args.private);pr.mkdir(parents=True,exist_ok=True)
    for c in CLS:
        op=pr/(c+".json")
        if op.exists():
            require(read(op)["calibration_receipt_sha256"]==sha(args.calibration),"resume gate changed")
            continue
        n=69 if c=="Holder" else 70
        z=lab["classes"][c]
        require(z["ids"]==idx["classes"][c]["ids"] and len(z["ids"])==n and len(set(z["ids"]))==n and
             all(type(v) is int and v in [0,1] for v in z["labels"]),"identity/order/metadata")
        y=np.array(z["labels"],dtype=int)
        require(len(y)==n and int((y==0).sum())==20,"metadata population")
        dirkey="pred_old" if CFG["predseals"][c]["origin"]=="historical_read_only" else "pred_recovered"
        x=Path(m[dirkey])/c
        sealpath=x/"class-seal.json"; pin=CFG["predseals"][c]
        require(sha(sealpath)==pin["class_seal_sha256"]==idx["class_seals"][c]["sha256"] and
            sha(x/"runtime-seal.json")==pin["runtime_seal_sha256"]==idx["runtime_class_seals"][c]["sha256"] and sha(x/"diagnostics.json")==pin["diagnostics_sha256"]==idx["diagnostic_seals"][c]["sha256"],"class provenance")
        sr=read(sealpath)
        require(sr["methods"]==idx["classes"][c]["methods"] and sr["ids"]==z["ids"] and
            sr["freeze_sha256"]==CFG["freeze"] and sr["producer_commit_sha"]==CFG["producer"],"sealed order/binding")
        meta={};gt={};status={};ms={}
        for v in ("N","H"):
            try:
                gt[v],s=maskregions(c,v,d,lab,y);meta[v]=s.tolist();ms[v]="PASS"
            except (OSError,ValueError,KeyError):
                ms[v]="MISSING_OR_INVALID_MASK";continue
        saved={}
        for method in METHODS:
            try:
                rec=sr["methods"][method];require(rec["path"]==f"{c}/{method}.npy","map reference")
                path=x/(method+".npy");require(sha(path)==rec["sha256"],"prediction SHA")
                a=np.load(path,allow_pickle=False,mmap_mode="r")
                require(a.shape==(n,12,224,224) and a.dtype==np.float32 and a.flags.c_contiguous,"score shape/dtype/order")
                t=fr["cuts"][c]["Bcal" if method=="B" else method];require(t>0 and np.isfinite(t),"invalid pixel cut")
                obj=[];pix=[];hits={v:[] for v in gt}
                for i in range(n):
                    s,count,h=object_scores(a[i],t,{v:gt[v][i] for v in gt})
                    obj.append(s.tolist());pix.append(count)
                    for v in gt: hits[v].append(int(h[v]))
                pix=np.array(pix);obs=[int((y==0).sum()),int(np.count_nonzero((y==0)&(pix>0))),int(pix[y==0].sum()),int(np.count_nonzero(y==0)*12*224*224)]
                require(obs==CFG["baseline"][c][method],"historical class D0 baseline mismatch")
                require(np.array_equal(np.asarray(obj)[:,0]>1,pix>0),"strict D0 identity")
                saved[method]={"scores":obj,"hits":hits,"original":obs,"bytes":path.stat().st_size};status[method]="PASS"
            except (ValueError,OSError,KeyError) as e:
                status[method]=("QUARANTINED:"+str(e)) if str(e) in {"map reference","prediction SHA","score shape/dtype/order","invalid pixel cut","historical class D0 baseline mismatch","strict D0 identity","invalid map or threshold","normalized predicate changed historical strict cut"} else "MISSING_OR_INVALID_INPUT"
        write(op,{"schema":"025a-PRIVATE-class-v1","category":c,"labels":y.tolist(),"masks":meta,"mask_status":ms,"status":status,
                   "methods":saved,"calibration_receipt_sha256":sha(args.calibration)})
        print(c,"finished",sum(v=="PASS" for v in status.values()),"/",len(METHODS),"methods",flush=True)
    total=0
    for c in CLS:
        r=read(pr/(c+".json"))
        if r["mask_status"].get("H")=="PASS":
            total+=sum(y==1 and z[0]==0 for y,z in zip(r["labels"],r["masks"]["H"]))
    if all(read(pr/(c+".json"))["mask_status"].get("H")=="PASS" for c in CLS):
        require(total==68,"H empty abnormal population mismatch")
    print("Extraction complete; sanitized export is a separate command.")


def cli():
    p=argparse.ArgumentParser(description=__doc__);p2=p.add_subparsers(dest="step",required=True)
    cal=p2.add_parser("calibration");cal.add_argument("--manifest",required=True);cal.add_argument("--output",required=True)
    ex=p2.add_parser("extract"); ex.add_argument("--manifest",required=True);ex.add_argument("--calibration",required=True);ex.add_argument("--private",required=True)
    ag=p2.add_parser("summarize");ag.add_argument("--private",required=True);ag.add_argument("--calibration",required=True);ag.add_argument("--output",required=True)
    a=p.parse_args()
    if a.step=="calibration":return calibration(a)
    if a.step=="extract":return extract(a)
    from summary import summarize
    return summarize(a)

if __name__=="__main__":
    cli()
