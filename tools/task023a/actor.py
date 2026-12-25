"""Isolated TASK-023A actor. No original CLI, model, RGB or custody inputs."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np
sys.path.insert(0,os.getcwd())     # immutable validated prior code-only runtime
sys.path.insert(0,"/program")      # immutable TASK-023A sources
from tools.task023 import scoring as s,score as old
from metrics import has,integer_labels,area_identity,paired_summary,mask_differences

def read(p):
    def unique(xs):
        d={}
        for k,v in xs:
            has(k not in d,"duplicate JSON key");d[k]=v
        return d
    return json.loads(Path(p).read_bytes(),object_pairs_hook=unique)

def h(p):
    q=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):q.update(b)
    return q.hexdigest()

def dump(p,data):
    with Path(p).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=True,sort_keys=True,allow_nan=False);f.write("\n")
        f.flush();os.fsync(f.fileno())

def task_gate(doc,q,cfg):
    has(doc["schema"]=="task023a-score-admission-v1" and doc["status"]=="PASS" and doc["issue"]==74 and doc["original_task_unchanged"] is True,"independent admission")
    has(doc["common_identity_verified"] is True and doc["official_metadata_not_mask_labels"] is True and
        doc["view_order_bindings"]==120 and doc["objects"]==699 and doc["views"]==8388 and doc["raw_sources"]==5080 and
        doc["shared_slots"]==50800 and doc["nomask_slots"]==33080,"common identity not admitted")
    has(doc["prediction_audit_sha256"]==q["prediction_audit_sha256"] and doc["index_sha256"]==cfg["hashes"]["index"] and
        doc["freeze_sha256"]==cfg["hashes"]["freeze"] and doc["labels_sha256"]==q["labels_sha256"],"admission hashes")
    has(doc["available"] in (["H"],["N"],["H","N"]) and q["available"]==doc["available"] and doc["both_pipelines_only_gt_diff_verified"] is True and doc["isolation_verified"] is True,"admitted scope")
    has(all(old.SHA.fullmatch(doc[k]) for k in ("custody_receipt_sha256","independent_pack_receipt_sha256","predata_manifest_sha256")),"custody review binding")
    has(doc["predata_manifest_sha256"]==q["predata_manifest_sha256"],"predata program binding")

def contract(pack,idx,available,cfg):
    has(set(pack)=={"schema","prediction_index_sha256","freeze_sha256","classes","available","masks"},"label manifest shape")
    has(pack["schema"]=="task023a-labels-v1" and pack["prediction_index_sha256"]==cfg["hashes"]["index"] and pack["freeze_sha256"]==cfg["hashes"]["freeze"],"new label manifest binding")
    has(pack["available"]==available and set(pack["masks"])==set(available),"scope substitution")
    has(sorted(pack["classes"])==list(s.CLASSES) and all(sorted(pack["masks"][z])==list(s.CLASSES) for z in available),"missing class")
    for c in s.CLASSES:
        row=pack["classes"][c];has(set(row)=={"ids","labels"} and row["ids"]==idx["classes"][c]["ids"],"opaque row order")
        y=row["labels"];has(integer_labels(y) and len(y)==old.class_shape(c)[0] and y.count(0)==20,"object metadata label")
        for z in available:
            mr=pack["masks"][z][c];has(set(mr)=={"path","sha256","raw_sha256"} and mr["path"]==f"{z}/{c}.npy" and
                                    old.SHA.fullmatch(mr["sha256"]) and old.SHA.fullmatch(mr["raw_sha256"]),"unexpected mask file")
            pin=cfg["historical" if z=="H" else "nearest"][c]
            has(mr["raw_sha256"]==pin["mask_sha256"],"mask class C-order SHA")
            if z=="N":has(mr["sha256"]==pin["npy_file_sha256"],"N not original locked array")
    return True

def mask_hash(a):
    raw=hashlib.sha256();chain=hashlib.sha256()
    for obj in a:
        for view in obj:
            b=view.tobytes(order="C");raw.update(b);chain.update(hashlib.sha256(b).digest())
    return raw.hexdigest(),chain.hexdigest()

def sealed_inputs(cfg):
    fpath=Path("/normal/freeze.json");index=Path("/pred/prediction-index.json")
    has(h(fpath)==cfg["hashes"]["freeze"] and h(index)==cfg["hashes"]["index"],"freeze/index anchor")
    f=read(fpath);has(f["producer_commit_sha"]==cfg["hashes"]["producer"] and f["normal_gates"]=="PASS" and f["resource_probe"]=="PASS" and f["geometry"]==[12,224,224] and f["mask_resize"]=="nearest","original freeze")
    for k,r in f["receipts"].items():old.entry(fpath,r)
    has(set(f["cuts"])==set(s.CLASSES) and all(set(a)==set(old.CUTS) and np.isfinite(list(a.values())).all() for a in f["cuts"].values()),"invalid normal cuts")
    idx,maps,diag=old.prediction_inputs(index,cfg["hashes"]["index"],cfg["hashes"]["freeze"],f)
    total=0;rels={}
    for c in s.CLASSES:
        actual=cfg["prediction_seals"][c]
        has(h(index.parent/c/"runtime-seal.json")==actual["runtime_seal_sha256"] and
            idx["class_seals"][c]["sha256"]==actual["class_seal_sha256"] and idx["diagnostic_seals"][c]["sha256"]==actual["diagnostics_sha256"],"wrong original/recovery seal")
        count=sum(p.stat().st_size for p in maps[c].values());total+=count
        rels[c]=dict(objects=len(idx["classes"][c]["ids"]),views=12*len(idx["classes"][c]["ids"]),files=len(maps[c]),bytes=count,origin=actual["origin"])
    has(total==cfg["expected"]["array_bytes"] and sum(x["objects"] for x in rels.values())==699 and sum(x["files"] for x in rels.values())==60,"prediction totals")
    receipt=dict(schema="task023a-prediction-audit-v1",status="PASS",index_sha256=h(index),freeze_sha256=h(fpath),n=699,views=8388,arrays=60,bytes=total,classes=rels,old_holder_fragments_used=0,new_inference=0)
    return f,idx,maps,receipt

def run():
    q=read("/contract.json");cfg=read("/program/protocol.json");out=Path("/out")
    has(os.statvfs("/").f_flag & os.ST_RDONLY and os.statvfs("/program").f_flag & os.ST_RDONLY and not os.statvfs("/out").f_flag & os.ST_RDONLY,"role filesystem")
    has(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in q['readonly_destinations']),"input file mount is writable")
    has(not any(Path(x).exists() for x in ("/label-authority","/label-key","/dev/fuse","/host-rgb","/root/.ssh","/mnt/e","/mnt/d","/other-private-role")),"role exposure")
    has(h(Path(s.__file__))==cfg["hashes"]["aupro_provenance_scoring"] and h(Path(old.__file__))==cfg["hashes"]["frozen_score"],"frozen scoring implementation")
    if q["mode"]=="synthetic":
        from test_score import actual_entry
        from hashlib import sha256
        actual_entry();testmask=Path("/fixture/marker")
        has(testmask.read_bytes()==b"TASK023A" and os.statvfs(testmask).f_flag & os.ST_RDONLY and not Path("/pack").exists() and not Path("/pred").exists(),"synthetic role")
        gpu=s.verify_adeval();dump(out/"synthetic.json",dict(status="PASS",aupro_capability=gpu,actual_data=False));return
    has(q["mode"] in ("pred-audit","score"),"role mode")
    has(os.statvfs("/pred").f_flag & os.ST_RDONLY and os.statvfs("/normal/freeze.json").f_flag & os.ST_RDONLY,"readonly predictions/freeze")
    f,idx,maps,pred_receipt=sealed_inputs(cfg)
    if q["mode"]=="pred-audit":
        has(not Path("/pack").exists() and not Path("/admission.json").exists(),"audit should have no labels")
        dump(out/"prediction-audit.json",pred_receipt);return
    admission=Path("/admission.json")
    has(h(admission)==q["admission_sha256"] and h("/pred-audit.json")==q["prediction_audit_sha256"] and read("/pred-audit.json")==pred_receipt,"admission and prediction audit unchanged")
    task_gate(read(admission),q,cfg);avail=q["available"]
    has(h("/pack/labels.json")==q["labels_sha256"] and os.statvfs("/pack/labels.json").f_flag & os.ST_RDONLY,"pack hash/permissions")
    labels=read("/pack/labels.json");contract(labels,idx,avail,cfg)
    masks={z:{} for z in avail};pops={z:{} for z in avail};comparison={};weights={};values={z:{} for z in avail}
    for c in s.CLASSES:
        y=np.asarray(labels["classes"][c]["labels"])
        for z in avail:
            r=labels["masks"][z][c];p=Path("/pack")/r["path"]
            has(os.statvfs(p).f_flag & os.ST_RDONLY and h(p)==r["sha256"],"sealed mask")
            a=old.array(p,old.class_shape(c),np.bool_);rh,vh=mask_hash(a)
            pin=cfg["historical" if z=="H" else "nearest"][c]
            has(rh==r["raw_sha256"] and (z=="H" or vh==pin["ordered_view_hash_chain_sha256"]),"mask bytes/view order")
            pop=s.population(a,y);has(all(pop[k]==pin[k] for k in ("positive","regions","tiny","views")),"class population")
            masks[z][c]=p;pops[z][c]=pop;del a
        if len(avail)==2:
            da=old.array(masks["H"][c],old.class_shape(c),np.bool_);db=old.array(masks["N"][c],old.class_shape(c),np.bool_)
            comparison[c]={**mask_differences(da,db),"tiny_delta_N_minus_H":pops["N"][c]["tiny"]-pops["H"][c]["tiny"]};del da,db
    # No scoring until all classes of every admitted definition passed.
    import datetime
    gpu=s.verify_adeval()
    rngs=[np.random.Generator(np.random.PCG64(ss)) for ss in np.random.SeedSequence(s.SEED).spawn(len(s.CLASSES))]
    draws_dir=out/"draws";draws_dir.mkdir();area={};draw_sha={}
    for c,rng in zip(s.CLASSES,rngs,strict=True):
        y=np.asarray(labels["classes"][c]["labels"]);w=s.paired_weights(y,rng)
        weights[c]=hashlib.sha256(w.astype("<i4",copy=False).tobytes(order="C")).hexdigest()
        cuts=f["cuts"][c];geo=old.class_shape(c)
        a=old.array(maps[c]["A"],geo,np.float32);p=old.array(maps[c]["P"],geo,np.float32)
        area[c]=area_identity(a,p,cuts["A"],cuts["P"]);area[c]["status"]="PASS" if area[c]["matches"]==area[c]["objects"] else "FAIL_NOT_FIXED_ITEM_AREA";del a,p
        for z in avail:
            values[z][c]={};mask=old.array(masks[z][c],geo,np.bool_)
            for method in s.METHODS:
                fp=maps[c][method];has(h(fp)==idx["classes"][c]["methods"][method]["sha256"],"changed prediction")
                x=old.array(fp,geo,np.float32);cut=cuts["Bcal" if method=="B" else method]
                vals,risk,near=s.evaluate_method(x,mask,y,cut,w)
                auc=s.official_aupro_point(x,mask,gpu);values[z][c][method]=vals
                d=draws_dir/f"{c}-{z}-{method}.npy"
                with d.open("xb") as g:np.save(g,vals,allow_pickle=False)
                draw_sha[d.name]=h(d)
                result=dict(category=c,method=method,scope=z,AP=float(vals[0]) if np.isfinite(vals[0]) else None,
                    cut=cut,risk=risk,near=near,**auc,weight_sha256=weights[c],draw_sha256=draw_sha[d.name])
                dump(out/f"point-{c}-{z}-{method}.json",result)
                print(json.dumps(dict(event="SEALED_POINT",category=c,scope=z,method=method)),flush=True)
                del x
            del mask
    output=dict(schema="task023a-posthoc-outcome-v1",status="SCORED",available=avail,populations=pops,mask_comparison=comparison,
        P_A_area=area,weight_sha256=weights,draws_sha256=draw_sha,aupro_preflight=gpu,summary=paired_summary(values),
        ordinary_rows=s.DRAWS,seed=s.SEED,point_rows=1,new_model_calls=0,attempt=1,original_score_attempts=0)
    dump(out/"results.json",output)

if __name__=="__main__":run()
