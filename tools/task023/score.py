"""One-shot private score entry. Verify all prediction seals before reading labels.

The CLI does not create masks or prediction artifacts. Labels must attest to the
frozen 224-nearest geometry and identifier order, and all population checks precede
metric computation. Output directory must be preselected in freeze.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import re
import time
import numpy as np
from .scoring import (CLASSES,METHODS,SEED,DRAWS,paired_weights,population,evaluate_method,
                      mse_by_object,summary,rate,verify_adeval,official_aupro_point)

SHA = re.compile(r"[a-f0-9]{64}\Z")
COMMIT = re.compile(r"[a-f0-9]{40}\Z")
ID = re.compile(r"[a-f0-9]{64}\Z")
CUTS = ("A","Bcal","P","C20","R20","B40")
from .mechanism import verified_rows,class_draws,aggregate

AUPRO_BLOCK = dict(status="BLOCKED",value=None,reason="Pinned ADEval 1.1.0 CUDA 50-bin source/runtime and numerical parity not verified for TASK-023; no substitute used.")


def expect(cond,msg):
    if not cond: raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(4<<20),b""): h.update(part)
    return h.hexdigest()


def checked_file(path, digest):
    p=Path(path).absolute()
    expect(SHA.fullmatch(digest) is not None,"invalid hash")
    expect(p.is_file() and p.resolve()==p and not p.is_symlink(),"file path invalid")
    expect(sha(p)==digest,"file hash mismatch")
    return p


def local_path(manifest,relative):
    rel=Path(relative)
    expect(not rel.is_absolute() and ".." not in rel.parts and bool(rel.parts),"invalid relative path")
    path=manifest.parent/rel
    expect(path.resolve()==path and not path.is_symlink(),"symlink/path alias")
    return path


def entry(manifest,record):
    expect(set(record)=={"path","sha256"},"malformed file record")
    return checked_file(local_path(manifest,record["path"]),record["sha256"])


def read(path,digest):
    p=checked_file(path,digest)
    def unique(pairs):
        obj={}
        for k,v in pairs:
            expect(k not in obj,"duplicate JSON key"); obj[k]=v
        return obj
    return p,json.loads(p.read_text(),object_pairs_hook=unique)


def array(path,shape,dtype):
    expect(path.suffix==".npy","only numpy files permitted")
    a=np.load(path,mmap_mode="r",allow_pickle=False)
    expect(isinstance(a,np.ndarray) and a.shape==shape and a.dtype==dtype,"array geometry/dtype")
    return a


def class_shape(c):
    return (69 if c=="Holder" else 70,12,224,224)


def freeze_inputs(path,digest,out):
    p,f=read(path,digest)
    expect(f["schema"]=="task023-scoring-freeze-v1" and f["normal_gates"]=="PASS" and
           f["resource_probe"]=="PASS" and f["backbone"]=="dinov2_vits14_reg" and
           f["geometry"]==[12,224,224] and f["map_resize"]=="bilinear" and f["mask_resize"]=="nearest",
           "freeze not eligible")
    expect(COMMIT.fullmatch(f["producer_commit_sha"]) is not None,"producer commit")
    expect(set(f["receipts"])=={"fit","cal","dev","probe"},"missing prerequisite receipts")
    for item in f["receipts"].values(): entry(p,item)
    expect(set(f["cuts"])==set(CLASSES),"missing frozen class cuts")
    for cuts in f["cuts"].values():
        expect(set(cuts)==set(CUTS) and all(type(v) in (float,int) and math.isfinite(v) for v in cuts.values()),"invalid frozen cuts")
    expect(f["score_attempt_dir"]=="score","fixed scoring namespace")
    d=local_path(p,f["score_attempt_dir"])
    expect(Path(out).absolute()==d,"output not preselected")
    d.mkdir(exist_ok=False)
    return p,f,d


def prediction_inputs(path,digest,freeze_sha,f):
    p,idx=read(path,digest)
    expect(idx["schema"]=="task023-predictions-v1" and idx["freeze_sha256"]==freeze_sha and
           idx["producer_commit_sha"]==f["producer_commit_sha"] and set(idx["classes"])==set(CLASSES),"index contract")
    seen=set(); paths=set()
    maps={}; diagnostics={}
    expect(SHA.fullmatch(idx["source_catalog_sha256"]) is not None and
           set(idx["diagnostic_seals"])==set(CLASSES) and set(idx["class_seals"])==set(CLASSES),
           "missing source/diagnostic/class seal index")
    # Entire prediction queue hash/shape/finite verified before label manifest access.
    for c in CLASSES:
        r=idx["classes"][c]
        expect(set(r)=={"ids","methods"},"unexpected index fields")
        ids=r["ids"]; shape=class_shape(c)
        expect(len(ids)==shape[0] and len(set(ids))==len(ids) and all(isinstance(s,str) and ID.fullmatch(s) for s in ids)
               and not seen.intersection(ids),"nonopaque/repeated ID")
        seen.update(ids)
        expect(set(r["methods"])==set(METHODS),"method seal missing")
        maps[c]={}
        sr=idx["class_seals"][c]; dr=idx["diagnostic_seals"][c]
        expect(sr["path"]==f"{c}/class-seal.json" and dr["path"]==f"{c}/diagnostics.json",
               "diagnostic/class seal path")
        sp=entry(p,sr); dp=entry(p,dr)
        _,receipt=read(sp,sr["sha256"]); _,rows=read(dp,dr["sha256"])
        expect(set(receipt)=={"producer_commit_sha","freeze_sha256","source_catalog_sha256","diagnostics_sha256","ids","methods"} and
               all(receipt[k]==idx[k] for k in ("producer_commit_sha","freeze_sha256","source_catalog_sha256")) and
               receipt["diagnostics_sha256"]==dr["sha256"] and receipt["ids"]==ids and receipt["methods"]==r["methods"],
               "class seal binding")
        expect(type(rows) is dict and set(rows)=={"rows"},"diagnostic wrapper")
        diagnostics[c]=verified_rows(rows["rows"],shape[0],shape[1])
        for method in METHODS:
            expect(r["methods"][method]["path"]==f"{c}/{method}.npy","map path outside class slot")
            fp=entry(p,r["methods"][method]); expect(fp not in paths,"duplicate map path"); paths.add(fp)
            a=array(fp,shape,np.float32)
            for specimen in a: expect(np.isfinite(specimen).all(),"nonfinite map")
            maps[c][method]=fp
            del a
    return idx,maps,diagnostics


LABEL_POPULATION=dict(n=699,normal=200,abnormal=499,views=8388,positive=88383,regions=5681,tiny=5645)


def verify_label_pack(freeze_path,f,args):
    """Verify score-side PASS proof before opening label manifest or masks."""
    expected=local_path(freeze_path,"labels-pack/labels.json")
    expect(Path(args.labels).absolute()==expected,"label pack outside fixed namespace")
    pp=local_path(freeze_path,"labels-pack/proof.json")
    expect(pp.is_file(),"missing label preparation proof")
    proof_hash=sha(pp)
    _,proof=read(pp,proof_hash)
    expect(proof.get("schema")=="task023-label-preparation-v1" and proof.get("status")=="PASS",
           "label preparation not passed")
    expect(proof["label_manifest_sha256"]==args.labels_sha256 and
           proof["freeze_sha256"]==args.freeze_sha256 and
           proof["prediction_index_sha256"]==args.index_sha256 and
           proof["producer_commit_sha"]==f["producer_commit_sha"],"label proof binding")
    expect(all(isinstance(proof.get(k),str) and SHA.fullmatch(proof[k]) for k in
               ("source_manifest_sha256","task_key_commitment_sha256","label_manifest_sha256")),
           "label proof missing source/key identity")
    expect(proof["source_geometry"]==[1024,1024] and proof["eval_geometry"]==[224,224] and
           proof["mask_resize"]=="nearest" and proof["nearest_backend"]=="Pillow.Image.Resampling.NEAREST" and
           proof["fusion"]=="per-lamp resize then binary OR" and
           proof["population"]==proof["expected_population"]==LABEL_POPULATION,
           "label proof geometry/population mismatch")
    for record in f["receipts"].values():
        receipt_path=entry(freeze_path,record)
        _,normal=read(receipt_path,record["sha256"])
        expect(normal["task_key_commitment_sha256"]==proof["task_key_commitment_sha256"],
               "label key differs from frozen normal roles")
    return proof_hash


def label_inputs(path,digest,index_sha,idx):
    p,l=read(path,digest)
    expect(l["schema"]=="task023-labels-v1" and l["prediction_index_sha256"]==index_sha and
           l["role"]=="seen-eval-scoring-only" and l["mask_resize"]=="nearest" and
           set(l["classes"])==set(CLASSES),"label manifest contract")
    labels={}; masks={}; populations={}; seen=set()
    for c in CLASSES:
        r=l["classes"][c]
        expect(set(r)=={"ids","labels","masks"},"unexpected label record")
        expect(r["ids"]==idx["classes"][c]["ids"],"label identity mismatch")
        y=np.asarray(r["labels"])
        expect(y.shape==(class_shape(c)[0],) and np.isin(y,[0,1]).all() and (y==0).sum()==20,"label stratum mismatch")
        fp=entry(p,r["masks"]); expect(fp not in seen,"duplicate mask path");seen.add(fp)
        a=array(fp,class_shape(c),np.bool_)
        pop=population(a,y)
        labels[c]=y; masks[c]=fp; populations[c]=pop
        del a
    for field,want in (("n",699),("normal",200),("abnormal",499),("views",8388),
                       ("positive",88383),("regions",5681),("tiny",5645)):
        expect(sum(x[field] for x in populations.values())==want,"frozen population mismatch: "+field)
    return labels,masks,populations,{c:l["classes"][c]["masks"]["sha256"] for c in CLASSES}


def verify_authorized_freeze(args):
    # The private freeze's content hash is insufficient authorization by itself.
    # Common binds that hash and canonical private root to a tracked normal
    # freeze release on the independently frozen branch.
    from .common import verify_normal_freeze
    return verify_normal_freeze(Path(args.freeze), args.freeze_sha256)


def run(args):
    verify_authorized_freeze(args)
    p,f,out=freeze_inputs(args.freeze,args.freeze_sha256,args.out)
    receipt=out/"attempt.json"
    receipt.write_text(json.dumps({"status":"STARTED","freeze_sha256":args.freeze_sha256,
                                   "index_sha256":args.index_sha256,"labels_sha256":args.labels_sha256})+"\n")
    stage="global prediction verification"; started=time.monotonic()
    try:
        # A missing probe budget is explicitly a scoring freeze failure.
        budget=f.get("score_budget_seconds")
        expect(type(budget) in (int,float) and math.isfinite(budget) and budget>0,"score budget missing")
        def check():
            if time.monotonic()-started>budget: raise TimeoutError("score budget exhausted")
        want_index=local_path(p,"prediction/prediction-index.json")
        expect(Path(args.index).absolute()==want_index,"predictions not in fixed canonical namespace")
        idx,maps,diagnostics=prediction_inputs(want_index,args.index_sha256,args.freeze_sha256,f)
        check()
        stage="synthetic ADEval preflight"
        requested=getattr(args,"official_aupro",False)
        aupro_receipt=verify_adeval() if requested else {"status":"NOT_REQUESTED","reason":"--official-aupro not selected"}
        check()
        stage="global label verification"
        label_proof_sha256=verify_label_pack(p,f,args)
        labels,masks,pops,mask_hashes=label_inputs(args.labels,args.labels_sha256,args.index_sha256,idx)
        stage="per-class scoring"
        rngs=[np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(SEED).spawn(len(CLASSES))]
        draw={}; rows=[]; risks=[]; nears=[]; errors=[]; mechanism={}; maxima={}
        for c,rng in zip(CLASSES,rngs,strict=True):
            check(); y=labels[c]
            expect(sha(masks[c])==mask_hashes[c],"mask changed after verification")
            a=array(masks[c],class_shape(c),np.bool_)
            w=paired_weights(y,rng);draw[c]={}
            mechanism[c],maxima[c]=class_draws(diagnostics[c],y,w)
            expect(sha(maps[c]["B40"])==idx["classes"][c]["methods"]["B40"]["sha256"],"B40 reference changed")
            ref=array(maps[c]["B40"],class_shape(c),np.float32)
            norms={}
            for name in METHODS:
                check()
                x=array(maps[c][name],class_shape(c),np.float32)
                # Revalidate immediately before scoring to detect post-seal modification.
                expect(sha(maps[c][name])==idx["classes"][c]["methods"][name]["sha256"],"map changed after verification")
                cut=f["cuts"][c]["Bcal" if name=="B" else name]
                values,risk,near=evaluate_method(x,a,y,cut,w,check)
                draw[c][name]=values
                aupro=official_aupro_point(x,a,aupro_receipt) if requested else {"AUPRO30":AUPRO_BLOCK,"AUPRO05":AUPRO_BLOCK}
                rows.append(dict(category=c,method=name,AP=float(values[0]) if np.isfinite(values[0]) else None,**aupro))
                risks.append(dict(category=c,method=name,cut=cut,**risk))
                nears.extend(dict(category=c,method=name,**n) for n in near)
                if name in ("C20","R20"):
                    norms[name]=mse_by_object(x,ref,check)
                del x
            for key,sel in (("all",np.ones(len(y),bool)),("normal",y==0),("abnormal",y==1)):
                ec=float(norms["C20"][sel].mean()); er=float(norms["R20"][sel].mean())
                errors.append(dict(category=c,stratum=key,C20_to_B40_mse=ec,R20_to_B40_mse=er,ratio=rate(ec,er)))
            del a,ref
        stage="summary"
        macro={}
        for name in METHODS:
            z=np.stack([draw[c][name] for c in CLASSES]).mean(0)
            macro[name]={"AP":float(z[0]) if np.isfinite(z[0]) else None,
                         "ordinary95":np.quantile(z[1:],[.025,.975],method="linear").tolist() if np.isfinite(z).all() else None}
        mse_macro={}
        for stratum in ("all","normal","abnormal"):
            r=[e for e in errors if e["stratum"]==stratum]
            ec=float(np.mean([e["C20_to_B40_mse"] for e in r]))
            er=float(np.mean([e["R20_to_B40_mse"] for e in r]))
            mse_macro[stratum]={"C20_to_B40_mse":ec,"R20_to_B40_mse":er,"ratio_of_class_equal_mse":rate(ec,er),
                                "class_equal_mean_ratio":float(np.mean([e["ratio"] for e in r])) if all(e["ratio"] is not None for e in r) else None}
        complete=all(r["AUPRO30"]["status"]=="VERIFIED" and r["AUPRO05"]["status"]=="VERIFIED_HISTOGRAM_INTEGRAL" for r in rows)
        output=dict(status="COMPLETE_POINTS" if complete else "PARTIAL_AUPRO_BLOCKED_OR_UNDEFINED",aupro_preflight=aupro_receipt,version="task023-scoring-v1",seed=SEED,draws=DRAWS,
                    index_sha256=args.index_sha256,freeze_sha256=args.freeze_sha256,label_proof_sha256=label_proof_sha256,populations=pops,
                    points=rows,macro=macro,contrasts=summary(draw),risk=risks,near=nears,mse=errors,mse_macro=mse_macro,mechanism=aggregate(mechanism,maxima),
                    scoring_seconds=time.monotonic()-started)
        (out/"scores.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
        receipt.write_text(json.dumps({"status":"COMPLETE" if complete else "COMPLETE_PARTIAL","scores_sha256":sha(out/"scores.json"),
                                       "freeze_sha256":args.freeze_sha256,"index_sha256":args.index_sha256})+"\n")
    except BaseException as e:
        # Do not publish identities, paths or private exception details.
        receipt.write_text(json.dumps({"status":"FAILED_RETAINED","stage":stage,"type":type(e).__name__,
                                       "freeze_sha256":args.freeze_sha256,"index_sha256":args.index_sha256})+"\n")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("index","index-sha256","freeze","freeze-sha256","labels","labels-sha256","out"):
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--official-aupro",action="store_true",help="opt in to verified pinned CUDA ADEval point path; default blocked")
    run(parser.parse_args())


if __name__=="__main__": main()
