"""Separate post-seal scoring. Never imports or invokes a model and never reads test_private."""
import argparse, time
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from . import io,statistics as st,custody
from .design import CLASSES,METHODS,require,allocations,ALL,PHASES,f24
from .predict import verify_class
def mask_image(p,shape,digest=None):
    raw=BytesIO(io.verified_bytes(p,digest)) if digest is not None else p
    with Image.open(raw) as im:
        require(im.format=="PNG" and im.mode=="L" and im.size==tuple(shape),"unexpected official mask geometry/format")
        return np.asarray(im)>0
def label(root,c,sid,shape,expected=None):
    folder=io.rawdir(root,c,"test_public")
    require(sid.isascii() and sid.isdigit(),"identity")
    def expected_hash(suffix):return None if expected is None else expected[suffix]
    p=io.below(folder,sid+"_metadata.yaml"); meta=yaml.safe_load(io.verified_bytes(p,expected_hash("metadata.yaml")).decode("utf-8") if expected is not None else p.read_text(encoding="utf-8"))
    y=meta["anomalous"]
    require(type(y) in (bool,int) and y in (0,1),"nonbinary official metadata.anomalous")
    source=mask_image(io.below(folder,sid+"_mask.png"),shape,expected_hash("mask.png"));union=np.zeros_like(source)
    for k in ("bumps","dents","colors","normals"):
        union |=mask_image(io.below(folder,sid+"_"+k+"_mask.png"),shape,expected_hash(k+"_mask.png"))
    require(np.array_equal(union,source) and (y!=0 or not source.any()),"official label or mask union mismatch")
    ids,area=st.regions(source)
    small=Image.fromarray(ids.astype(np.int32)).resize((224,224),Image.Resampling.NEAREST)
    retained=np.unique(small);retained=retained[retained!=0]
    # Resize component ids and binary image independently and demand exact foreground correspondence.
    m=np.asarray(Image.fromarray(source.astype(np.uint8)).resize((224,224),Image.Resampling.NEAREST))>0
    require(np.array_equal(np.asarray(small)!=0,m),"mask nearest-neighbor disagreement")
    _,resized=st.regions(m); gone=np.setdiff1d(np.arange(1,len(area)+1),retained)
    return int(y),m,dict(raw_regions=len(area),evaluation_regions=len(resized),raw_tiny=int((area<196).sum()),
            eval_tiny=int((resized<196).sum()),vanished=len(gone),vanished_raw_tiny=int((area[gone-1]<196).sum()),
            raw_foreground=int(source.sum()),evaluation_foreground=int(m.sum()),empty_native=not bool(source.any()),
            empty_evaluation=not bool(m.any()))
def readmaps(folder,rows,name):
    maps=[]
    for r in rows:
        with np.load(io.below(folder,r["file"]),allow_pickle=False) as z: maps.append(z[name])
    a=np.stack(maps);require(a.dtype==np.float32 and a.shape==(50,224,224) and np.isfinite(a).all(),"invalid sealed map")
    return a
def score_class(root,state,c,normal,seal,label_manifest=None):
    folder=state/"public-prediction"/c;rows=seal["rows"]; des=normal["categories"][c]["design"]
    ss=[label(root,c,r["sid"],r["shape"],None if label_manifest is None else label_manifest[r["sid"]]) for r in rows];y=np.array([i for i,_,_ in ss]); m=np.stack([m for _,m,_ in ss])
    cohort={"normal":int((y==0).sum()),"abnormal":int(y.sum()),"empty_abnormal_masks":int((~m.any((1,2))&(y==1)).sum())}
    cohort["mask_sums"]={k:sum(z[k] for _,_,z in ss) for k in ss[0][2]}
    require(cohort["normal"]==25 and cohort["abnormal"]==25,"official metadata: counts not 25/25: "+str(cohort))
    w=st.bootstrap(c,y);obs={}; draw={};directions=[]; header=allocations(des)
    # Sensitivity distributions are across directions for this one cohort, not confidence intervals.
    for name in seal["sealed_names"]:
        x=readmaps(folder,rows,name)
        if name in METHODS:
            obs[name],draw[name]=st.metrics(x,m,y,normal["categories"][c]["cuts"][name],w)
        else:
            directions.append(dict(candidate=name,allocation=[list(k) for k in header[name]],
                     ap=st.direct_ap(x,m),pixel_mse=float(np.mean([r["diagnostics"]["pixel_mse"][name] for r in rows]))))
        if name in METHODS:
            u=np.array([r["diagnostics"]["pixel_mse"][name] for r in rows])
            draw["mse_"+name]=w@u/len(rows)
    for k in ("expected_C","expected_R"):
        draw[k]=w@np.array([r["diagnostics"][k] for r in rows])/len(rows)
    require(obs["A6"]["fixed"]["alarm_areas"]==obs["P12"]["fixed"]["alarm_areas"],"per-object A6/P12 area")
    return dict(category=c,cohort=cohort,methods=obs,directions=directions,
                query_equivalent={"A6":6,"B12":12,"P12":12,"C12":12,"R12":12,"B24":24},
                actual_test_encodings=seal["actual_query_encodings"],normal_expected_Q={"C":des["expected_C"],"R":des["expected_R"]},
                F24_node_MSE={m:float(np.mean([r["diagnostics"]["node_mse_to_f64_F24"][m] for r in rows])) for m in ("B12","B24","C12","R12")},
                observed_pixel_MSE_to_B24={m:float(draw["mse_"+m][0]) for m in METHODS}),draw
def publishable_rows(outcomes):
    """Class aggregates alone: no RGB identities, filenames, masks or individual scores."""
    cls={}
    for c,rr in outcomes.items():
        tab={}
        for m,v in rr["methods"].items():
            f=dict(v["fixed"]);areas=np.array(f.pop("alarm_areas"))
            tab[m]={**v,"fixed":dict(f,alarm_area_px_p50=float(np.median(areas)),alarm_area_px_max=int(areas.max()))}
        cls[c]=dict(cohort=rr["cohort"],methods=tab,directions=rr["directions"],
                    observed_pixel_MSE_to_B24=rr["observed_pixel_MSE_to_B24"],F24_node_MSE=rr["F24_node_MSE"],
                    normal_expected_Q=rr["normal_expected_Q"])
    macro={}
    for m in METHODS:
        acc={}
        paths=(("AP","ap_fraction"),("AUPRO30","aupro","AUPRO30"),("AUPRO05","aupro","AUPRO05"),
               ("fixed_recall","fixed","recall"),("tiny_overlap","fixed","tiny_overlap"),
               ("normal_background_FPR","fixed","background","normal","fpr"),
               ("abnormal_background_FPR","fixed","background","abnormal","fpr"))
        for k,*path in paths:
            values=[]
            for row in cls.values():
                value=row["methods"][m]
                for part in path:value=value.get(part) if isinstance(value,dict) else None
                if value is not None:values.append(value)
            acc[k]=dict(equal_class_mean=float(np.mean(values)) if len(values)==10 else None,
                        defined_classes=len(values),required=10)
        macro[m]=acc
    return dict(by_class=cls,equal_class_macro=macro)
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("dataset","state","binding"): a.add_argument("--"+n,type=Path,required=True)
    opt=a.parse_args(argv);root,state=io.workspace(opt.dataset,opt.state);code=io.frozen()
    normal,r=io.normal_guard(state,code); frozen=io.read(state/"public-prediction/complete.json")
    require(frozen["code"]==code and frozen["normal"]==r["normal_sha256"] and set(frozen["seals"])==set(CLASSES)
            and frozen["public_items"]==500 and io.state_id(root)==normal["dataset_path_digest"]
            and io.digest(io.release(opt.binding))==normal["release_digest"],"all class seals/roles/binding required")
    # Verify all 10 complete seals and every prediction payload BEFORE accessing a single label.
    sealed={}
    for c in CLASSES:
        d=state/"public-prediction"/c
        require(frozen["seals"][c]==io.sha(d/"seal.json"),"class seal changed")
        sealed[c]=verify_class(d,code,r["normal_sha256"],c)
    labels=custody.label_guard(root,state,normal,r,code,frozen,sealed)
    d=state/"score";d.mkdir(exist_ok=True); outcomes={}; draws={}; failures={}
    for c in CLASSES:
        try:
            if (d/(c+"-started.json")).exists():
                s=io.read(d/(c+"-sealed.json"))
                require(s["prediction"]==frozen["seals"][c] and s["out"]==io.sha(d/(c+".json"))
                        and s["draws"]==io.sha(d/(c+".npz")),"unsealed or changed scoring checkpoint")
                outcomes[c]=io.read(d/(c+".json"))
                with np.load(d/(c+".npz"),allow_pickle=False) as z:draws[c]={k:z[k] for k in z.files}
                continue
            io.marked(d/(c+"-started.json"),dict(code=code,prediction=frozen["seals"][c]))
            ans,ww=score_class(root,state,c,normal,sealed[c],labels["classes"][c]);io.write(d/(c+".json"),ans)
            with (d/(c+".npz")).open("xb") as f:np.savez(f,**ww)
            io.write(d/(c+"-sealed.json"),dict(prediction=frozen["seals"][c],out=io.sha(d/(c+".json")),draws=io.sha(d/(c+".npz"))))
            outcomes[c]=ans;draws[c]=ww
            print(f"SCORED {c} {len(outcomes)}/10",flush=True)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            failures[c]=type(exc).__name__+": "+str(exc)
            p=d/(c+"-failed.json")
            if not p.exists():io.write(p,{"reason":failures[c]})
            print(f"FAILED {c}: {type(exc).__name__}",flush=True)
    total=st.summary(draws) if len(draws)==10 else None
    status="SCORED" if total and not failures else "PARTIAL"
    if status=="SCORED" and any(v["aupro"]["status"]!="OK" for rr in outcomes.values() for v in rr["methods"].values()):
        status="PARTIAL_REGIONAL_ENDPOINT"
    if total and any(total["contrasts_pp"][k]["gate"]=="INCONCLUSIVE" for k in ("C12-B12","C12-B24")):
        status="INCONCLUSIVE_PRIMARY"
    public=dict(status=status,code=code,covered_classes=list(outcomes),failures=failures,main=total,
                roles="synthetic-domain target-normal fit transfer, not zero shot / independent industrial test",
                public_test_exposure=normal["public_test_exposure"],score_version="TASK-022/1",aggregate_metrics=publishable_rows(outcomes),
                omitted="private item IDs, per-item data and predictions excluded; undefined metrics are not imputed")
    p=d/"summary.json"
    if p.exists():require(io.read(p)==public,"summary changed")
    else:io.write(p,public)
    print(status, len(outcomes),"/ 10")
if __name__=="__main__":main()
