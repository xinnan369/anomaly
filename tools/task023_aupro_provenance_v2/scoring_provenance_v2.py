"""TASK-023 independent exact CPU scoring. No file or model access on import."""
import numpy as np
from scipy import ndimage

CLASSES = ("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
METHODS = ("A","B","P","C20","R20","B40")
CONTRASTS = (("C20","B"),("C20","B40"),("C20","R20"),("C20","P"),("P","A"))
CC = np.ones((3,3), bool)
SEED = 420232
DRAWS = 10000


def rate(a,b):
    return float(a/b) if b else None


def paired_weights(labels, rng, draws=DRAWS):
    y = np.asarray(labels)
    if y.ndim != 1 or set(y) != {0,1}:
        raise ValueError("Both specimen strata required")
    w = np.zeros((draws+1,len(y)), np.int32)
    w[0] = 1
    for v in (0,1):
        ids = np.flatnonzero(y==v)
        w[1:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
    return w


def ap_tables(x,m):
    """Negative-only levels add zero recall; all positive score ties grouped."""
    if x.shape != m.shape or m.dtype != bool or x.ndim < 2:
        raise ValueError("unaligned scores/masks")
    keys = np.unique(x[m])[::-1]
    pos = np.zeros((len(x),len(keys)), np.float64)
    total = np.zeros_like(pos)
    if not len(keys):
        return keys,pos,total
    for i,(scores,mask) in enumerate(zip(x,m,strict=True)):
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite score")
        counts=np.bincount(np.searchsorted(keys[::-1],scores.ravel(),side="right"),minlength=len(keys)+1)
        total[i] = np.cumsum(counts[:0:-1])
        pos[i] = np.bincount(np.searchsorted(keys[::-1],scores[mask]),minlength=len(keys))[::-1]
    return keys,pos,total


def ap_draws(pos,total,w,check=lambda:None):
    if pos.shape != total.shape or w.ndim!=2 or w.shape[1]!=len(pos) or (w<0).any() or not np.equal(w,np.floor(w)).all():
        raise ValueError("invalid AP weights")
    if pos.shape[1]==0:
        return np.full(len(w),np.nan)
    if w.max(initial=0)*float(total.max(initial=0))*len(pos)>=2**53:
        raise ValueError("integer precision limit")
    result=[]
    for i in range(0,len(w),32):
        check()
        b=w[i:i+32].astype(np.float64,copy=False)
        p=b@pos; t=b@total; cp=p.cumsum(1)
        num=(p*cp/np.maximum(t,1)).sum(1)
        result.append(np.divide(num,cp[:,-1],out=np.full(len(b),np.nan),where=cp[:,-1]>0))
    return np.concatenate(result)


def population(m,y):
    if m.ndim!=4 or m.dtype!=bool or len(y)!=len(m) or not np.isin(y,[0,1]).all():
        raise ValueError("invalid mask/label cohort")
    if m[np.asarray(y)==0].any():
        raise ValueError("normal specimen has positive mask")
    regions=tiny=empty_views=0
    empty_abnormal=0
    for i in range(len(m)):
        if y[i] and not m[i].any(): empty_abnormal+=1
        for mask in m[i]:
            ls,n=ndimage.label(mask,structure=CC)
            areas=np.bincount(ls.ravel())[1:]
            regions+=n; tiny+=int((areas<196).sum())
            empty_views+=int(n==0)
    return dict(n=len(m),normal=int(np.sum(y==0)),abnormal=int(np.sum(y==1)),
                positive=int(m.sum()),views=m.shape[0]*m.shape[1],regions=regions,tiny=tiny,
                empty_views=empty_views,empty_abnormal_specimens=empty_abnormal)


def evaluate_method(x,m,y,cut,w,check=lambda:None):
    """One method/class: all pixels, strict fixed threshold, inclusive tied near cut."""
    y=np.asarray(y)
    if x.shape != m.shape or x.dtype != np.float32 or not np.isfinite(cut):
        raise ValueError("score geometry/dtype/cut")
    keys,pos,total=ap_tables(x,m)
    values=ap_draws(pos,total,w,check)
    cum=pos.sum(0).cumsum()
    near=[]
    for recall_target in (.50,.75,.90):
        if len(keys):
            idx=int(np.searchsorted(cum,recall_target*cum[-1]))
            threshold=float(keys[idx]); actual=float(cum[idx]/cum[-1])
        else:
            threshold=None; actual=None
        near.extend(dict(target=recall_target,radius=r,cut=threshold,actual_recall=actual,fp=0,denominator=0) for r in (7,14))
    del pos,total
    counts=dict(tp=0,fp=0,positive=0,normal_fp=0,normal_bg=0,abnormal_fp=0,abnormal_bg=0,
                regions=0,tiny_regions=0,detected_regions=0,detected_tiny=0,pro_sum=0.,tiny_sum=0.,
                normal_alarm_objects=0,normal_objects=0,normal_alarm_pixels=0,normal_domains=0,
                alarm_objects=0,alarm_domains=0)
    for i in range(len(m)):
        check()
        alarm_obj=False
        for a,b in zip(x[i],m[i],strict=True):
            flags=a>cut
            tp=int((flags&b).sum()); fp=int((flags&~b).sum())
            positive=int(b.sum()); bg=b.size-positive
            counts["tp"]+=tp;counts["fp"]+=fp;counts["positive"]+=positive
            prefix="normal" if not y[i] else "abnormal"
            counts[prefix+"_fp"]+=fp;counts[prefix+"_bg"]+=bg
            nd=ndimage.label(flags,structure=CC)[1]; counts["alarm_domains"]+=nd
            alarm_obj|=bool(flags.any())
            if not y[i]:
                counts["normal_alarm_pixels"]+=tp+fp
                counts["normal_domains"]+=nd
            ls,n=ndimage.label(b,structure=CC)
            if n:
                areas=np.bincount(ls.ravel(),minlength=n+1)[1:]
                hits=np.bincount(ls[flags],minlength=n+1)[1:]
                tiny=areas<196
                counts["regions"]+=n; counts["tiny_regions"]+=int(tiny.sum())
                counts["detected_regions"]+=int((hits>0).sum()); counts["detected_tiny"]+=int((hits[tiny]>0).sum())
                pro=hits/areas; counts["pro_sum"]+=float(pro.sum()); counts["tiny_sum"]+=float(pro[tiny].sum())
                d=ndimage.distance_transform_edt(~b)
                for r in near:
                    ring=(d>0)&(d<=r["radius"])
                    r["denominator"]+=int(ring.sum())
                    if r["cut"] is not None: r["fp"]+=int((ring&(a>=r["cut"])).sum())
        counts["alarm_objects"]+=int(alarm_obj)
        if not y[i]:
            counts["normal_objects"]+=1
            counts["normal_alarm_objects"]+=int(alarm_obj)
    risk=dict(counts)
    for field,num,den in (("fixed_recall","tp","positive"),("normal_bg_fpr","normal_fp","normal_bg"),
                          ("abnormal_bg_fpr","abnormal_fp","abnormal_bg"),("PRO","pro_sum","regions"),
                          ("tiny_PRO","tiny_sum","tiny_regions"),("region_recall","detected_regions","regions"),
                          ("tiny_region_recall","detected_tiny","tiny_regions"),
                          ("normal_object_alarm_rate","normal_alarm_objects","normal_objects")):
        risk[field]=rate(counts[num],counts[den])
    for r in near:
        r["near_fpr"]=rate(r["fp"],r["denominator"]) if r["cut"] is not None else None
    return values,risk,near


def mse_by_object(a,b,check=lambda:None):
    if a.shape!=b.shape:
        raise ValueError("MSE geometry")
    ans=[]
    for i in range(len(a)):
        check()
        delta=a[i].astype(np.float64)-b[i]
        ans.append(float(np.mean(delta**2)))
    return np.asarray(ans)


def summary(draws):
    """Rows are class names, then methods -> [point, 10000 paired draws]."""
    result={}
    for left,right in CONTRASTS:
        d=np.stack([(draws[c][left]-draws[c][right])*100 for c in sorted(draws)])
        macro=d.mean(0)
        clean=np.isfinite(macro).all() and np.isfinite(d[:,0]).all()
        point=float(macro[0]) if np.isfinite(macro[0]) else None
        row=dict(point_pp=point,positive_classes=int((d[:,0]>0).sum()),classes=len(d),
                 class_delta_pp={c:float(v) if np.isfinite(v) else None for c,v in zip(sorted(draws),d[:,0])},
                 leave_one_pp={c:float(np.delete(d[:,0],i).mean()) if len(d)>1 and np.isfinite(np.delete(d[:,0],i)).all() else None
                               for i,c in enumerate(sorted(draws))},
                 ordinary95=None,adjusted97_5=None,verdict="INCONCLUSIVE_UNDEFINED")
        if clean:
            row["ordinary95"]=np.quantile(macro[1:],[.025,.975],method="linear").tolist()
            if (left,right) in CONTRASTS[:2]:
                row["adjusted97_5"]=np.quantile(macro[1:],[.0125,.9875],method="linear").tolist()
                lb=row["adjusted97_5"][0]
                ok=(point>=.20 and lb>0 and row["positive_classes"]>=7) if right=="B" else lb>-.20
                row["verdict"]="PASS" if ok else "STOP"
            else: row["verdict"]="DESCRIPTIVE"
        result[left+"-"+right]=row
    return result

# Frozen historical official runtime and pure helper source identities.
ADEVAL_RUNTIME = dict(python="3.11.11", numpy="1.26.4", scipy="1.13.0",
                      torch="2.2.2+cu121", cuda="12.1", adeval="1.1.0")
ADEVAL_SOURCES = {
    "adeval.cuda_mem_effic":"e3856c8396b8db65856eef98a03eef484b1ad69ba5058b2fe3d78dd558b96c70",
    "adeval.iterative":"5374cf03b63bb90d03b97424b6ab6bb8988ca9d3e1b37c10ca83eb758531f060",
    "adeval.iterative_cuda":"f28bb1d579efa6c6cf6ca4ef71eb272b115fb130b122b5b594ff9c82c0f2e898",
    "adeval.mem_effic":"4bd0db96f6feec1a5b166e0101e56c955e13aae08875dc3b352515bde82a5b0c",
}
ADEVAL_HELPERS = {
    "stable_e0.py":"632c95646958a21e9e3a61cb378fcb4da09f8286d5c086c8556656c7e8b721c7",
    "phase_revised_metrics.py":"3e4b315e3127a24de3c6b521915b0c2e9b054f7c1f86860c288b2ab1e15727a3",
    "p2_metrics.py":"5aa333a22f9bb94afe521bf0238a025f1b83217d6a59d1d85e0d2b34d8c45b11",
    "phase_revision.py":"5056d259e6fafea530a54b24b93e24ebbd89b36eab037e60c26dd9ad5bcd7f3d",
    "phase_evidence.py":"73ecb5d42adfda13172e7c5f7c1b155be3f2581fcc2aa35c3541eae83374e015",
    "e3_ledger.py":"b97831dcaa810466d3d7dd6bc63915ba9d9a8227730d870b2b8e3d10691fce1c",
}
FIXTURE_SHA256 = "e150a7b6c88f2bc8931274fcb32a02d2ecc74d664b38573cc539137fbf1fa518"


def verify_adeval():
    """Opt-in, synthetic-only runtime/fixture parity before reading any labels."""
    import hashlib
    import importlib
    from importlib import metadata
    import platform
    from pathlib import Path
    import scipy
    try:
        import torch
        runtime=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                     torch=str(torch.__version__),cuda=torch.version.cuda,adeval=metadata.version("adeval"))
        if runtime!=ADEVAL_RUNTIME or not torch.cuda.is_available():
            raise ValueError("pinned runtime/CUDA mismatch")
        if not all(len(v)==64 and all(c in "0123456789abcdef" for c in v) for v in (*ADEVAL_SOURCES.values(), *ADEVAL_HELPERS.values())):
            raise ValueError("malformed pinned digest")
        for module,expected in ADEVAL_SOURCES.items():
            got=hashlib.sha256(Path(importlib.import_module(module).__file__).read_bytes()).hexdigest()
            if got!=expected: raise ValueError("pinned official source mismatch")
        helpers=Path(__file__).resolve().parents[1]/"attribution"
        for name,expected in ADEVAL_HELPERS.items():
            # Repository source hash canonicalized for text checkout CRLF.
            digest=hashlib.sha256((helpers/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            if digest!=expected: raise ValueError("pinned helper mismatch")
        from tools.attribution import stable_e0, e3_ledger
        x,m=stable_e0.control()
        if hashlib.sha256(x.tobytes()+m.tobytes()).hexdigest()!=FIXTURE_SHA256:
            raise ValueError("synthetic fixture hash mismatch")
        bounds=stable_e0.bounds_for(x)
        h=stable_e0.objects(x,m,"cuda",bounds)
        cases=[]
        for i,counts in enumerate(stable_e0.DRAWS):
            w=np.asarray(counts,np.int64); ids=np.repeat(np.arange(len(x)),w)
            direct=stable_e0.objects(x[ids],m[ids],"cuda",bounds)
            if not np.array_equal(direct,h[ids]): raise ValueError("fixture histogram mismatch")
            rows=[]
            stable_e0.score(h,counts,"cuda",bounds,rows,f"fixture/{i}")
            row,=rows; e3_ledger.check_row(row,w,"fixture",i)
            other=[]
            stable_e0.score(direct,[1]*len(ids),"cuda",bounds,other,f"fixture-direct/{i}")
            rr,=other; e3_ledger.check_row(rr,np.ones(len(ids),np.int64),"fixture-direct",i)
            if not np.allclose([row["stable30"],row["historical05"]],
                               [rr["stable30"],rr["historical05"]],atol=1e-10,rtol=0):
                raise ValueError("fixture repeated-object integral mismatch")
            cases.append(dict(raw30=row["official30"],stable30=row["stable30"],hist05=row["historical05"],
                              corrected=bool(row["trigger"])))
        return {"status":"PASS","runtime":runtime,"fixture_sha256":FIXTURE_SHA256,
                "sources":ADEVAL_SOURCES,"helpers":ADEVAL_HELPERS,"synthetic_cases":cases}
    except Exception as exc:
        # A check failure cannot silently activate an approximate alternative.
        msg=str(exc) if isinstance(exc,ValueError) and str(exc) in (
            "pinned runtime/CUDA mismatch","pinned official source mismatch","pinned helper mismatch",
            "synthetic fixture hash mismatch","fixture histogram mismatch","fixture repeated-object integral mismatch") else type(exc).__name__
        return {"status":"BLOCKED_IMPLEMENTATION_UNVERIFIED","reason":msg}


def official_aupro_point(x,m,receipt):
    """Pinned official CUDA histograms; no fallback. NaN raw .30 remains undefined."""
    if receipt.get("status")!="PASS":
        blocked=dict(status="BLOCKED",value=None,reason="Pinned ADEval synthetic parity not verified")
        return {"AUPRO30":blocked,"AUPRO05":blocked}
    from tools.attribution import stable_e0,e3_ledger
    if not m.any() or m.all():
        undefined=dict(status="UNDEFINED",value=None,reason="no positive regions or no background")
        return {"AUPRO30":undefined,"AUPRO05":undefined}
    try:
        bounds=stable_e0.bounds_for(x)
        h=stable_e0.objects(x,m,"cuda",bounds)
        w=np.ones(len(x),np.int64); rows=[]
        stable_e0.score(h,w.tolist(),"cuda",bounds,rows,"point/0")
        row,=rows; e3_ledger.check_row(row,w,"point",0)
        if row["trigger"]:
            raw=dict(status="UNDEFINED_OFFICIAL_NAN",value=None,qualified_stable30=row["stable30"],
                     correction_site=row["reason"],source="pinned ADEval raw @.30")
        else:
            raw=dict(status="VERIFIED",value=row["official30"],source="pinned ADEval raw @.30")
        small=dict(status="VERIFIED_HISTOGRAM_INTEGRAL",value=row["historical05"],
                   source="pinned ADEval 50-bin official histograms, historical .05 integral and independent parity")
        return {"AUPRO30":raw,"AUPRO05":small}
    except Exception as exc:
        blocked=dict(status="BLOCKED_IMPLEMENTATION",value=None,reason=type(exc).__name__)
        return {"AUPRO30":blocked,"AUPRO05":blocked}
