"""Frozen scoring arithmetic: ties pooled, whole-object paired stratification, missing explicit."""
import numpy as np
from scipy import ndimage
from .design import CLASSES,METHODS,intervals,require,rng
from tools.attribution.phase_evaluation import region_integral
CC=np.ones((3,3),bool)
def bootstrap(c,y,draws=10000):
    y=np.asarray(y);require(y.ndim==1 and np.isin(y,[0,1]).all(),"bad official labels")
    n=len(y); out=np.zeros((draws+1,n),np.int32);out[0]=1
    for level in (0,1):
        ids=np.flatnonzero(y==level)
        require(len(ids)>0,"undefined stratum, full design unavailable")
        z=rng(420222,c,level).integers(len(ids),size=(draws,len(ids)))
        for i,k in enumerate(ids):out[1:,k]=(z==i).sum(axis=1)
    return out
def rate(a,b):
    return float(a/b) if b else None
def ap(x,y,w):
    """Streaming positive-key ties. Negative-only levels make no recall increment."""
    require(x.shape==y.shape and x.ndim==3 and y.dtype==bool and np.isfinite(x).all(),"invalid AP arrays")
    n=len(x); require(w.ndim==2 and w.shape[1]==n and (w>=0).all(),"invalid integer counts")
    keys=np.unique(x[y])[::-1]
    den=w@(y.reshape(n,-1).sum(1));ans=np.zeros(len(w));base=np.zeros(len(w))
    # Bound memory independently of positive-score cardinality and bootstrap count.
    a=[np.sort(t.ravel()) for t in x];p=[np.sort(t[m]) for t,m in zip(x,y)]
    for j in range(0,len(keys),1024):
        k=keys[j:j+1024]
        tp=np.stack([len(z)-np.searchsorted(z,k,side="left") for z in p])
        pop=np.stack([len(z)-np.searchsorted(z,k,side="left") for z in a])
        for i in range(0,len(w),64):
            v=w[i:i+64].astype(float);z=v@tp; tot=v@pop
            b=slice(i,i+len(v))
            delta=np.diff(z,axis=1,prepend=base[b,None])
            ans[b]+=(delta*z/np.maximum(tot,1)).sum(axis=1);base[b]=z[:,-1]
    return np.divide(ans,den,out=np.full(len(w),np.nan),where=den>0)
def direct_ap(z,m):
    """Independent pixel-sort check; keeps ties. Used on the observed score, not for resampling."""
    z=z.ravel();m=m.ravel()
    if not m.any(): return None
    ix=np.argsort(-z,kind="stable");sv=z[ix];ties=np.r_[np.flatnonzero(sv[1:]!=sv[:-1]),len(sv)-1]
    tp=np.cumsum(m[ix],dtype=np.int64)[ties]
    return float((np.diff(tp,prepend=0)*tp/(ties+1)).sum()/m.sum())
def regions(m):
    ls,n=ndimage.label(m,structure=CC)
    return ls,np.bincount(ls.ravel(),minlength=n+1)[1:]
def background(x,m,y,cut):
    fire=x>cut
    d={}
    for s,k in ((0,"normal"),(1,"abnormal")):
        bg=(~m[y==s]);fp=int((fire[y==s]&bg).sum());den=int(bg.sum())
        d[k]={"fp":fp,"background":den,"fpr":rate(fp,den)}
    cnt=hits=tiny=smallhits=tiny_half=0; tiny_overlap=t_overlap=0.
    for a,z in zip(fire,m):
        labels,areas=regions(z)
        if not len(areas): continue
        cover=np.bincount(labels[a],minlength=len(areas)+1)[1:]/areas;small=areas<196
        cnt+=len(areas);hits+=int((cover>0).sum()); t_overlap+=cover.sum()
        tiny+=int(small.sum());smallhits+=int((cover[small]>0).sum())
        tiny_half+=int((cover[small]>=.5).sum()); tiny_overlap+=cover[small].sum()
    return dict(cut=float(cut),comparison=">",tp=int((fire&m).sum()),fp=int((fire&~m).sum()),
                alarm_pixels=int(fire.sum()),alarm_areas=fire.sum((1,2)).astype(int).tolist(),
                precision=rate(int((fire&m).sum()),int(fire.sum())),recall=rate(int((fire&m).sum()),int(m.sum())),
                background=d,regions=cnt,touched=hits,region_overlap=rate(t_overlap,cnt),
                tiny_regions=tiny,tiny_touched=smallhits,tiny_half_covered=tiny_half,tiny_overlap=rate(tiny_overlap,tiny))
def near(x,m):
    vals,counts=np.unique(x[m],return_counts=True);vals=vals[::-1];tp=counts[::-1].cumsum()
    dists=[ndimage.distance_transform_edt(~z) if z.any() else None for z in m]
    ans=[]
    for target in (.5,.75,.9):
        j=np.searchsorted(tp,target*m.sum()) if len(tp) else None
        cut=None if j is None else float(vals[j])
        for r in (7,14):
            den=fp=0
            for z,d in zip(x,dists):
                if d is None:continue
                g=(d>0)&(d<=r);den+=int(g.sum())
                if cut is not None:fp+=int(((z>=cut)&g).sum())
            ans.append(dict(target=target,radius=r,cut=cut,comparison=">=",actual_recall=None if j is None else float(tp[j]/tp[-1]),
                            fp=fp if cut is not None else None,denominator=den,
                            fpr=rate(fp,den) if cut is not None else None))
    return ans
def audited_aupro(x,m):
    """Approved TASK-022-only mathematical zero correction; raw official NaN is retained.
    Only the default frozen ADEval CPU path can qualify; all unrelated errors stay blocked.
    """
    import math
    from tools.attribution.phase_revised_metrics import region_histograms_bound,MetricBlocked,independent_integral
    receipt={}
    try:
        p,n,raw=region_histograms_bound(x,m,"cpu",receipt=receipt)
        return p,n,raw,None
    except MetricBlocked as exc:
        if str(exc)!="BLOCKED_IMPLEMENTATION official ADEval curve integral mismatch":
            raise
        try:
            cut=receipt["cut"]
            p=np.asarray(receipt["positive"],dtype=np.float64);n=np.asarray(receipt["negative"],dtype=np.float64)
            P,N=float(np.sum(p)),float(np.sum(n))
            good=(m.any() and not m.all() and p.shape==n.shape==(len(x),52)
                  and np.isfinite(p).all() and np.isfinite(n).all() and (p>=0).all() and (n>=0).all()
                  and math.isfinite(P) and math.isfinite(N) and P>0 and N>0
                  and receipt["stage"]=="official_parity" and receipt["official_30_finite"] is False
                  and receipt["official_30"]=="nan" and cut["straddles"] is True
                  and cut["left"][0] <= .30 < cut["right"][0] and cut["width"]>0
                  and cut["left"][1]==cut["right"][1]==cut["rect_denominator"]==0 and cut["rect_ratio"] is None
                  and math.isfinite(cut["interpolation"]) and 0<=cut["interpolation"]<=1
                  and all(receipt[str(k)]["reference"]==receipt[str(k)]["actual"]==0
                          and independent_integral(p.sum(0),n.sum(0),k)==0
                          and float(region_integral(p.sum(0),n.sum(0),k))==0 for k in (.30,.05)))
        except (ValueError,TypeError,KeyError,ArithmeticError):
            raise exc
        if not good:raise
        evidence=dict(status="DEFINED_ZERO_CUT",official_30=receipt["official_30"],official_error=str(exc),
                      hist_positive_mass=P,hist_background_mass=N,cut=cut,
                      independent_AUPRO30=0.,independent_AUPRO05=0.,approved_rule="strict zero PRO straddle only; no imputation")
        return p,n,0.,evidence

def metrics(x,m,y,cut,w,aupro=None):
    """Fixed-threshold and ADEval scores. A missing optional endpoint never erases AP."""
    require(x.dtype==np.float32 and m.dtype==bool and len(y)==len(m) and not m[y==0].any(),"score role/label mismatch")
    draws=ap(x,m,w);ref=direct_ap(x,m)
    require((ref is None and np.isnan(draws[0])) or (ref is not None and abs(draws[0]-ref)<1e-10),"independent AP mismatch")
    if not m.any() or m.all():
        pro=dict(status="UNDEFINED",reason="no positive regions or no background")
    else:
        try:
            evidence=None
            if aupro is None:p,n,raw,evidence=audited_aupro(x[:,None],m[:,None])
            else:p,n,raw=aupro(x[:,None],m[:,None],"cpu")
            vals=[float(region_integral(p.sum(0),n.sum(0),cap)) for cap in (.3,.05)]
            require(np.isfinite(vals).all() and abs(vals[0]-raw)<1e-10,"invalid histogram integral")
            pro=dict(status="OK",AUPRO30=vals[0],AUPRO05=vals[1],bins=50,backend="ADEval CPU")
            if evidence is not None:pro.update(backend="ADEval CPU histogram / verified zero-cut integral",zero_cut_receipt=evidence)
        except (ValueError,RuntimeError,ImportError,ArithmeticError) as e:
            pro=dict(status="BLOCKED_METRIC",reason=type(e).__name__+": "+str(e))
    return dict(ap_fraction=ref,aupro=pro,fixed=background(x,m,y,cut),near=near(x,m)),draws
def describe(x):
    x=np.asarray(x,float); finite=np.isfinite(x)
    out={"point":float(x[0]) if finite[0] else None,"valid_draws":int(finite[1:].sum()),"total_draws":len(x)-1}
    if not finite.all() or len(x)<=1:
        return dict(out,ordinary95=None,adjusted97_5=None,reason="undefined observed/resampled denominator or no draws")
    lo,hi,blo,bhi=intervals(x[1:])
    return dict(out,ordinary95=[lo,hi],adjusted97_5=[blo,bhi])
def ratios(a,b):
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)
def summary(byclass):
    require(set(byclass)==set(CLASSES),"no partial cohort treated as full ten-class endpoint")
    # rows: observed, then the 10k class-level independent paired bootstrap draws
    means=lambda key:np.mean([byclass[c][key] for c in CLASSES],axis=0)
    main={};leave={}
    for a,b in (("C12","B12"),("C12","B24"),("C12","R12"),("P12","A6")):
        key=a+"-"+b;per={c:100*(byclass[c][a]-byclass[c][b]) for c in CLASSES}
        xx=100*(means(a)-means(b));v=describe(xx);v["positive_classes"]=sum(bool(t[0]>0) for t in per.values())
        v["by_class"]={c:describe(t) for c,t in per.items()}
        if key in ("C12-B12","C12-B24"):
            low=v["adjusted97_5"]
            v["gate"]="INCONCLUSIVE" if low is None else ("PASS" if
                (v["point"]>=.20 and low[0]>0 and v["positive_classes"]>=7 if key=="C12-B12" else low[0]>-.20) else "DID_NOT_PASS")
        main[key]=v;leave[key]={c:float(np.mean([z[0] for k,z in per.items() if k!=c])) if np.isfinite([z[0] for k,z in per.items() if k!=c]).all() else None for c in CLASSES}
    mr={}
    for a,b in (("mse_C12","mse_R12"),("mse_C12","mse_B12"),("expected_C","expected_R")):
        key=a+"/"+b; mr[key]=describe(ratios(means(a),means(b)))
        mr[key].pop("adjusted97_5",None)
        mr[key]["by_class"]={c:describe(ratios(t[a],t[b])) for c,t in byclass.items()}
    return dict(contrasts_pp=main,leave_one_class_out_pp=leave,ratios_of_equal_class_means=mr)
