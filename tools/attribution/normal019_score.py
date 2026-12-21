"""Versioned evaluate_class. No real asset entry point."""
from time import perf_counter
import numpy as np
from scipy import ndimage
from .phase_evaluation import METHODS, CC, ap_tables, ap_draws, independent_ap, ratio
from . import stable_e0 as st
from .phase_evidence import close, require


def evaluate_class(category, maps, masks, labels, fire, cuts, weights, *,
                   device=None, region_histograms=None, deadline=None, ids=None,
                   high=None):
    """Score one class after sealing every candidate prediction. Rates are fractions.

    Optional high is the frozen number of responding lamps at each pixel (0–10).
    This frozen derivative adds a per-draw official CUDA check to the region reduction.
    """
    m = np.asarray(masks)
    y, fire, w = map(np.asarray, (labels, fire, weights))
    n = len(m)
    if (m.ndim != 4 or m.dtype != bool or y.shape != (n,) or fire.shape != (n,)
        or fire.dtype != bool or not np.isin(y,[0,1]).all() or m[y==0].any()
        or w.ndim != 2 or w.shape[1] != n or not np.isfinite(w).all()
        or (w < 0).any() or not np.equal(w, np.floor(w)).all()
        or set(maps) != set(METHODS)):
        raise ValueError("BLOCKED_ASSET invalid scoring inputs")
    ids = tuple(range(n)) if ids is None else tuple(ids)
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("BLOCKED_ASSET invalid identity list")
    if high is not None and (high.shape != m.shape or not np.isin(high,np.arange(11)).all()):
        raise ValueError("BLOCKED_ASSET invalid frozen lamp groups")
    def check():
        if deadline is not None and perf_counter() > deadline:
            raise TimeoutError("BLOCKED_RESOURCE phase scoring deadline")
    w = np.vstack((np.ones((1,n),float),w.astype(float)))
    for s in (0,1):
        if not np.equal(w[:,y==s].sum(1), (y==s).sum()).all():
            raise ValueError("BLOCKED_ASSET stratified bootstrap counts")
    require(device=="cuda" and region_histograms is None, "only v5 CUDA")
    calls = {}
    regions, dist = {}, {}
    tiny = 0
    for i,j in np.ndindex(m.shape[:2]):
        check()
        ml=m[i,j]
        ls, k=ndimage.label(ml,structure=CC)
        loc=[np.flatnonzero(ls.reshape(-1)==c) for c in range(1,k+1)]
        regions[i,j] = loc
        tiny += sum(len(z)<196 for z in loc)
        if k: dist[i,j]=ndimage.distance_transform_edt(~ml)
    normal=y==0
    positives=m.sum((1,2,3))
    result=dict(draws={},objects=[],views=[],near=[],mechanism=[], population=dict(
        category=category,n=n,normal=int(normal.sum()),abnormal=int((~normal).sum()),
        views=m.shape[0]*m.shape[1],positive=int(m.sum()),
        regions=sum(map(len,regions.values())),tiny=tiny,fp=int(fire[normal].sum()),
        fn=int((~fire[~normal]).sum())))
    observed_ref={}
    for name in METHODS:
        check()
        x=maps[name]
        cut=cuts["Bcal"] if name=="B" and "Bcal" in cuts else cuts[name]
        if x.shape!=m.shape or not np.isfinite(x).all() or not np.isfinite(cut):
            raise ValueError("BLOCKED_INVARIANT score map or threshold")
        keys,pos,total=ap_tables(x,m)
        arr=ap_draws(pos,total,w,fire,check)
        if category in ("Bird","Car"):
            ix=sorted({0,min(1,len(w)-1),len(w)-1})
            ref=independent_ap(x,m,w[ix],check)
            ref_r=independent_ap(x,m,w[ix]*fire,check)
            if (not np.allclose(ref,arr[ix,0],atol=1e-10,rtol=0,equal_nan=True)
                or not np.allclose(ref_r,arr[ix,2],atol=1e-10,rtol=0,equal_nan=True)):
                raise ValueError("BLOCKED_BASELINE_REGRESSION independent AP")
        for k,v in zip(("AP","rejection","conditional","gate_coverage"),arr.T):
            result["draws"][name,k]=v
        observed_ref[name]=float(arr[0,0])
        cum=pos.sum(0).cumsum()
        for target in (.50,.75,.90):
            threshold=None if not len(keys) else keys[np.searchsorted(cum,target*cum[-1])]
            for radius in (7,14):
                den=num=0
                for (i,j),d in dist.items():
                    g=(d>0)&(d<=radius)
                    den+=int(g.sum())
                    if threshold is not None: num+=int((g & (x[i,j]>=threshold)).sum())
                result["near"].append(dict(category=category,method=name,target=target,
                    radius=radius,cut=None if threshold is None else float(threshold),
                    recall=None if threshold is None else float(cum[np.searchsorted(-keys,-threshold)]/cum[-1]),
                    near=num,denominator=den,near_fpr=num/den if den else None))
        del pos,total
        statistic=np.zeros((n,8))
        for i in range(n):
            check()
            total_pixels=total_tp=count=0
            biggest=border=views=0
            for j in range(m.shape[1]):
                v=x[i,j]>cut
                marks, nc=ndimage.label(v,structure=CC)
                area=int(v.sum()); tp=int((v&m[i,j]).sum())
                mx=int(np.bincount(marks[v],minlength=1).max(initial=0))
                edge=int(v[0].sum()+v[-1].sum()+v[1:-1,0].sum()+v[1:-1,-1].sum()) if min(v.shape)>1 else area
                flat=v.ravel()
                for z in regions[i,j]:
                    covered=flat[z].mean()
                    statistic[i,4]+=covered
                    statistic[i,5]+=1
                    if len(z)<196:
                        statistic[i,6]+=covered
                        statistic[i,7]+=1
                if high is not None and m[i,j].any():
                    for lo,hi in ((0,0),(1,3),(4,6),(7,10)):
                        g=(high[i,j]>=lo)&(high[i,j]<=hi)&m[i,j]
                        result["mechanism"].append(dict(method=name,identity=ids[i],
                            view=j,lo=lo,hi=hi,positive=int(g.sum()),tp=int((g&v).sum())))
                result["views"].append(dict(category=category,method=name,identity=ids[i],view=j,
                    area=area,tp=tp,fp=area-tp,domains=nc,max_domain=mx,edge=edge))
                total_pixels+=area; total_tp+=tp; count+=nc
                views+=area>0; biggest=max(biggest,mx); border+=edge
            statistic[i,:4]=total_pixels,total_tp,count,total_pixels>0
            result["objects"].append(dict(category=category,method=name,identity=ids[i],
                label=int(y[i]),gate=bool(fire[i]),area=total_pixels,tp=total_tp,
                fp=total_pixels-total_tp,positive=int(positives[i]),domains=count,
                max_domain=biggest,edge=border,views=views,pro_sum=statistic[i,4],
                regions=int(statistic[i,5]),tiny_sum=statistic[i,6],tiny=int(statistic[i,7])))
        ws=w@statistic
        for metric, value in {
            "recall":ratio(ws[:,1],w@positives), "PRO":ratio(ws[:,4],ws[:,5]),
            "tiny":ratio(ws[:,6],ws[:,7]),
            "normal_pixels":ratio(w[:,normal]@statistic[normal,0],w[:,normal].sum(1)*m[0].size),
            "normal_objects":ratio(w[:,normal]@statistic[normal,3],w[:,normal].sum(1)),
            "normal_domains":w[:,normal]@statistic[normal,2],
        }.items(): result["draws"][name,metric]=value
        check()
        bounds = st.bounds_for(x)
        h = st.objects(x,m,device,bounds)
        rows = []
        calls[name] = dict(hash=st.digest(x), hist=h.tolist(), calls=rows)
        for j,weight in enumerate(w):
            check()
            st.score(h,weight.astype(int).tolist(),device,bounds,rows,f"{name}/{j}")
        for key,field in (("pro30","stable30"),("pro05","historical05")):
            result["draws"][name,key] = np.array([a[field] for a in rows])
        result["draws"][name,"trigger"] = np.array([a["trigger"] for a in rows])
        result["draws"][name,"official30"] = [a["official30"] for a in rows]
    result["calls"] = calls
    result["ap"] = observed_ref
    return result


def cases():
    x,m=st.control()
    base=dict.fromkeys(METHODS,x)
    # Keep original four objects, but move the two anomalous objects between
    # slots in a second run. Light background permutations identify each slot.
    alt={}
    for i,name in enumerate(METHODS):
        z=x.copy()
        z[0]=np.roll(z[0],i+1,axis=0)
        if i%2:
            z[[2,3]]=z[[3,2]]
        alt[name]=z
    yield "base",base,m
    yield "permuted",dict(reversed(list(alt.items()))),m


def integrate():
    import torch
    import importlib
    import importlib.metadata
    import hashlib
    from pathlib import Path
    require(torch.cuda.is_available() and importlib.metadata.version("adeval")=="1.1.0","CUDA or ADEval")
    runtime=st.load(st.FREEZE)["runtime"]
    require(runtime["torch"]==str(torch.__version__) and runtime["numpy"]==np.__version__,"runtime")
    for name,sha in runtime["sources"].items():
        require(hashlib.sha256(Path(importlib.import_module(name).__file__).read_bytes()).hexdigest()==sha,
                "ADEval source")
    evidence={}
    for key,maps,m in cases():
        before={k:st.digest(v) for k,v in maps.items()}
        for a in maps.values():
            a.flags.writeable=False
        out=evaluate_class("Bird",maps,m,np.array([0,0,1,1]),np.array([False,False,True,True]),
                           dict.fromkeys(METHODS,.5),np.array(st.DRAWS[1:]),device="cuda")
        evidence[key]=out["calls"]
        for name,x in maps.items():
            r=evidence[key][name]
            require(before[name]==r["hash"]==st.digest(x),"prediction")
            r["returned"]={k:list(out["draws"][name,k]) if k=="official30" else
                           out["draws"][name,k].tolist()
                           for k in ("AP","pro30","pro05","trigger","official30")}
            r["repeats"]=[]
            for j,w in enumerate(st.DRAWS):
                ids=np.repeat(np.arange(4),w)
                direct=st.objects(x[ids],m[ids],"cuda",st.bounds_for(x))
                st.score(direct,[1]*4,"cuda",st.bounds_for(x),r["repeats"],f"repeat/{j}")
                r["repeats"][-1]["hist_digest"]=st.digest(direct)
    verify(evidence)
    return evidence


def verify(evidence):
    require(set(evidence)=={"base","permuted"},"cases")
    for key,maps,m in cases():
        require(set(evidence[key])==set(METHODS),"method set")
        for i,name in enumerate(METHODS):
            x=maps[name]
            r=evidence[key][name]
            require(r["hash"]==st.digest(x) and len(r["calls"])==len(r["repeats"])==3,"slots")
            h=np.asarray(r["hist"])
            st.check_hist(h)
            require(h.shape==(4,2,52),"shape")
            for j,w in enumerate(st.DRAWS):
                a,b=r["calls"][j],r["repeats"][j]
                ids=np.repeat(np.arange(4),w)
                flag=st.check_call(a,h,w,f"{name}/{j}")
                require(st.digest(h[ids])==b["hist_digest"] and
                        flag==st.check_call(b,h[ids],[1]*4,f"repeat/{j}"),"repeat")
                y=x[ids]
                pos=y[m[ids]]
                ap=sum(int((pos>=t).sum())/int((y>=t).sum()) for t in pos)/len(pos)
                u=r["returned"]
                close(u["AP"][j],ap,"paired AP")
                require(u["trigger"][j]==flag and u["official30"][j]==a["official30"]==b["official30"],"raw")
                for k,f in (("pro30","stable30"),("pro05","historical05")):
                    close(u[k][j],a[f],"returned integral")
                    close(u[k][j],b[f],"repeated object integral")
                swapped=key=="permuted" and i%2
                close(a["stable30"],([2/3,1.,0.] if swapped else [2/3,0.,1.])[j],"control")
                require(flag==(j==(2 if swapped else 1)),"trigger order")
    return True
