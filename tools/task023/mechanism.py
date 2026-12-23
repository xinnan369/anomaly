"""Private sealed diagnostic reduction. No image, masks, or labels opened here."""
import math
import numpy as np

FIELDS=("E_C","E_R","node_C","node_R","pixel_B","pixel_C20","pixel_R20",
        "F40_node_max","F40_pixel_max","dir_C_sd","dir_R_sd",
        "dir_C_min","dir_C_max","dir_R_min","dir_R_max")
RATIOS=(("E_C","E_R"),("node_C","node_R"),("pixel_C20","pixel_R20"),("pixel_C20","pixel_B"))
STRATA=("all","normal","abnormal")


def verified_rows(rows,n,views=12):
    """Check all sealed specimen-view coordinates and numeric mechanism fields."""
    if type(rows) is not list or len(rows)!=n*views:
        raise ValueError("diagnostic coverage")
    data=np.empty((n,views,len(FIELDS)),float)
    seen=set()
    for r in rows:
        if type(r) is not dict or set(r)!=set(FIELDS)|{"i","j"}:
            raise ValueError("diagnostic fields")
        i,j=r["i"],r["j"]
        if type(i) is not int or type(j) is not int or not(0<=i<n and 0<=j<views) or (i,j) in seen:
            raise ValueError("diagnostic coordinate")
        seen.add((i,j))
        for k,name in enumerate(FIELDS):
            v=r[name]
            if type(v) not in (int,float) or not math.isfinite(v) or v<0:
                raise ValueError("diagnostic value")
            data[i,j,k]=v
        for sign in ("C","R"):
            if not r["dir_"+sign+"_min"]<=r["E_"+sign]<=r["dir_"+sign+"_max"]+1e-12:
                # A tiny allowance for analytically equal rounded endpoints.
                if not r["dir_"+sign+"_min"]-1e-12<=r["E_"+sign]<=r["dir_"+sign+"_max"]+1e-12:
                    raise ValueError("direction expectation outside range")
        if r["F40_node_max"]>2e-6 or r["F40_pixel_max"]>1e-5:
            raise ValueError("F40 numerical identity gate")
    return data


def class_draws(data,labels,weights):
    """View mean, followed by equal specimen weights within paired stratum."""
    if data.shape!=(len(labels),data.shape[1],len(FIELDS)) or not np.isfinite(data).all():
        raise ValueError("diagnostic geometry")
    y=np.asarray(labels); w=np.asarray(weights)
    if set(y)!={0,1} or w.shape[1]!=len(y) or (w<0).any() or not np.equal(w,np.floor(w)).all():
        raise ValueError("paired mechanism strata")
    obj=data.mean(1)
    result={}
    for name,ids in zip(STRATA,(np.ones(len(y),bool),y==0,y==1)):
        z=w[:,ids].sum(1)
        if not (z==ids.sum()).all(): raise ValueError("stratum count changed")
        result[name]=w[:,ids]@obj[ids]/z[:,None]
    return result,{k:float(data[...,FIELDS.index(k)].max()) for k in ("F40_node_max","F40_pixel_max")}


def div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def finite(v):
    return float(v) if np.isfinite(v) else None


def distribution(a):
    return {"point":finite(a[0]),"ordinary95":np.quantile(a[1:],[.025,.975],method="linear").tolist()
            if np.isfinite(a).all() and len(a)>1 else None}


def aggregate(class_results, maxima):
    """Ratio of class equal means vs mean of class ratios; no undefined-class deletion."""
    names=sorted(class_results)
    out={"strata":{},"F40_max_across_classes":{k:max(maxima[c][k] for c in names) for k in maxima[names[0]]}}
    for stratum in STRATA:
        a=np.stack([class_results[c][stratum] for c in names])
        macro=a.mean(0)
        pairs={}
        for num,den in RATIOS:
            ni,di=FIELDS.index(num),FIELDS.index(den)
            ratios=div(a[:,:,ni],a[:,:,di])
            primary=div(macro[:,ni],macro[:,di])
            pairs[num+"/"+den]=dict(ratio_of_class_equal_means=distribution(primary),
                class_equal_mean_of_ratios=distribution(ratios.mean(0)),
                class_ratio={c:finite(ratios[i,0]) for i,c in enumerate(names)},
                leave_one_ratio_of_equal_means={c:finite(div(np.delete(a[:,0,ni],i).mean(keepdims=True),
                                                            np.delete(a[:,0,di],i).mean(keepdims=True))[0]) if len(names)>1 else None
                                               for i,c in enumerate(names)})
        out["strata"][stratum]={"class_equal_means":{k:finite(macro[0,i]) for i,k in enumerate(FIELDS)},
            "ratios":pairs,"direction_variability_note":"Means of within-specimen-view finite-direction SD/min/max; not population orientation distribution or specimen-resampling CI."}
    return out
