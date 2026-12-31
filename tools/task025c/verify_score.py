"""TASK-025C independent verification: sort/search, separate AP implementation.

The same declared PCG64 bootstrap law is generated independently. The primary
metrics are recomputed from private sealed arrays (no supplied intermediate
tables, no calls into score.py). Only aggregate values and pass/fail returned.
"""
import numpy as np


def one_arm(scores, masks, weights):
    x=np.asarray(scores);m=np.asarray(masks)
    if x.shape!=m.shape or m.dtype!=bool or not np.isfinite(x).all():
        raise ValueError("invalid independent arm input")
    # Independent tables via monotonic search in *object-specific* sorted lists.
    positive=np.unique(x[m])[::-1]
    if not len(positive):
        return np.full(len(weights),np.nan)
    n=len(x)
    cumulative_pos=np.empty((n,len(positive)),dtype=float)
    cumulative_all=np.empty_like(cumulative_pos)
    for i in range(n):
        a=np.sort(x[i].ravel())
        b=np.sort(x[i][m[i]])
        cumulative_all[i]=len(a)-np.searchsorted(a,positive,side="left")
        cumulative_pos[i]=len(b)-np.searchsorted(b,positive,side="left")
    def batch(w):
        rp=w@cumulative_pos
        rt=w@cumulative_all
        first=np.diff(rp,axis=1,prepend=0)
        # Direct precision-recall formula using normalized recall increments.
        denom=rp[:,-1:]
        increments=np.divide(first,denom,out=np.zeros_like(first),where=denom>0)
        precision=np.divide(rp,rt,out=np.zeros_like(rp),where=rt>0)
        z=np.sum(increments*precision,axis=1)
        z[denom[:,0]==0]=np.nan
        return z
    bsize=max(1,min(24,12_000_000//len(positive)))
    return np.concatenate([batch(w.astype(float)) for w in np.array_split(weights,max(1,(len(weights)+bsize-1)//bsize))])


def independently_recompute(cohort,draws=10000):
    if sorted(cohort)!=["gear","screw"] or draws<1:
        raise ValueError("expected two named categories and positive draws")
    seeds=np.random.SeedSequence(420253).spawn(2)
    ans={}
    for c,seed in zip(("gear","screw"),seeds):
        entry=cohort[c];y=np.asarray(entry["labels"]);m=np.asarray(entry["masks"])
        if y.ndim!=1 or set(y.tolist())!={0,1} or len(y)!=len(m) or m[y==0].any():
            raise ValueError("invalid label/mask strata")
        rng=np.random.Generator(np.random.PCG64(seed))
        weights=np.ones((draws+1,len(y)),dtype=np.int64)
        for status in [0,1]:
            inds=np.where(y==status)[0];n=len(inds)
            weights[1:,inds]=rng.multinomial(n,np.repeat(1/n,n),draws)
        ans[c]={k:one_arm(entry["predictions"][6][0][k],m,weights) for k in ["B","C","Full"]}
    result={
        "class_ap":{c:{k:(float(v[0]) if np.isfinite(v[0]) else None) for k,v in d.items()} for c,d in ans.items()},
        "contrasts":{}
    }
    for ref in ["B","Full"]:
        d=[(ans[c]["C"]-ans[c][ref])*100 for c in ("gear","screw")]
        macro=(d[0]+d[1])/2
        vals=macro[1:][np.isfinite(macro[1:])]
        def q(a):
            return np.quantile(vals,a,method="linear").tolist() if len(vals) else None
        result["contrasts"]["C-"+ref]={"point_pp":float(macro[0]) if np.isfinite(macro[0]) else None,
            "ordinary95":q([.025,.975]),"adjusted97_5":q([.0125,.9875]),
            "undefined":draws-len(vals),"positive_classes":sum(int(a[0]>0) for a in d),
            "class_delta_pp":{c:float(a[0]) if np.isfinite(a[0]) else None for c,a in zip(("gear","screw"),d)}}
    return result


def verify_primary(cohort,reported,*,draws=10000,tol=1e-9):
    independent=independently_recompute(cohort,draws)
    if reported.get("draws")!=draws or reported.get("seed")!=420253:
        raise ValueError("bootstrap metadata mismatch")
    checks=[]
    def same(a,b):
        if isinstance(a,dict):
            return isinstance(b,dict) and set(a).issubset(b) and all(same(v,b[k]) for k,v in a.items())
        if a is None or b is None:return a is b
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return abs(a-b)<=tol
    for field in independent:
        checks.append(same(independent[field],reported[field]))
    # Independently apply both gates to the recomputed values.
    for ref,row in independent["contrasts"].items():
        verdict="INCONCLUSIVE_UNDEFINED"
        if not row["undefined"] and row["point_pp"] is not None:
            lower=row["adjusted97_5"][0]
            ok=(row["point_pp"]>=.2 and lower>0 and row["positive_classes"]==2) if ref=="C-B" else lower>-.2
            verdict="PASS" if ok else "NOT_ESTABLISHED"
        checks.append(verdict==reported["contrasts"][ref]["verdict"])
    if not all(checks):
        raise ValueError("independent primary metric/interval/verdict mismatch")
    return dict(status="PASS",draws=draws,seed=420253,
                absolute_tolerance=tol,checks=len(checks),independent=independent)
