"""Independent check of the aggregate export using only new private class caches (no original evaluator)."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np


def rows(p):
    with p.open(encoding="utf-8", newline="") as f:return list(csv.DictReader(f))


def check(ok, what):
    if not ok:raise AssertionError(what)


def near(a,b):
    if not np.isfinite(a):
        return b=="NA"
    return math.isclose(float(a),float(b),abs_tol=2e-12,rel_tol=2e-12)


def verify(cache, public):
    cfg=json.loads((Path(__file__).parent/"protocol.json").read_text(encoding="utf-8"))
    lookup={(r["category"],r["method"],r["rule"],r["mode"]):r for r in rows(public/"operating_points.csv")}
    cis={(r["mask"],r["metric"]):r for r in rows(public/"paired_ci.csv") if r["method"]=="C20"}
    classes=cfg["classes"];draws=cfg["parameters"]["bootstrap"]
    child=np.random.SeedSequence(cfg["parameters"]["seed"]).spawn(len(classes))
    samples={};npoint=nop=0
    for ci,c in enumerate(classes):
        rec=json.loads((cache/(c+".json")).read_text(encoding="utf-8"));y=np.array(rec["labels"],bool);n=len(y)
        for m,arm in rec["methods"].items():
            for j,name in enumerate(("D0","D1","D2","D3")):
                s=np.array(arm["scores"])[:,j];pos=np.sort(s[y])[::-1];neg=s[~y]
                A=float(np.mean((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)))
                # Noninterpolated AP: sum the precision at each positive sample's attained score, weighting ties together.
                AP=float(np.mean([np.sum((s>=a)&y)/np.sum(s>=a) for a in pos]))
                pts=lookup[c,m,name,"R95"]
                check(near(A,pts["auroc"]) and near(AP,pts["ap"]),"independent ROC/AP")
                check(near(pos[math.ceil(.95*len(pos))-1],pts["threshold"]),"independent order statistic")
                npoint+=1
                for mode,cap in (("F01",1),("F05",5)):
                    vals={(int(((s>=v)&y).sum()),int(((s>=v)&(~y)).sum())) for v in np.unique(s)}
                    vals.add((0,0));tp,fp=max((a for a in vals if 100*a[1]<=cap*len(neg)),key=lambda a:(a[0],-a[1]))
                    p=lookup[c,m,name,mode]
                    check(int(p["tp"])==tp and int(p["fp"])==fp,"independent bounded FPR point")
                    nop+=1
        if "C20" not in rec["methods"]:continue
        rng=np.random.default_rng(child[ci]); w=np.zeros((draws,n),np.int16)
        for ids in (np.flatnonzero(~y),np.flatnonzero(y)):
            w[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=draws)
        arm=rec["methods"]["C20"]; base={}
        for j in (0,3):
            x=np.asarray(arm["scores"])[:,j]
            # Select threshold using ONLY sorted positives, not the full tied-curve implementation.
            ip=np.flatnonzero(y)[np.argsort(-x[y],kind="stable")]
            need=math.ceil(.95*len(ip))
            t=x[ip[np.argmax(w[:,ip].cumsum(1)>=need,axis=1)]]
            pred=x[None,:]>=t[:,None]; res={("-","fpr"):(w*(~y)*pred).sum(1)/len(x[~y])}
            for v in rec["masks"]:
                region,tiny=np.asarray(rec["masks"][v]).T
                only=(region>0)&(region==tiny)&y
                with np.errstate(invalid="ignore",divide="ignore"):
                    res[v,"tiny_only"]=(w*pred*only).sum(1)/(w*only).sum(1)
                    res[v,"tiny_joint"]=(w*pred*np.array(arm["hits"][v])).sum(1)/(w*tiny).sum(1)
            if j==0:base=res
            else:
                for key in res:samples.setdefault(key,[]).append(res[key]-base[key])
    count=0
    for k,vals in samples.items():
        if len(vals)!=len(classes): continue
        d=np.stack(vals).mean(axis=0); good=np.isfinite(d);tmp=cis[k];check(int(tmp["undefined"])==int((~good).sum()),"undefined draws")
        if good.any():
            low,high=np.percentile(d[good],[2.5,97.5],method="linear")
            check(near(low,tmp["lower95"]) and near(high,tmp["upper95"]),"paired CI")
        count+=1
    return {"status":"PASS","scope":"independent implementation on derived private inputs; not independent acquisition or unseen cohort",
            "roc_ap_r95_cells":npoint,"fpr_cap_cells":nop,"c20_bootstrap_intervals":count,"draws_per_interval":draws}
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--private",type=Path,required=True);ap.add_argument("--tables",type=Path,required=True);args=ap.parse_args()
    print(json.dumps(verify(args.private,args.tables),sort_keys=True))
