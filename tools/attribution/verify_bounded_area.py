"""Read-only CPU verification of sealed small tables; no large arrays or GPU."""
import csv,sys
from pathlib import Path
import numpy as np
from tools.attribution.bounded_area_math import check
R=Path("results/bounded_area")
def read(p):
    with p.open(encoding="utf-8") as f:return list(csv.DictReader(f))
def main(s):
    cats=sorted([p.stem.split("-")[-1] for p in R.glob(s+"-effects-*.csv") if not p.stem.endswith("-macro")])
    macro={(x["method"],x["metric"]):x for x in read(R/f"{s}-effects-macro.csv")}
    blocks={}
    for i,c in enumerate(cats):
        data=[v for v in read(R/(f"{s}-area-{c}.csv" if s=="test" else f"{s}-area.csv")) if v["category"]==c]
        ids=[v["identity"] for v in data if v["method"]=="A"]
        by={(v["identity"],v["method"]):v for v in data}
        n=len(ids);gen=np.random.default_rng(np.random.SeedSequence(420123 if s=="test" else 420122).spawn(10)[i])
        y=np.array([int(by[u,"A"]["label"]) for u in ids]) if s=="test" else np.zeros(n,int)
        if s=="test":
            w=np.zeros((10000,n),np.int16)
            for t in [0,1]:
                ix=np.flatnonzero(y==t);w[:,ix]=gen.multinomial(len(ix),np.full(len(ix),1/len(ix)),10000)
        else:w=gen.multinomial(n,[1/n]*n,10000)
        w=np.vstack([np.ones(n),w]); out={}
        for k in ["A","B","P","Bcal","R","C0","C","M","F","CAP"]:
            ar=[by[u,k] for u in ids]
            a=np.array([int(v["K"]) for v in ar]);base=np.array([int(v["KA"]) for v in ar])
            add=np.array([int(v["added"]) for v in ar]);clear=np.array([int(v["cleared"]) for v in ar])
            check(np.array_equal(a,base+add-clear))
            if k in ("C","C0"):check(np.all(clear==0) and np.all(add<=602))
            if k=="P":check(np.array_equal(a,base))
            normal=y==0
            out[k,"pixel"]=w[:,normal]@(a[normal]/602112)/normal.sum()
            out[k,"footprint"]=w[:,normal]@(a[normal]>0)/normal.sum()
            if s=="test":
                for metric,num,den in [("recall","TP","L"),("PRO","PROsum","regions"),("tiny","tinysum","tiny")]:
                    v=w@np.array([float(z[num]) for z in ar]);q=w@np.array([float(z[den]) for z in ar]);out[k,metric]=np.divide(v,q,out=np.full(len(w),np.nan),where=q>0)
        for k in set(k for k,m in out)-{"C"}:
            for m in ["pixel","footprint"]+(["recall","PRO","tiny"] if s=="test" else []):out["C-"+k,m]=out["C",m]-out[k,m]
        for m in ["pixel","footprint"]+(["recall","PRO","tiny"] if s=="test" else []):out["P-A",m]=out["P",m]-out["A",m]
        hist={(x["method"],x["metric"]):x for x in read(R/f"{s}-effects-{c}.csv")}
        for key,v in out.items():
            h=hist[key];check(abs(float(h["point"])-v[0])<1e-10 and int(h["undefined"])==int((~np.isfinite(v)).sum()))
            if np.isfinite(v).all():
                for a,b in zip(["lower975","low","high","upper975"],np.quantile(v[1:],[.0125,.025,.975,.9875])):check(abs(float(h[a])-b)<1e-10)
        blocks[c]=out
    for k in next(iter(blocks.values())):
        v=np.mean([x[k] for x in blocks.values()],axis=0);h=macro[k];check(abs(float(h["point"])-v[0])<1e-10)
        if np.isfinite(v).all():
            for a,b in zip(["lower975","low","high","upper975"],np.quantile(v[1:],[.0125,.025,.975,.9875])):check(abs(float(h[a])-b)<1e-10)
    print("verified",s,len(cats),"classes, count invariants and bootstrap tables")
if __name__=="__main__":main(sys.argv[1])
