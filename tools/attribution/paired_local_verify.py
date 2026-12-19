"""Only local sealed CSV/JSON, not pixel arrays, masks or GPU."""
import sys
import numpy as np
from .paired_local import decide, R, STAGES, EXTRAS, read, rows, textsha, rng, p2, require


def main(s):
    for prev in STAGES[:STAGES.index(s)+1]:
        z=read(R/(prev+"-seal.json"))
        cfg="freeze-before-fit-import-repair.json" if prev=="probe" else "freeze.json"
        require(z["config"]==textsha(R/cfg))
        for k,h in z["outputs"].items():
            require(textsha(R/k)==h,k)
    if s not in ("development","test"):
        return
    blocks={}
    cats=sorted(p.stem.split("-")[-1] for p in R.glob(s+"-views-*.csv"))
    require(len(cats)==10)
    for j,c in enumerate(cats):
        area=rows(R/f"{s}-area-{c}.csv")
        views=rows(R/f"{s}-views-{c}.csv")
        by={(v["identity"],v["method"]):v for v in area}
        ids=[v["identity"] for v in area if v["method"]=="A"]
        require(len(set(ids))==len(ids) and len(views)==len(area)*12)
        sums={}
        seen=set()
        for v in views:
            u,k,w=v["identity"],v["method"],int(v["view"])
            require((u,k,w) not in seen and 0<=w<12)
            seen.add((u,k,w))
            K,P,ad,cl=[int(v[z]) for z in ("K","KP","added","cleared")]
            require(K==P+ad-cl)
            if k in EXTRAS:
                require(K==P and ad==cl)
                if s=="test":
                    require(int(v["TP"])-int(v["TPP"])==int(v["clearedFP"])-int(v["addedFP"]))
            q=sums.setdefault((u,k),np.zeros(3,int))
            q+=np.array([K,ad,cl])
        for uk,v in by.items():
            require(np.array_equal(sums[uk],[int(v[z]) for z in ("K","added","cleared")]))
        n=len(ids)
        y=np.array([int(by[u,"A"]["label"]) for u in ids]) if s=="test" else np.zeros(n,int)
        normal=y==0
        gen=rng(420123 if s=="test" else 420122,j)
        w=p2.bootstrap_weights(y,gen,10000) if s=="test" else gen.multinomial(n,[1/n]*n,10000)
        w=np.vstack([np.ones(n),w]).astype(float)
        raw={}
        for k in ("A","B","P",*EXTRAS):
            a=[by[u,k] for u in ids]
            aa=np.array([int(v["K"]) for v in a])
            raw[k,"pixel"]=w[:,normal]@aa[normal]/normal.sum()/602112
            raw[k,"footprint"]=w[:,normal]@(aa[normal]>0)/normal.sum()
            if s=="test":
                for name,f,g in (("recall","TP","L"),("PRO","PROsum","regions"),("tiny","tinysum","tiny")):
                    div=w@np.array([float(v[g]) for v in a])
                    weighted=w@np.array([float(v[f]) for v in a])
                    raw[k,name]=np.divide(weighted,div,out=np.full(len(w),np.nan),where=div>0)
        expected={(r["method"],r["metric"]):r for r in rows(R/f"{s}-effects-{c}.csv")}
        for k,m in expected.keys()-raw.keys():
            if "-" in k:
                a,b=k.split("-")
                if (a,m) in raw and (b,m) in raw:raw[k,m]=raw[a,m]-raw[b,m]
        verify(raw,expected)
        blocks[c]=raw
    macro={(v["method"],v["metric"]):v for v in rows(R/f"{s}-effects-macro.csv")}
    verify({k:np.mean([v[k] for v in blocks.values()],axis=0) for k in next(iter(blocks.values()))},macro)
    if s=="test":
        near=rows(R/"test-near.csv")
        for v in near:
            require(abs(int(v["near"])/int(v["denominator"])-float(v["near_fpr"]))<1e-14)
        cvals={c:float(next(z["point"] for z in rows(R/f"test-effects-{c}.csv")
                             if z["method"]=="J-P" and z["metric"]=="AP")) for c in cats}
        loo=rows(R/"test-leave-class.csv")
        for z in loo:
            require(abs(np.mean([v for c,v in cvals.items() if c!=z["excluded"]])-float(z["difference"]))<1e-12)
        checks,state=decide(macro,near,loo)
        require(state==read(R/"test-seal.json")["status"])
        require(checks=={v["check"]:bool(int(v["passed"])) for v in rows(R/"test-decision.csv")})
    print("verified",s,len(cats),"classes: view/area identities, reconstructed draw intervals and stored hashes")


def verify(values,sealed):
    for k,v in values.items():
        z=sealed[k]
        require(abs(float(z["point"])-v[0])<1e-10 and int(z["undefined"])==int((~np.isfinite(v)).sum()),str(k))
        if np.isfinite(v).all():
            for col,x in zip(("adjusted_low","low","high","adjusted_high"),
                             np.quantile(v[1:],[1/120,.025,.975,119/120])):
                require(abs(float(z[col])-x)<1e-10,str(k))


if __name__=="__main__":
    main(sys.argv[1])
