"""Independent audit: sealed JSON/CSV and NumPy; no models, masks, or accelerators."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .connected_reconstruction_stats import decide, dev_decision

R=Path("results/connected_reconstruction")
STAGES=("probe","fit","calibration","development","test")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def verify(cond,message):
    if not cond:raise ValueError(message)


def interval(vals,hist):
    undef=np.count_nonzero(~np.isfinite(vals))
    verify(int(hist["undefined"])==undef,"undefined")
    if np.isfinite(vals[0]):verify(abs(float(hist["point"])-vals[0])<1e-10,"point")
    if undef==0:
        qq=np.quantile(vals[1:],[1/160,.025,.975,159/160])
        for k,q in zip(("adjusted_low","low","high","adjusted_high"),qq):
            verify(abs(float(hist[k])-q)<1e-10,"interval "+k)


def test_tables(stage):
    cats=sorted(p.stem.split("-")[-1] for p in R.glob(stage+"-area-*.csv"))
    verify(len(cats)==10,"all ten classes")
    area=[]
    macro={}
    total_bound=0
    for ci,c in enumerate(cats):
        record=rows(R/f"{stage}-area-{c}.csv")
        a={(z["identity"],z["method"]):z for z in record}
        ids=[z["identity"] for z in record if z["method"]=="A"]
        views=rows(R/f"{stage}-views-{c}.csv")
        ctable=rows(R/f"{stage}-components-{c}.csv")
        comp={}
        for z in ctable:
            key=z["identity"],int(z["view"])
            k=comp.setdefault(key,[0,0,0,0,0])
            k[0]+=1;k[1]+=int(z["area"])
            if not int(z["intersects_P"]):
                k[2]+=1;k[3]+=int(z["area"]);k[4]+=int(z["TP"])
        sums={}
        for z in views:
            k=(z["identity"],z["method"]);name=k[1]
            k0,kp,kj,tp,fp=(int(z[x]) for x in ("K","KP","KJ","TP","FP"))
            v=sums.setdefault(k,[0,0,0,0,0])
            v[:]=[v[0]+k0,v[1]+tp,v[2]+fp,v[3]+int(z["domains"]),v[4]+1]
            verify(k0==tp+fp,"pixel conservation")
            for suffix,base in (("",kp),("_J",kj)):
                added,cleared=int(z["added"+suffix]),int(z["cleared"+suffix])
                verify(k0-base==added-cleared, "area delta")
                for s,n in (("added",added),("cleared",cleared)):
                    verify(int(z[s+suffix+"_TP"])+int(z[s+suffix+"_FP"])==n,"area by truth")
            if name in ("M","R","Q"):
                verify(k0<=kj and int(z["added_J"])==0,"J upper cap")
            if name=="J":
                d=int(z["domains"]);ad=int(z["added"]);m=int(z["max_domain"]);o=k0-ad
                lo=max(0,d-o)
                hi=min(ad,d-((o+m-1)//m)) if k0 else 0
                b=min(int(z["added_TP"]),m*hi)
                tr=comp.get((k[0],int(z["view"])),[0]*5)
                verify(tr==[d,k0,int(z["detached"]),int(z["removed_area"]),int(z["removed_TP"])],"component totals")
                verify(lo<=tr[2]<=hi and tr[4]<=b and b==int(z["TP_loss_bound"]),"bound")
                total_bound+=b
        byview={(z["identity"],z["method"],z["view"]):z for z in views}
        for key,z in byview.items():
            if key[1]=="R":
                verify(int(z["K"])==int(byview[key[0],"Q",key[2]]["K"]),"Q area")
        verify(len(views)==len(record)*12,"view count")
        for k,z in a.items():
            verify(sums[k]==[int(z[x]) for x in ("K","TP","FP","domains")]+[12],"object totals")
        area+=record
        y=np.array([int(a[u,"A"]["label"]) for u in ids])
        normal=y==0
        n=len(ids)
        gen=np.random.default_rng(np.random.SeedSequence(420123 if stage=="test" else 420122).spawn(10)[ci])
        if stage=="test":
            W=np.zeros((10000,n))
            for v in (0,1):
                iz=np.flatnonzero(y==v)
                W[:,iz]=gen.multinomial(len(iz),np.full(len(iz),1/len(iz)),10000)
        else:W=gen.multinomial(n,np.full(n,1/n),10000)
        W=np.vstack([np.ones(n),W]).astype(float)
        b={}
        hist={(z["method"],z["metric"]):z for z in rows(R/f"{stage}-effects-{c}.csv")}
        for k in ("A","B","P","J","I","M","R","U","Q"):
            arr=[a[u,k] for u in ids]
            K=np.array([int(z["K"]) for z in arr])
            b[k,"pixel"]=W[:,normal]@K[normal]/602112/normal.sum()
            b[k,"footprint"]=W[:,normal]@(K[normal]>0)/normal.sum()
            if stage=="test":
                for m,v,d in (("recall","TP","L"),("PRO","PROsum","regions"),("tiny","tinysum","tiny")):
                    top=W@np.array([float(z[v]) for z in arr]); bot=W@np.array([float(z[d]) for z in arr])
                    b[k,m]=np.divide(top,bot,out=np.full(len(W),np.nan),where=bot>0)
        for k in hist:
            if "-" in k[0] and k not in b:
                l,r=k[0].split("-");m=k[1]
                if (l,m) in b and (r,m) in b:b[k]=b[l,m]-b[r,m]
        for k,v in b.items():
            interval(v,hist[k]);macro.setdefault(k,[]).append(v)
    hm={(z["method"],z["metric"]):z for z in rows(R/f"{stage}-effects-macro.csv")}
    for k,v in macro.items():interval(np.mean(v,axis=0),hm[k])
    summary={k+"_domains":sum(int(a["domains"]) for a in area if a["method"]==k) for k in ("P","J","R")}
    stated=read(R/(stage+"-seal.json"))["status"]
    if stage=="development":
        verify(summary=={k:int(v) for k,v in rows(R/"development-decision.csv")[0].items()},"dev component totals")
        verify(dev_decision(summary)==stated,"dev decision")
    else:
        verify(total_bound==366,"test bound")
        summary.update({k+"_TP":sum(int(a["TP"]) for a in area if a["method"]==k) for k in ("P","J","R","M")})
        summary.update({k+"_norm_domains":sum(int(a["domains"]) for a in area if a["method"]==k and a["label"]=="0") for k in ("P","R")})
        mech=rows(R/"test-mechanism.csv")
        summary["far_delta"]=sum(int(v["added"])-int(v["cleared"]) for v in mech if v["band"]=="far" and v["lamps"]=="all" and v["method"]=="R")
        summary["bound"]=total_bound
        verify(summary=={k:int(v) for k,v in rows(R/"test-totals.csv")[0].items()},"E3 totals")
        near=rows(R/"test-near.csv")
        for z in [*near,*rows(R/"test-fixed-P50.csv")]:
            verify(abs(int(z["near"])/int(z["denominator"])-float(z["near_fpr"]))<1e-14,"near FPR")
        loo=rows(R/"test-leave-class.csv")
        checks,state=decide(hm,near,loo,summary)
        verify(state==stated and checks=={z["check"]:bool(int(z["passed"])) for z in rows(R/"test-decision.csv")},"E3 decision")
    print("verified",stage,len(cats),"classes;",stated)


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=STAGES);s=p.parse_args().stage
    n=STAGES.index(s)
    for t in STAGES[:n+1]:
        z=read(R/(t+"-seal.json"))
        verify(z["config"]==sha(R/"freeze.json"),"config")
        for f,h in z["outputs"].items():verify(sha(R/f)==h,f)
    if s in ("development","test"):test_tables(s)
    else:print("verified",s,"seal")


if __name__=="__main__":
    main()
