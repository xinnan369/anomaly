"""TASK-016 offline archive replay. A single stage per invocation."""
from collections import defaultdict
import hashlib
from pathlib import Path
from time import perf_counter
import sys
import traceback
import numpy as np
import torch
from scipy import ndimage

from . import bounded_area as ba, paired_local_math as q
from . import fixed_area as fa, miispr_math as mm, readout as rr
from . import ap_diagnosis as ap, decoupled as de, p2_metrics as p2
from .fixed_area_math import require, equation, average
from .resolution import E, B, P, read, rows, save, textsha, sha, table, git, rng, flags

PARENT = "c885a034cbace9c9db2ca4a5980874ce2fb98741"
E0_FIRST = "473308a84bf5c8da05a739eac94d6224bd10bb05"
BRANCH = "codex/task-016-paired-local-contrast"
ROOT = E / "task-016"
R = Path("results/paired_local_contrast")
H, F, L = ba.H, ba.J, ba.R
STAGES = ba.STAGES
METHODS = ("A", "B", "P", "J", "I", "H", "G")
FIXED = METHODS[2:]
EXTRAS = METHODS[3:]
N=602112
ERR=ba.INV
REG=ba.REG
ASSET=ba.ASSET
EPS=1e-12
fa.R,fa.ROOT=R,ROOT
EDGE=np.ones((224,224),bool)
EDGE[7:-7,7:-7]=False


def binding():
    paths=[Path("AGENTS.md"),Path("instructions/TASK-016.md"),Path("tests/attribution/test_paired_local.py"),
           *Path("tools/attribution").glob("paired_local*.py"),
           R/"freeze-before-probe-repair.json",R/"probe1-failure.json",R/"freeze-before-fit-import-repair.json",R/"fit1-failure.json",ba.FOLDS,ba.FILES,B/"thresholds.json",P/"objects.csv",P/"population.csv",
           H/"frozen.json",H/"thresholds.json",H/"assignments.csv",
           F/"freeze.json",F/"thresholds.json",F/"derived.json",
           L/"freeze.json",*H.glob("*-design.json"),
           *[repo/(s+"-seal.json") for repo in (H,F,L) for s in STAGES],
           *[H/(s+"-binding.csv") for s in STAGES[1:]]]
    return {str(p):textsha(p) for p in sorted(paths)}


def historical():
    ba.historical()
    for s in STAGES:
        z=read(L/(s+"-seal.json"))
        require(z["config"]==textsha(L/"freeze.json") and
                z["status"]==("STOP_BOUNDED_AREA_PRIMARY" if s=="test" else "PASS"),ASSET)
        for f,d in z["outputs"].items():
            require(textsha(L/f)==d,ASSET+" "+f)
    require(next(v["passed"] for v in rows(L/"test-decision.csv") if v["check"]=="distributed")=="0",ASSET)


def gate(s):
    require(git("branch","--show-current")==BRANCH and not git("status","--porcelain"),"dirty or branch conflict")
    n=STAGES.index(s)
    head=git("rev-parse","HEAD")
    require(git("rev-parse",f"HEAD~{n+3}")==PARENT and git("rev-parse",f"HEAD~{n+2}")==E0_FIRST,ASSET)
    f=R/"freeze.json"
    require(read(f)["binding"]==binding(),ASSET)
    for j,t in enumerate(STAGES[:n]):
        z=read(R/(t+"-seal.json"))
        old_probe=t=="probe"
        conf=R/"freeze-before-fit-import-repair.json" if old_probe else f
        require(z["head"]==git("rev-parse",f"HEAD~{n-j+int(old_probe)}") and z["status"]=="PASS" and z["config"]==textsha(conf),ASSET)
        for k,d in z["outputs"].items():
            require(textsha(R/k)==d, ASSET+" "+k)
    return head


def lights(c,stage,seal,raw,logs,data,assigned,g):
    n=len(raw["A"])
    bank=read(H/(c+"-design.json"))
    keep=stage=="test"
    extras={k:np.empty_like(data["A"],dtype=np.float64) for k in EXTRAS} if keep else {}
    high=np.empty_like(data["A"],dtype=np.uint8) if keep else None
    times=defaultdict(float)
    require(len(bank)==12,ASSET)
    for v in range(12):
        g.check()
        t=perf_counter()
        groups=mm.validate(bank[v]["design"])[0]
        reg=[r for r in assigned if r["category"]==c and int(r["view_index"])==v]
        require([r["phase"] for r in reg]==list("hvd") and
                all(np.array_equal(np.array(r["lamps"].split(),int)-1,j) for r,j in zip(reg,groups)),ASSET)
        f=ba.source(seal,f"{c}-{v}-lights.npz",logs)
        with np.load(f) as z:
            require(z.files==list("01234"),ASSET)
            x,yh,yv,yd=[z[str(i)] for i in range(4)]
        for item,sh in zip((x,yh,yv,yd),((32,32),(32,31),(31,32),(31,31))):
            require(item.shape==(n,10,*sh) and item.dtype==np.float32 and np.isfinite(item).all(),ASSET)
        t0=bank[v]["high"]
        require(np.isfinite(t0),ASSET)
        if stage=="fit":
            require(float(np.quantile(x,.99,method="higher"))==t0,REG+" fit P99")
        avg=raw["A"][:,v].reshape(n,32,32)
        anative=float(np.max(abs(x.mean(1)-avg)))
        require(anative<=2e-6,REG+" native mean")
        src=average(avg,(yh,yv,yd),groups)
        bnative=float(np.max(abs(src.reshape(n,-1)-raw["B"][:,v])))
        require(bnative<=2e-6,REG+" native shifted mean")
        times["archive"]+=perf_counter()-t
        err=0.
        for i in range(n):
            t=perf_counter()
            A,B0,PP=(data[k][i,v] for k in ("A","B","P"))
            X,Y=q.paired_readout(x[i],(yh[i],yv[i],yd[i]),groups)
            err=max(err,float(np.max(abs((X.sum(0,dtype=np.float64)+Y.sum(0,dtype=np.float64))/20-B0))))
            times["interpolation"]+=perf_counter()-t
            t=perf_counter()
            e,f=q.contrast(X),q.contrast(Y)
            reward=(*q.reward(e,f,groups),q.contrast(B0))
            times["local"]+=perf_counter()-t
            t=perf_counter()
            for k,ex in zip(EXTRAS,reward):
                data[k][i,v]=q.view_rank(PP,B0,A,ex)
                if keep:
                    extras[k][i,v]=ex
            if keep:
                high[i,v]=q.high_count(x[i],t0)
            times["sort"]+=perf_counter()-t
        require(err<=1e-5,REG+" 20-map mean")
        logs["replay"].append(dict(category=c,view=v,n=n,native_A=anative,native_B=bnative,mean_pixels=err,high_fit=t0))
        print(stage,c,"view",v,"Berr",err,flush=True)
    return extras,high,times


def inference(c,stage,raw,seal,assigned,g,logs):
    t=perf_counter()
    data={k:mm.pixels(raw[k]) for k in ("A","B")}
    rd=perf_counter()-t
    t=perf_counter()
    data["P"]=np.stack([q.base_rank(a,b) for a,b in zip(data["A"],data["B"])])
    data.update({k:np.empty_like(data["A"]) for k in EXTRAS})
    sort=perf_counter()-t
    extra,high,time=lights(c,stage,seal,raw,logs,data,assigned,g)
    time["readout"]=rd
    time["sort"]+=sort
    return data,extra,high,time


def fixed(c,ids,data,cuts,logs,stage,m=None,y=None,regions=None):
    threshold={k:cuts["A"] if k!="B" else cuts["B"] for k in METHODS}
    old=defaultdict(dict)
    if stage!="fit":
        f=f"test-area-{c}.csv" if stage=="test" else stage+"-area.csv"
        for z in rows(F/f):
            if z["category"]==c:
                old[z["identity"]][z["method"]]=z
    reg=defaultdict(list)
    for i,v,ix,size in regions or ():
        reg[i].append((v,ix,size))
    val={k:np.zeros((len(ids),8)) for k in METHODS}
    for i,u in enumerate(ids):
        p=data["P"][i]>cuts["A"]
        if stage=="fit":
            continue
        for k in METHODS:
            f=data[k][i]>threshold[k]
            add=f&~p
            clear=p&~f
            ct=f.sum((1,2))
            pt=p.sum((1,2))
            require(k not in FIXED or np.array_equal(ct,pt),ERR)
            K=int(ct.sum())
            if k in METHODS[:3]:
                require(K==int(old[u][k]["K"]),REG+" older K")
            val[k][i,:2]=K/N,K>0
            rec=dict(category=c,identity=u,method=k,K=K,added=int(add.sum()),
                     cleared=int(clear.sum()),new_views=int(((ct>0)&(pt==0)).sum()),
                     lost_views=int(((ct==0)&(pt>0)).sum()),edge=int(f[:,EDGE].sum()),
                     domains=0,max_domain=0)
            if m is not None:
                z=m[i]; a=f&z
                pp=p&z
                av=z.sum((1,2));tv=a.sum((1,2)); pv=pp.sum((1,2))
                tp,ll=int(tv.sum()),int(av.sum())
                if k in METHODS[:3]:
                    require(tp==int(old[u][k]["TP"]),REG+" older TP")
                ar=np.maximum(av-ct,0)
                rank=np.minimum(av,ct)-tv
                require(np.array_equal(ar+rank,av-tv),ERR)
                pro=tiny=0.
                nt=0
                for v,ix,size in reg[i]:
                    score=float(f[v].ravel()[ix].mean())
                    pro+=score
                    if size=="tiny":
                        tiny+=score
                        nt+=1
                val[k][i,2:]=[tp,ll,pro,len(reg[i]),tiny,nt]
                dt=int((add&z).sum()); rt=int((clear&z).sum())
                rec.update(label=int(y[i]),L=ll,TP=tp,FP=K-tp,
                           addedTP=dt,addedFP=rec["added"]-dt,removedTP=rt,removedFP=rec["cleared"]-rt,
                           miss=ll-tp,area_shortfall=int(ar.sum()),rank_shortfall=int(rank.sum()),
                           empty=int(ct[av==0].sum()),zero_budget_positive=int(av[pt==0].sum()),
                           PROsum=pro,regions=len(reg[i]),tinysum=tiny,tiny=nt)
                if k in FIXED:
                    require(int((pv-tv).sum())==rec["addedFP"]-rec["removedFP"],ERR)
            for v in range(12):
                lab,num=ndimage.label(f[v],np.ones((3,3)))
                largest=int(np.bincount(lab.ravel())[1:].max(initial=0))
                rec["domains"]+=num
                rec["max_domain"]=max(rec["max_domain"],largest)
                item=dict(category=c,identity=u,view=v,method=k,K=int(ct[v]),KP=int(pt[v]),
                          added=int(add[v].sum()),cleared=int(clear[v].sum()),domains=num,
                          max_domain=largest,edge=int(f[v,EDGE].sum()))
                if m is not None:
                    dt=int((add[v]&m[i,v]).sum());rt=int((clear[v]&m[i,v]).sum())
                    item.update(L=int(av[v]),TP=int(tv[v]),TPP=int(pv[v]),
                                addedTP=dt,clearedTP=rt,addedFP=item["added"]-dt,
                                clearedFP=item["cleared"]-rt,area_shortfall=int(ar[v]),
                                rank_shortfall=int(rank[v]))
                logs["views"].append(item)
            logs["area"].append(rec)
    return val


def mechanisms(c,data,extra,high,gp,cut,logs):
    bands=((0,"positive"),(6,"7px"),(5,"7-14px"),((3,4),"far"),
           (2,"abnormal_empty_view"),(1,"normal"))
    lamp_steps=((0,0),(1,3),(4,6),(7,10))
    for item,bname in bands:
        if isinstance(item,tuple):
            bg=(gp==item[0])|(gp==item[1])
        else:
            bg=gp==item
        for lo,hi in [(0,10), *lamp_steps]:
            weight=bg if (lo,hi)==(0,10) else bg&(high>=lo)&(high<=hi)
            count=int(weight.sum())
            sums={k:0. for k in ("J-I","phase_abs","J-I-positive","J-I-negative")}
            kstats={k:[0.,0,0] for k in FIXED}
            for i,w in enumerate(weight):
                j,ii,h,_=[extra[k][i][w] for k in EXTRAS]
                d=j-ii
                for k,x in (("J-I",d.sum()),("phase_abs",(2*(h-j)).sum()),
                            ("J-I-positive",np.count_nonzero(d>0)),("J-I-negative",np.count_nonzero(d<0))):
                    sums[k]+=x
                p=(data["P"][i][w]>cut)
                for k in FIXED:
                    f=data[k][i][w]>cut
                    if k in EXTRAS:kstats[k][0]+=extra[k][i][w].sum()
                    kstats[k][1]+=int((f&~p).sum())
                    kstats[k][2]+=int((p&~f).sum())
            lamps="all" if (lo,hi)==(0,10) else f"{lo}-{hi}"
            for k,(s,add,clear) in kstats.items():
                logs["mechanism"].append(dict(category=c,band=bname,lamps=lamps,method=k,n=count,
                     reward=s/count if count else None,added=add,cleared=clear))
            logs["paired-mechanism"].append(dict(category=c,band=bname,lamps=lamps,n=count,
                   same_minus_permuted=sums["J-I"]/count if count else None,
                   abs_phase_gap=sums["phase_abs"]/count if count else None,
                   positive=int(sums["J-I-positive"]),negative=int(sums["J-I-negative"])))


def test_score(c,i,ids,data,extra,high,target,cut,sealed,logs,g):
    # This function exclusively loads labels/masks, after all candidate scores are fixed.
    with np.load(target) as f:
        require(f["objects"].tolist()==ids,ASSET)
        m,y,meta=f["masks"],f["labels"],f["metadata"]
    n=len(ids)
    require(m.shape==(n,12,224,224) and m.dtype==bool and y.shape==(n,) and
            meta.shape==(n,12) and not m[y==0].any(),ASSET)
    h=next(z["mask_sha256"] for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"] if z["category"]==c)
    require(hashlib.sha256(m.tobytes()).hexdigest()==h,ASSET)
    earlier=[v for v in rows(P/"objects.csv") if v["category"]==c]
    native=[v for v in rows(H/f"test-objects-{c}.csv") if v["method"]=="M0"]
    require([v["identity"] for v in native]==ids and [v["identity"] for v in earlier]==ids,REG)
    obj=np.array([float(v["raw_score"]) for v in native])
    t=read(B/"thresholds.json")[c][0]["object"]
    fire=flags(obj,t)
    require(all(float(v["score"])==obj[j] and float(v["threshold"])==t and
                int(v["trigger"])==fire[j] and int(v["label"])==y[j] for j,v in enumerate(earlier)),REG)
    regs=rr.st.surfaces(m)
    totals=de.totals(m,y,fire,regs)
    require(all(int(v[k])==totals[k][j,1] for j,v in enumerate(earlier) for k in
                ("pixels","nonempty","all","tiny","small","large")),REG)
    pop=dict(category=c,n=n,normal=int((y==0).sum()),abnormal=int((y==1).sum()),
             views=meta.size,pixels=m.size,positive=int(m.sum()),regions=len(regs),
             tiny=sum(k=="tiny" for _,_,_,k in regs),fp=int(fire[y==0].sum()),fn=int((~fire[y==1]).sum()),
             normal_alert=int((data["P"][y==0]>cut["A"]).any((1,2,3)).sum()))
    logs["population"].append(pop)
    w=p2.bootstrap_weights(y,rng(420123,i),10000)
    require(np.array_equal(w,sealed),ASSET)
    w=np.vstack([np.ones(n,np.int16),w])
    vals=fixed(c,ids,data,cut,logs,"test",m,y,regs)
    out=ba.stats_draws(vals,w,y)
    gp,_=ap.groups(m,y)
    mechanisms(c,data,extra,high,gp,cut["A"],logs)
    extra.clear()
    g.check()
    group=torch.as_tensor(gp,device="cuda")
    totals=np.bincount(gp.ravel(),minlength=7)
    historical={(z["method"],z["metric"]):float(z["point"]) for z in rows(F/f"test-effects-{c}.csv") if z["point"]}
    oldnear={(float(z["target"]),int(z["radius"])):z for z in rows(F/"test-near.csv") if z["category"]==c and z["method"]=="P"}
    pcut=None
    for k in METHODS:
        g.check()
        x=data[k]
        v=torch.as_tensor(x,device="cuda")
        key,hh,pp,tt=rr.count_tables(v,group)
        z=de.aps(pp,tt,w,fire,g)
        for j,name in enumerate(("AP","rejection","conditional","gate_coverage")):
            out[k,name]=z[:,j]
        if c in ("Bird","Car"):
            re=[0,1,-1]
            for j,active in enumerate((np.ones(n,bool),fire)):
                require(np.max(abs(de.independent(x,m,w[re],active)-z[re,j]))<=1e-10,REG+" direct AP")
        loss=(hh*(np.diff(hh[0],prepend=0)/hh[0,-1]/hh.sum(0))).sum(1)
        require(abs(loss.sum()-1)<1e-10 and abs(loss[0]-z[0,0])<1e-10,REG+" AP decomposition")
        for rad in (7,14,28):
            logs["AP-loss"].append(dict(category=c,method=k,radius=rad,AP=loss[0],**dict(zip("ABCD",ap.project(loss,rad)[1:]))))
        for level in (.5,.75,.9):
            at=np.searchsorted(hh[0],level*hh[0,-1])
            if k=="P" and level==.5:
                pcut=float(key[at])
            for rad in (7,14):
                a=ap.project(hh[:,at],rad)
                d=ap.project(totals,rad)
                row=dict(category=c,method=k,target=level,radius=rad,cut=float(key[at]),
                         recall=a[0]/d[0],near=int(a[4]),denominator=int(d[4]),
                         near_fpr=a[4]/d[4],background=int(a[1:].sum()),normal=int(a[1]),empty=int(a[2]))
                if k=="P":
                    old=oldnear[level,rad]
                    require(row["near"]==int(old["near"]) and abs(row["near_fpr"]-float(old["near_fpr"]))<1e-12,REG+" near replay")
                logs["near"].append(row)
        if k in ("P","J"):
            require(pcut is not None,REG)
            at=x>=pcut
            for rad in (7,14):
                a=ap.project(np.bincount(gp[at],minlength=7),rad)
                d=ap.project(totals,rad)
                logs["fixed-P50"].append(dict(category=c,method=k,radius=rad,cut=pcut,
                      recall=a[0]/d[0],near=int(a[4]),denominator=int(d[4]),near_fpr=a[4]/d[4],
                      background=int(a[1:].sum()),normal=int(a[1]),empty=int(a[2])))
        del pp,tt,v
        pos,neg,official=p2.region_histograms(x,m,"cuda")
        for lim,name in ((.30,"pro30"),(.05,"pro05")):
            parts=[]
            for j in range(0,len(w),128):
                g.check()
                b=w[j:j+128].astype(float)
                parts.append(p2.integrate_histograms(b@pos,b@neg,lim))
            out[k,name]=np.concatenate(parts)
        require(abs(official-out[k,"pro30"][0])<1e-10,REG)
        if k in METHODS[:3]:
            for met in ("AP","pro30","pro05"):
                require(abs(out[k,met][0]-historical[k,met])<=1e-7,REG+" "+c+" "+k+" "+met)
        logs["operating"].extend(dict(category=c,method=k,**v0)
                 for v0 in de.operating(x,m,y,np.ones(n,bool),regs))
    pred=equation(data["P"],data["J"],m)
    diff=out["J","AP"][0]-out["P","AP"][0]
    require(abs(pred-diff)<1e-10,REG+" shared-multiset AP decomposition")
    logs["AP-identity"].append(dict(category=c,direct=diff,shared_denominator=pred))
    return out


def decide(macro,near,loo):
    def v(k,m,x): return float(macro[k,m][x])
    primary=[(k,"AP") for k in ("J-P","J-I","J-H")]
    guard=[("J-P", m) for m in ("recall","tiny","pro30","pro05")]
    defined=all(int(macro[k]["undefined"])==0 for k in primary+guard+[("J-G","AP"),("J-B","AP")])
    if not defined:
        return {"defined":False},"INCONCLUSIVE"
    selected={(r["category"],r["method"]):float(r["near_fpr"]) for r in near
              if float(r["target"])==.5 and int(r["radius"])==7 and r["method"] in ("J","P")}
    cats=sorted({c for c,k in selected})
    require(len(cats)==10 and len(selected)==20,REG)
    nd=np.array([selected[c,"J"]-selected[c,"P"] for c in cats])
    checks={
        "defined":True,
        "J-P_lower":v("J-P","AP","adjusted_low")>0,
        "J-P_point":v("J-P","AP","point")>=.005-EPS,
        "J-P_classes":int(macro["J-P","AP"]["wins"])>=7,
        "J-I_lower":v("J-I","AP","adjusted_low")>0,
        "J-H_lower":v("J-H","AP","adjusted_low")>0,
        "J-G_point":v("J-G","AP","point")>0,
        "J-B_point":v("J-B","AP","point")>=.002-EPS,
        "near_mean":float(nd.mean())<0,
        "near_classes":int((nd<0).sum())>=6,
        **{m:v("J-P",m,"low")>=-.01-EPS for _,m in guard},
        "distributed":min(float(z["difference"]) for z in loo)>=v("J-P","AP","point")/2-EPS,
    }
    order=[
        (("J-P_lower","J-P_point","J-P_classes"), "STOP_LOCAL_RANK"),
        (("J-I_lower","J-H_lower","J-G_point"),"INCONCLUSIVE_PAIRING"),
        (("J-B_point",),"STOP_BUDGET_BASELINE"),
        (("near_mean","near_classes"),"STOP_NEAR_BACKGROUND"),
        (("recall","tiny","pro30","pro05"),"STOP_LOCAL_GUARDRAIL"),
        (("distributed",),"LIMITED_SINGLE_CATEGORY"),
    ]
    return checks,next((s for keys,s in order if not all(checks[k] for k in keys)), "GO_PAIRED_LOCAL_EXPLORATORY")


def output(stage,blocks,logs,folder):
    pairs=[("J",k) for k in METHODS if k!="J"]+[("P","A")]
    for c,b in blocks.items():
        for l,r in pairs:
            for met in tuple({m for _,m in b}):
                if (l,met) in b and (r,met) in b:
                    b[l+"-"+r,met]=b[l,met]-b[r,met]
        np.savez(folder/(c+"-draws.npz"),**{k+"_"+m:v for (k,m),v in b.items()})
    agg={k:np.mean([b[k] for b in blocks.values()],axis=0) for k in next(iter(blocks.values()))}
    macro={}
    for c,vs in [*blocks.items(),("macro",agg)]:
        for (k,m),v in sorted(vs.items()):
            ar=np.quantile(v[1:],[1/120,.025,.975,119/120]) if np.isfinite(v).all() else [None]*4
            dd=[b[k,m][0] for b in blocks.values()] if c=="macro" and "-" in k else []
            row=dict(category=c,method=k,metric=m,point=float(v[0]) if np.isfinite(v[0]) else None,
                     adjusted_low=ar[0],low=ar[1],high=ar[2],adjusted_high=ar[3],
                     undefined=int((~np.isfinite(v)).sum()),wins=sum(x>0 for x in dd),
                     losses=sum(x<0 for x in dd),ties=sum(x==0 for x in dd))
            logs["effects"].append(row)
            if c=="macro":
                macro[k,m]=row
    if stage=="development":
        require(all(np.all(agg[k,m]==0) for k in ("J-P",) for m in ("pixel","footprint")),ERR)
        return "PASS"
    for name,target in dict(n=699,normal=200,abnormal=499,views=8388,pixels=420876288,
                  positive=88383,regions=5681,tiny=5645,fp=20,fn=94,normal_alert=181).items():
        require(sum(z[name] for z in logs["population"])==target,REG+" "+name)
    for rad,total in ((7,109421),(14,116211)):
        require(sum(z["near"] for z in logs["near"] if z["method"]=="P" and z["target"]==.5 and z["radius"]==rad)==total,REG)
    loo=[dict(excluded=c,difference=np.mean([b["J-P","AP"][0] for d,b in blocks.items() if d!=c])) for c in blocks]
    logs["leave-class"].extend(loo)
    checks,state=decide(macro,logs["near"],loo)
    logs["decision"].extend(dict(check=k,passed=int(v)) for k,v in checks.items())
    return state


def probe(g):
    gen=np.random.default_rng(420123)
    groups=[np.arange(3),np.arange(3,6),np.arange(6,10)]
    x=gen.uniform(size=(10,32,32)).astype(np.float32)
    arrays=[gen.uniform(size=(10,h,w)).astype(np.float32) for h,w in ((32,31),(31,32),(31,31))]
    X,Y=q.paired_readout(x,arrays,groups)
    rewards=q.reward(q.contrast(X),q.contrast(Y),groups)
    va=X.mean(0);vb=Y.mean(0)
    q.view_rank(va,vb,va,rewards[0])
    # Use the pinned TASK-015 GPU scorer fixture, covering all 12 views.
    # The earlier one-view fixture did not satisfy ADEval integral parity.
    return dict(**ba.probe(g),fixture_pixels=va.size)

@torch.inference_mode()
def main(stage):
    start=perf_counter()
    head=gate(stage)
    folder=ROOT/("fit2" if stage=="fit" else stage)
    folder.mkdir(parents=True,exist_ok=False)
    logs=defaultdict(list)
    first=set(R.iterdir())
    g=None
    state="PASS"
    try:
        g=fa.Guard(stage)
        if stage=="probe":
            logs["probe"].append(probe(g))
        else:
            seal=read(H/(stage+"-seal.json"))
            require(seal["stage"]==stage and seal["status"]==("STOP_MIISPR_AP" if stage=="test" else "PASS"),ASSET)
            assigned=[z for z in rows(H/"assignments.csv") if z["method"]=="M234"]
            cuts=read(F/"thresholds.json")
            blocks={}
            for i,c in enumerate(sorted(read(ba.FOLDS)["folds"])):
                g.check(True)
                t0=perf_counter()
                ids,raw,target,w=ba.inputs(c,i,stage,seal,logs)
                dt=perf_counter()-t0
                data,extra,high,times=inference(c,stage,raw,seal,assigned,g,logs)
                t0=perf_counter()
                if stage=="calibration":
                    rec=fa.calibrate(c,raw,ids,logs)
                    require(all(rec[k]==cuts[c][k] for k in ("A","B","P","Bcal")),REG+" calib cuts")
                    fixed(c,ids,data,cuts[c],logs,stage)
                elif stage=="development":
                    vals=fixed(c,ids,data,cuts[c],logs,stage)
                    require(all(np.array_equal(vals[k][:,:2],vals["P"][:,:2]) for k in EXTRAS),ERR)
                    blocks[c]=ba.stats_draws(vals,np.vstack([np.ones(len(ids)),w]))
                elif stage=="test":
                    blocks[c]=test_score(c,i,ids,data,extra,high,target,cuts[c],w,logs,g)
                logs["cost"].append(dict(category=c,n=len(ids),archive=dt+times["archive"],
                        readout=times["readout"],interpolation=times["interpolation"],
                        local=times["local"],sort=times["sort"],statistics=perf_counter()-t0))
                del data,extra,high,raw,target,w
                g.check(True)
                print(stage,c,"DONE",logs["cost"][-1],g.cost,flush=True)
            require(sum(z["n"] for z in logs["cost"])==dict(fit=180,calibration=60,development=59,test=699)[stage],ASSET)
            if stage=="calibration":
                require(sum(z["K"] for z in logs["budget"])==103456,REG)
            if blocks:
                state=output(stage,blocks,logs,folder)
        for k,v in logs.items():
            if k in ("effects","views","area"):
                for c in sorted(set(z["category"] for z in v)):
                    table(R/f"{stage}-{k}-{c}.csv",[z for z in v if z["category"]==c])
            elif v:
                table(R/f"{stage}-{k}.csv",v)
        require(git("rev-parse","HEAD")==head and read(R/"freeze.json")["binding"]==binding(),ASSET)
        ext={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.glob("*.npz")}
        g.check(True)
        save(R/(stage+"-seal.json"),dict(head=head,stage=stage,config=textsha(R/"freeze.json"),
              outputs={p.name:textsha(p) for p in sorted(set(R.iterdir())-first)},external=ext,
              status=state,cost=g.cost,episode_seconds=perf_counter()-start,
              python=sys.version,numpy=np.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
        print(stage,state,g.cost,flush=True)
    except Exception as ex:
        traceback.print_exc()
        status=next((s for s in (ba.LIMIT,ASSET,REG,ERR,"conflict") if s in str(ex)),
                    ASSET if isinstance(ex,(OSError,KeyError)) else "BLOCKED_IMPLEMENTATION")
        save(folder/"failure.json",dict(head=head,stage=stage,status=status,error=str(ex),cost=g.cost if g else None))
        raise


def freeze():
    require(git("rev-parse","HEAD")=="f2000473a1e25352c9944ab8f9ead33097c45d2c" and git("branch","--show-current")==BRANCH,ASSET)
    require(set(p.name for p in ROOT.iterdir())=={"probe","probe2","fit"} and not (R/"freeze.json").exists(),ASSET+" output conflict")
    require(textsha(R/"probe1-failure.json")==textsha(ROOT/"probe"/"failure.json"),ASSET)
    require(textsha(R/"fit1-failure.json")==textsha(ROOT/"fit"/"failure.json"),ASSET)
    historical()
    save(R/"freeze.json",dict(parent=PARENT,branch=BRANCH,binding=binding(),primary="J",
        score_coefficient=1,neighbor=7,n=602112,draws=10000,seeds=[420122,420123],
        stats=dict(adjusted=[1/120,119/120],other=[.025,.975]),
        caps=dict(hours=[4,4,2,2,12],rss_gib=8,gpu_gib=8,new_gib=20,free_gib=30)))


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        main(sys.argv[1])
