"""TASK-017 offline, configured runner; run from repository root."""
import argparse
from collections import defaultdict
import hashlib
import json
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from . import paired_local as pl, paired_local_math as q
from . import connected_reconstruction_math as cm
from .connected_reconstruction_stats import decide, dev_decision
from . import fixed_area as fa, miispr_math as mm, readout as rr
from . import ap_diagnosis as ap, decoupled as de, p2_metrics as p2
from .resolution import B, P, read, rows, save, textsha, sha, table, rng, flags
from .fixed_area_math import require, equation, average

PARENT="0ef5f014fb283d3820270b087a9de74e79101b97"
BRANCH="research/task-017-connected-reconstruction"
R=Path("results/connected_reconstruction")
H,F,L=pl.H,pl.F,pl.L
D=pl.R
STAGES=("probe","fit","calibration","development","test")
METHODS=("A","B","P","J","I","M","R","U","Q")
EXTRAS=METHODS[3:]
N=12*224*224
EDGE=pl.EDGE
ASSET="BLOCKED_ASSET"
REG="BLOCKED_BASELINE_REGRESSION"
ERR="BLOCKED_INVARIANT"
LIMIT="BLOCKED_RESOURCE"
CONFLICT="BLOCKED_CONFLICT"
CFG=None
ROOT=None
DEVICE=None


def git(*cmd):
    return subprocess.check_output([CFG.git,*cmd]).decode().strip()


def bind():
    paths=[Path("AGENTS.md"),Path("instructions/TASK-017.md"),Path("tests/attribution/test_connected_reconstruction.py"),
           *Path("tools/attribution").glob("connected_reconstruction*"),*map(Path,[
               "tools/attribution/paired_local.py","tools/attribution/paired_local_math.py",
               "tools/attribution/fixed_area_math.py","tools/attribution/miispr_math.py",
               "tools/attribution/readout.py","tools/attribution/decoupled.py","tools/attribution/p2_metrics.py",
               "tools/attribution/ap_diagnosis.py"]),*pl.binding(),
           D/"freeze.json",D/"freeze-before-fit-import-repair.json",D/"freeze-before-probe-repair.json",
           D/"fit1-failure.json",D/"probe1-failure.json",*[D/(s+"-seal.json") for s in STAGES]]
    return {str(p):textsha(p) for p in sorted(set(map(Path,paths)))}


def historical():
    pl.historical()
    for s in STAGES:
        z=read(D/(s+"-seal.json"))
        conf=D/("freeze-before-fit-import-repair.json" if s=="probe" else "freeze.json")
        require(z["config"]==textsha(conf) and z["status"]==("STOP_LOCAL_RANK" if s=="test" else "PASS"),ASSET)
        for k,d in z["outputs"].items():require(textsha(D/k)==d,ASSET+" "+k)
    t=0;l=0;a=0;m=0;count=0
    for f in sorted(D.glob("test-views-*.csv")):
        for z in rows(f):
            if z["method"]!="J":continue
            k,ad,domain,maxd,b,tp=(int(z[x]) for x in ("K","added","domains","max_domain","addedTP","TP"))
            _,_,delta=cm.geometry_bound(k,ad,domain,maxd,b)
            l+=delta; t+=tp; m+=tp-b
            if k>0 and k==ad:
                a+=k;count+=1;require(tp==0,REG+" isolated view")
    require((t,l,m,count,a)==(69226,366,68716,56,102),REG+" history bound")
    return dict(TP_J=t,loss_bound=l,TP_M=m,unseeded_views=count,unseeded_area=a)


def freeze():
    require(git("branch","--show-current")==BRANCH and git("rev-parse","HEAD")==PARENT,CONFLICT)
    require(not ROOT.exists() and not (R/"freeze.json").exists(),CONFLICT)
    save(R/"freeze.json",dict(parent=PARENT,branch=BRANCH,binding=bind(),near_radius=[7,14],
         seed=420170,draw_seeds=[420122,420123],draws=10000,neighbours=8,tiny=196,primary="R",
         quantiles=[1/160,.025,.975,159/160],stage_caps_hours=[4,4,2,2,12],
         caps_GiB=dict(rss=8,allocated=8,new_bytes=20,free=30),before_run=historical()))


def gate(stage):
    n=STAGES.index(stage)
    head=git("rev-parse","HEAD")
    require(git("branch","--show-current")==BRANCH and not git("status","--porcelain"),CONFLICT)
    require(git("rev-parse",f"HEAD~{n+1}")==PARENT,CONFLICT)
    conf=R/"freeze.json"
    require(read(conf)["binding"]==bind(),ASSET+" binding")
    for j,s in enumerate(STAGES[:n]):
        z=read(R/(s+"-seal.json"))
        require(z["config"]==textsha(conf) and z["status"]=="PASS" and z["head"]==git("rev-parse",f"HEAD~{n-j}"),ASSET+" stage receipt")
        for k,d in z["outputs"].items():require(textsha(R/k)==d,ASSET+" stage output")
    return head


class Guard:
    def __init__(self,stage):
        self.start=perf_counter()
        self.limit=[4,4,2,2,12][STAGES.index(stage)]*3600
        if stage=="fit":
            self.limit-=read(R/"probe-seal.json")["cost"]["seconds"]+CFG.e0_elapsed_seconds
        self.low=2**63
        self.bytes=0
        self.calls=0
        signal.signal(signal.SIGALRM,self.timeout)
        signal.alarm(max(1,int(self.limit)))
        if DEVICE.type=="cuda":
            torch.cuda.set_per_process_memory_fraction(min(1,8*2**30/torch.cuda.get_device_properties(DEVICE).total_memory),DEVICE)
        self.check(True)
    def timeout(self,*_):raise RuntimeError(LIMIT)
    def check(self,refresh=False):
        self.calls+=1
        if refresh:self.bytes=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        if refresh or self.calls%100==0:self.low=min(self.low,shutil.disk_usage(ROOT).free)
        self.cost=dict(seconds=perf_counter()-self.start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
                       gpu=torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type=="cuda" else 0,free=self.low,bytes=self.bytes)
        require(self.cost["seconds"]<self.limit and max(self.cost["rss"],self.cost["gpu"])<=8*2**30 and
                self.low>=30*2**30 and self.bytes<=20*2**30,LIMIT)


def verified(root,relative,record,logs):
    base=root.resolve(strict=True)
    path=(base/relative).resolve(strict=True)
    require(path.is_relative_to(base),ASSET+" mapping outside root")
    size=path.stat().st_size
    require(size==record.get("bytes",record.get("size")) and sha(path)==record["sha256"],ASSET+" "+str(relative))
    logs["inputs"].append(dict(logical_root="targets" if root==CFG.targets else "history",relative=str(relative).replace("\\","/"),
                              bytes=size,sha256=record["sha256"]))
    return path


def source(seal,key,logs):
    return verified(CFG.history,Path(seal["attempt"])/key,seal["external"][key],logs)


def inputs(c,i,s,seal,logs):
    roles=read(fa.FOLDS)["folds"][c]
    target=None
    if s=="test":
        k=c+"-targets.npz"
        target=verified(CFG.targets,Path(k),read(fa.FILES)[k],logs)
        with np.load(target) as f:ids=f["objects"].tolist()
        require(set(ids).isdisjoint(sum(roles.values(),[])),ASSET)
    else:ids=roles[s]
    n=len(ids)
    require(n==len(set(ids)) and len(set(sum(roles.values(),[])))==sum(map(len,roles.values())),ASSET)
    dig=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    refs=[z for z in rows(H/(s+"-binding.csv")) if z["category"]==c]
    require(len(refs)==12 and all(z["ids"]==dig and int(z["n"])==n and int(z["view"])==j for j,z in enumerate(refs)),ASSET)
    with np.load(source(seal,c+"-native.npz",logs)) as f:
        require(f.files==mm.KEYS,ASSET)
        raw={k:f[v] for k,v in (("A","M0"),("B","M2"))}
    for k,side in (("A",32),("B",63)):
        require(raw[k].shape==(n,12,side*side) and raw[k].dtype==np.float32 and np.isfinite(raw[k]).all(),ASSET)
    w=np.load(source(seal,c+"-weights.npy",logs)) if s in ("development","test") else None
    if s=="development":require(np.array_equal(w,rng(420122,i).multinomial(n,[1/n]*n,10000)),ASSET)
    return ids,raw,target,w


def lights(c,stage,seal,raw,logs,data,assigned,g):
    n=len(raw["A"])
    bank=read(H/(c+"-design.json"))
    keep=stage=="test"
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
        f=source(seal,f"{c}-{v}-lights.npz",logs)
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
            reward=q.reward(e,f,groups)[:2]
            times["local"]+=perf_counter()-t
            t=perf_counter()
            jp=q.view_rank(PP,B0,A,reward[0])
            ip=q.view_rank(PP,B0,A,reward[1])
            times["sort"]+=perf_counter()-t
            t=perf_counter()
            rc,steps=cm.reconstruct(PP,jp)
            uc,usteps=cm.reconstruct(PP,ip)
            elapsed=perf_counter()-t
            times["connected"]+=elapsed
            times["view_peak"]=max(times["view_peak"],elapsed)
            times["max_iterations"]=max(times["max_iterations"],steps,usteps)
            t=perf_counter()
            key=B0.astype(np.float64)+reward[0]
            qp=cm.matched(rc,jp,key,B0,A)
            for k,value in (("J",jp),("I",ip),("M",np.minimum(PP,jp)),("R",rc),("U",uc),("Q",qp)):
                data[k][i,v]=value
            if keep:
                high[i,v]=q.high_count(x[i],t0)
            times["sort"]+=perf_counter()-t
        require(err<=1e-5,REG+" 20-map mean")
        logs["replay"].append(dict(category=c,view=v,n=n,native_A=anative,native_B=bnative,mean_pixels=err,high_fit=t0))
        print(stage,c,"view",v,"Berr",err,flush=True)
    return high,times


def inference(c,stage,raw,seal,assigned,g,logs):
    t=perf_counter()
    data={k:mm.pixels(raw[k]) for k in ("A","B")}
    rd=perf_counter()-t
    t=perf_counter()
    data["P"]=np.stack([q.base_rank(a,b) for a,b in zip(data["A"],data["B"])])
    data.update({k:np.empty_like(data["A"]) for k in EXTRAS})
    sort=perf_counter()-t
    high,time=lights(c,stage,seal,raw,logs,data,assigned,g)
    time["readout"]=rd
    time["sort"]+=sort
    return data,high,time




def fixed(c,ids,data,cuts,logs,stage,m=None,y=None,regions=None):
    cut={k:cuts["B"] if k=="B" else cuts["A"] for k in METHODS}
    file=f"{stage}-area-{c}.csv"
    old={(z["identity"],z["method"]):z for z in rows(D/file)}
    view_old={(z["identity"],z["method"],int(z["view"])):z for z in rows(D/f"{stage}-views-{c}.csv") if z["method"] in ("P","J","I")}
    reg=defaultdict(list)
    for i,v,ix,size in regions or ():
        reg[i].append((v,ix,size))
    vals={k:np.zeros((len(ids),8)) for k in METHODS}
    for i,u in enumerate(ids):
        p=data["P"][i]>cut["P"];j=data["J"][i]>cut["J"]
        gm=np.zeros_like(p) if m is None else m[i]
        for k in METHODS:
            f=data[k][i]>cut[k]
            ct=f.sum((1,2)); lp=p.sum((1,2))
            expand=f&~p; clear=p&~f
            expand_j=f&~j; clear_j=j&~f
            require(k not in ("M","R","Q") or not expand_j.any(),ERR+" subset")
            require(k not in ("M","R","U","Q") or np.all(ct<=lp),ERR+" view area")
            require(k!="Q" or np.array_equal(ct,(data["R"][i]>cut["R"]).sum((1,2))),ERR)
            hit=(f&gm).sum((1,2));truth=gm.sum((1,2))
            K=int(ct.sum()); TP=int(hit.sum()); L=int(truth.sum())
            if k in ("A","B","P","J","I"):
                require(K==int(old[u,k]["K"]) and (m is None or TP==int(old[u,k]["TP"])),REG+" archive K/TP")
            val=dict(category=c,identity=u,method=k,K=K,TP=TP,FP=K-TP,L=L,
                     added=int(expand.sum()),cleared=int(clear.sum()),added_J=int(expand_j.sum()),cleared_J=int(clear_j.sum()),
                     addedTP=int((expand&gm).sum()),clearedTP=int((clear&gm).sum()),
                     addedFP=int((expand&~gm).sum()),clearedFP=int((clear&~gm).sum()),
                     domains=0,max_domain=0,edge=int(f[:,EDGE].sum()),n_views=int((ct>0).sum()),
                     zero_budget_positive=int(truth[lp==0].sum()),empty=int(ct[truth==0].sum()),
                     label=int(y[i]) if y is not None else 0,
                     area_shortfall=int(np.maximum(truth-ct,0).sum()),rank_shortfall=int((np.minimum(truth,ct)-hit).sum()))
            pro=tiny=0.
            nt=0
            for v,ix,size in reg[i]:
                vv=float(f[v].ravel()[ix].mean());pro+=vv
                if size=="tiny":tiny+=vv;nt+=1
            val.update(PROsum=pro,regions=len(reg[i]),tinysum=tiny,tiny=nt)
            for v in range(12):
                count,pcount=int(ct[v]),int(lp[v])
                labels,n=cm.label(f[v],structure=cm.N8)
                area=np.bincount(labels.ravel(),minlength=n+1)[1:]
                largest=int(area.max(initial=0))
                val["domains"]+=n;val["max_domain"]=max(largest,val["max_domain"])
                if k in ("P","J","I"):
                    hist=view_old[u,k,v]
                    require(count==int(hist["K"]) and n==int(hist["domains"]) and
                            (m is None or int(hit[v])==int(hist["TP"])),REG+" prior view")
                row=dict(category=c,identity=u,method=k,view=v,K=count,KP=pcount,KJ=int(j[v].sum()),
                         L=int(truth[v]),TP=int(hit[v]),FP=count-int(hit[v]),domains=n,
                         max_domain=largest,edge=int(f[v,EDGE].sum()),label=val["label"])
                for tag,mask in (("added",expand[v]),("cleared",clear[v]),("added_J",expand_j[v]),("cleared_J",clear_j[v])):
                    tp=int((gm[v]&mask).sum());pixels=int(mask.sum())
                    row[tag]=pixels;row[tag+"_TP"]=tp;row[tag+"_FP"]=pixels-tp
                pp=int((p[v]&gm[v]).sum());jj=int((j[v]&gm[v]).sum())
                for tag,base,btp in (("",pcount,pp),("_J",row["KJ"],jj)):
                    a,b="added"+tag,"cleared"+tag
                    require(count-base==row[a]-row[b] and int(hit[v])-btp==row[a+"_TP"]-row[b+"_TP"],ERR+" changes")
                if k=="J":
                    rf,ll,touch=cm.retained(data["P"][i,v],data["J"][i,v],cut["P"])
                    require(np.array_equal(ll,labels),ERR)
                    require(np.array_equal(rf,data["R"][i,v]>cut["R"]),ERR+" independent binary")
                    positive=np.bincount(ll[gm[v]],minlength=n+1)[1:]
                    dropped=~touch[1:]
                    lo,hi,tp_bound=cm.geometry_bound(count,row["added"],n,largest,row["added_TP"])
                    drop_tp=int(positive[dropped].sum()); drop_pixels=int(area[dropped].sum())
                    require(lo<=int(dropped.sum())<=hi and drop_tp<=tp_bound,ERR+" archive bound")
                    row.update(detached=int(dropped.sum()),removed_area=drop_pixels,removed_TP=drop_tp,
                               removed_FP=drop_pixels-drop_tp,detached_lower=lo,detached_upper=hi,TP_loss_bound=tp_bound)
                    for ix,(size,tp,det) in enumerate(zip(area,positive,dropped),1):
                        logs["components"].append(dict(category=c,identity=u,view=v,component=ix,
                               area=int(size),intersects_P=int(not det),TP=int(tp),FP=int(size-tp),
                               contains_positive=int(tp>0),label=val["label"]))
                if k=="U":
                    expect,_,_=cm.retained(data["P"][i,v],data["I"][i,v],cut["U"])
                    require(np.array_equal(expect,f[v]),ERR+" U binary")
                logs["views"].append(row)
            logs["area"].append(val)
            vals[k][i]=[K/N,K>0,TP,L,pro,len(reg[i]),tiny,nt]
    return vals


def mechanisms(c,data,high,gp,cut,logs):
    bands=((0,"positive"),(6,"7px"),(5,"7-14px"),((3,4),"far"),
           (2,"abnormal_empty_view"),(1,"normal"))
    for item,name in bands:
        for lo,hi in ((0,10),(0,0),(1,3),(4,6),(7,10)):
            result={k:np.zeros(6,np.int64) for k in METHODS}
            for i,z in enumerate(gp):
                keep=((z==3)|(z==4)) if isinstance(item,tuple) else z==item
                keep&=(high[i]>=lo)&(high[i]<=hi)
                p=data["P"][i][keep]>cut["P"]
                j=data["J"][i][keep]>cut["J"]
                for k,r in result.items():
                    f=data[k][i][keep]>cut["B" if k=="B" else "A"]
                    r += [keep.sum(),f.sum(),(f&~p).sum(),(p&~f).sum(),(f&~j).sum(),(j&~f).sum()]
            for k,(n,k0,ad,cl,aj,cj) in result.items():
                logs["mechanism"].append(dict(category=c,band=name,lamps="all" if (lo,hi)==(0,10) else f"{lo}-{hi}",
                      method=k,n=n,K=k0,added=ad,cleared=cl,added_J=aj,cleared_J=cj))


def test_score(c,i,ids,data,high,target,cut,sealed,logs,g):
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
    out=pl.ba.stats_draws(vals,w,y)
    gp,_=ap.groups(m,y)
    mechanisms(c,data,high,gp,cut,logs)
    g.check()
    group=torch.as_tensor(gp,device=DEVICE)
    totals=np.bincount(gp.ravel(),minlength=7)
    historical={(z["method"],z["metric"]):float(z["point"]) for z in rows(D/f"test-effects-{c}.csv") if z["point"]}
    oldnear={(float(z["target"]),int(z["radius"])):z for z in rows(D/"test-near.csv") if z["category"]==c and z["method"]=="P"}
    pcut=None
    for k in ("P",*(k for k in METHODS if k!="P")):
        g.check()
        x=data[k]
        v=torch.as_tensor(x,device=DEVICE)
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
        if pcut is not None:
            require(pcut is not None,REG)
            at=x>=pcut
            for rad in (7,14):
                a=ap.project(np.bincount(gp[at],minlength=7),rad)
                d=ap.project(totals,rad)
                logs["fixed-P50"].append(dict(category=c,method=k,radius=rad,cut=pcut,
                      recall=a[0]/d[0],near=int(a[4]),denominator=int(d[4]),near_fpr=a[4]/d[4],
                      background=int(a[1:].sum()),normal=int(a[1]),empty=int(a[2])))
        del pp,tt,v
        pos,neg,official=p2.region_histograms(x,m,str(DEVICE))
        for lim,name in ((.30,"pro30"),(.05,"pro05")):
            parts=[]
            for j in range(0,len(w),128):
                g.check()
                b=w[j:j+128].astype(float)
                parts.append(p2.integrate_histograms(b@pos,b@neg,lim))
            out[k,name]=np.concatenate(parts)
        require(abs(official-out[k,"pro30"][0])<1e-10,REG)
        if k in ("A","B","P","J","I"):
            for met in ("AP","pro30","pro05"):
                require(abs(out[k,met][0]-historical[k,met])<=1e-7,REG+" "+c+" "+k+" "+met)
        logs["operating"].extend(dict(category=c,method=k,**v0)
                 for v0 in de.operating(x,m,y,np.ones(n,bool),regs))
    pred=equation(data["Q"],data["R"],m)
    diff=out["R","AP"][0]-out["Q","AP"][0]
    require(abs(pred-diff)<1e-10,REG+" shared-multiset AP decomposition")
    logs["AP-identity"].append(dict(category=c,direct=diff,shared_denominator=pred))
    return out




def output(stage,blocks,logs,folder):
    pairs=[("R",k) for k in METHODS if k!="R"]+[("P","A")]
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
            ar=np.quantile(v[1:],[1/160,.025,.975,159/160]) if np.isfinite(v).all() else [None]*4
            dd=[b[k,m][0] for b in blocks.values()] if c=="macro" and "-" in k else []
            row=dict(category=c,method=k,metric=m,point=float(v[0]) if np.isfinite(v[0]) else None,
                     adjusted_low=ar[0],low=ar[1],high=ar[2],adjusted_high=ar[3],
                     undefined=int((~np.isfinite(v)).sum()),wins=sum(x>0 for x in dd),
                     losses=sum(x<0 for x in dd),ties=sum(x==0 for x in dd))
            logs["effects"].append(row)
            if c=="macro":
                macro[k,m]=row
    areas=logs["area"]
    summary={k+"_domains":sum(a["domains"] for a in areas if a["method"]==k) for k in ("P","J","R")}
    if stage=="development":
        require(summary["P_domains"]==1269 and summary["J_domains"]==1530,REG+" dev domains")
        for k in ("P","J"):
            require(sum(a["K"] for a in areas if a["method"]==k)==117830,REG+" dev area")
        logs["decision"].append(dict(**summary))
        return dev_decision(summary)
    for name,target in dict(n=699,normal=200,abnormal=499,views=8388,pixels=420876288,
                  positive=88383,regions=5681,tiny=5645,fp=20,fn=94,normal_alert=181).items():
        require(sum(z[name] for z in logs["population"])==target,REG+" "+name)
    for rad,total in ((7,109421),(14,116211)):
        require(sum(z["near"] for z in logs["near"] if z["method"]=="P" and z["target"]==.5 and z["radius"]==rad)==total,REG)
    loo=[dict(excluded=c,difference=np.mean([b["R-P","AP"][0] for d,b in blocks.items() if d!=c])) for c in blocks]
    logs["leave-class"].extend(loo)
    summary.update({k+"_TP":sum(a["TP"] for a in areas if a["method"]==k) for k in ("P","J","R","M")})
    summary.update({k+"_norm_domains":sum(a["domains"] for a in areas if a["method"]==k and a["label"]==0) for k in ("P","R")})
    summary["far_delta"]=sum(v["added"]-v["cleared"] for v in logs["mechanism"] if v["band"]=="far" and v["lamps"]=="all" and v["method"]=="R")
    summary["bound"]=sum(v["TP_loss_bound"] for v in logs["views"] if v["method"]=="J")
    require(summary["bound"]==366 and summary["J_TP"]==69226 and summary["P_TP"]==69136 and summary["M_TP"]==68716 and 68860<=summary["R_TP"]<=69226,REG+" TP bound")
    for k in ("P","J"):
        require(sum(a["K"] for a in areas if a["method"]==k)==5581054,REG+" total area")
    logs["totals"].append(summary)
    checks,state=decide(macro,logs["near"],loo,summary)
    logs["decision"].extend(dict(check=k,passed=int(v)) for k,v in checks.items())
    return state




def probe(g):
    gen=np.random.default_rng(420123)
    a=gen.random((1,12,224,224),dtype=np.float32)
    b=gen.random((1,12,224,224),dtype=np.float32)
    z=pl.ba.transform(a,b,dict(A=.8,R=.7,Bcal=.8,m=300),g)
    pp=z["P"][0,0]
    rr0,_=cm.reconstruct(pp,b[0,0])
    require(np.array_equal(rr0>.8,cm.retained(pp,b[0,0],.8)[0]),ERR)
    if DEVICE.type=="cuda":
        x=torch.as_tensor(z["C"],device=DEVICE)
        m=np.zeros(a.shape,bool);m[0,0,100:103,100:103]=True
        gr=torch.ones_like(x,dtype=torch.long);gr[torch.as_tensor(m,device=DEVICE)]=0
        _,_,p,t=rr.count_tables(x,gr);de.aps(p,t,np.ones((3,1)),np.ones(1,bool),g)
        del x,gr,p,t
        p2.region_histograms(z["C"],m,str(DEVICE))
        torch.cuda.synchronize(DEVICE)
    g.check(True)
    return dict(**g.cost)


@torch.inference_mode()
def main(s):
    head=gate(s)
    folder=ROOT/s
    require(not folder.exists(),CONFLICT)
    if s=="test":
        require(DEVICE.type=="cuda",LIMIT+" installed metric backend requires CUDA")
    folder.mkdir(parents=True,exist_ok=False)
    logs=defaultdict(list);first=set(R.iterdir());g=None;state="PASS"
    try:
        g=Guard(s)
        if s=="probe":
            logs["probe"].append(probe(g))
        else:
            hist=read(H/(s+"-seal.json"))
            require(hist["stage"]==s and hist["status"]==("STOP_MIISPR_AP" if s=="test" else "PASS"),ASSET)
            assigned=[z for z in rows(H/"assignments.csv") if z["method"]=="M234"]
            cuts=read(F/"thresholds.json")
            blocks={}
            for i,c in enumerate(sorted(read(fa.FOLDS)["folds"])):
                g.check(True);t0=perf_counter()
                ids,raw,target,w=inputs(c,i,s,hist,logs)
                archive=perf_counter()-t0
                data,high,times=inference(c,s,raw,hist,assigned,g,logs)
                t0=perf_counter()
                if s=="calibration":
                    for k in ("A","B"):
                        old=read(H/"thresholds.json")[c]["M0" if k=="A" else "M2"]
                        qq=np.quantile(raw[k].reshape(6,-1),.99,axis=1,method="higher")
                        require(qq.max()==old["patch"]==cuts[c][k] and [u for u,v in zip(ids,qq) if v==qq.max()]==old["sources"],REG+" cal threshold")
                    fixed(c,ids,data,cuts[c],logs,s)
                elif s=="development":
                    vals=fixed(c,ids,data,cuts[c],logs,s)
                    blocks[c]=pl.ba.stats_draws(vals,np.vstack([np.ones(len(ids)),w]))
                elif s=="test":
                    blocks[c]=test_score(c,i,ids,data,high,target,cuts[c],w,logs,g)
                logs["cost"].append(dict(category=c,n=len(ids),archive=archive+times.pop("archive"),**times,statistics=perf_counter()-t0))
                del data,high,raw,target,w
                g.check(True)
                print(s,c,"DONE",logs["cost"][-1],g.cost,flush=True)
            require(sum(z["n"] for z in logs["cost"])==dict(fit=180,calibration=60,development=59,test=699)[s],ASSET)
            if s=="calibration":
                require(all(sum(z["K"] for z in logs["area"] if z["method"]==k)==103456 for k in ("A","P")),REG)
            if blocks:state=output(s,blocks,logs,folder)
        for k,v in logs.items():
            if k in ("effects","views","area","components"):
                chunks=defaultdict(list)
                for z in v:chunks[z["category"]].append(z)
                for c,lines in sorted(chunks.items()):table(R/f"{s}-{k}-{c}.csv",lines)
            elif v:table(R/f"{s}-{k}.csv",v)
        require(git("rev-parse","HEAD")==head and read(R/"freeze.json")["binding"]==bind(),ASSET)
        ext={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.glob("*.npz")}
        g.check(True)
        save(R/(s+"-seal.json"),dict(head=head,stage=s,config=textsha(R/"freeze.json"),
             outputs={p.name:textsha(p) for p in sorted(set(R.iterdir())-first)},external=ext,
             status=state,cost=g.cost,python=sys.version,numpy=np.__version__,torch=torch.__version__,
             acceleration=DEVICE.type,gpu=torch.cuda.get_device_name(DEVICE) if DEVICE.type=="cuda" else None))
        print(s,state,g.cost,flush=True)
    except Exception as ex:
        traceback.print_exc()
        status=next((k for k in (LIMIT,ASSET,REG,ERR,CONFLICT) if k in str(ex)),
                    ASSET if isinstance(ex,(OSError,KeyError)) else "BLOCKED_IMPLEMENTATION")
        redacted=str(ex)
        for p in (CFG.history,CFG.targets,ROOT):
            redacted=redacted.replace(str(p.resolve()),"<configured-root>")
        save(folder/"failure.json",dict(head=head,stage=s,status=status,error=redacted,cost=g.cost if g else None))
        raise


def cli():
    global CFG,ROOT,DEVICE
    par=argparse.ArgumentParser()
    par.add_argument("stage",choices=("freeze",*STAGES))
    par.add_argument("--history",type=Path,required=True,help="authorised TASK-013 parent of stage attempts")
    par.add_argument("--targets",type=Path,required=True,help="authorised historical target directory")
    par.add_argument("--output",type=Path,required=True,help="fresh read-write directory outside repo and asset roots")
    par.add_argument("--git",required=True,help="Git executable path (absolute or PATH-resolved)")
    par.add_argument("--device",required=True,help="torch CPU or designated CUDA device")
    par.add_argument("--e0-elapsed-seconds",type=float,required=True)
    CFG=par.parse_args()
    ROOT=CFG.output.resolve()
    require(np.isfinite(CFG.e0_elapsed_seconds) and 0<=CFG.e0_elapsed_seconds<4*3600,LIMIT)
    require(not any(ROOT.is_relative_to(p.resolve()) or p.resolve().is_relative_to(ROOT)
                    for p in (Path.cwd(),CFG.history,CFG.targets)),CONFLICT+" overlap")
    DEVICE=torch.device(CFG.device)
    require(DEVICE.type in ("cpu","cuda"),LIMIT+" unsupported accelerator")
    if DEVICE.type=="cuda":
        require(torch.cuda.is_available(),LIMIT+" CUDA unavailable")
        if DEVICE.index is not None:
            torch.cuda.set_device(DEVICE)
    if CFG.stage=="freeze":
        require(not any(R.glob("*.json")),CONFLICT)
        freeze()
    else:main(CFG.stage)


if __name__=="__main__":
    cli()
