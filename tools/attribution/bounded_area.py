"""TASK-015 frozen offline score archive analysis; uses no RGB or encoder."""
import hashlib, sys, traceback, shutil
from collections import defaultdict
from pathlib import Path
from time import perf_counter as now
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from . import fixed_area as fa, miispr_math as mm, bounded_area_math as bm
from . import decoupled as de, readout as r, ap_diagnosis as ap, p2_metrics as p2
from .resolution import read, rows, git, sha, textsha, save, table, rng, P, B, flags, T, E
from .fixed_area_math import require
R=Path("results/bounded_area")
H=Path("results/multi_illumination_residual")
J=Path("results/fixed_area_localization")
ROOT=E/"task-015"
PARENT="42177cacddfaa246cb5d45393f2bdb662ca0be69"
BRANCH="codex/task-015-bounded-area"
STAGES=["probe","fit","calibration","development","test"]
OPER="A B P Bcal R C0 C M F CAP".split()
RANK="A B P C0 C".split()
N=602112; D=602
ASSET="BLOCKED_ASSET"; REG="BLOCKED_BASELINE_REGRESSION"; INV="BLOCKED_INVARIANT"; LIMIT="BLOCKED_RESOURCE"
FOLDS=fa.FOLDS; FILES=fa.FILES
fa.ROOT=ROOT; fa.R=R
def bind():
    paths=[Path("AGENTS.md"),Path("instructions/TASK-015.md"),Path("tests/attribution/test_bounded_area.py"),*Path("tools/attribution").glob("bounded_area*.py"),Path("tools/attribution/verify_bounded_area.py"),FOLDS,FILES,Path("results/st_nrc_real_defect/assets.json"),B/"thresholds.json",P/"objects.csv",P/"population.csv",H/"frozen.json",H/"thresholds.json",J/"freeze.json",J/"thresholds.json",J/"derived.json",J/"test-effects-macro.csv"]
    for s in STAGES:
        paths += [H/(s+"-seal.json"),J/(s+"-seal.json")]
    for s in STAGES[1:]:
        paths += [H/(s+"-binding.csv")]
    return {str(p):textsha(p) for p in paths}
def gate(s):
    require(git("branch","--show-current")==BRANCH and not git("status","--porcelain"),"dirty conflict")
    cfg=read(R/"freeze.json"); require(cfg["parent"]==PARENT and cfg["binding"]==bind(),ASSET)
    j=STAGES.index(s); require(git("rev-parse",f"HEAD~{j+1}")==PARENT,ASSET)
    for i,prev in enumerate(STAGES[:j]):
        seal=read(R/(prev+"-seal.json"))
        require(seal["status"]=="PASS" and seal["config"]==textsha(R/"freeze.json") and seal["head"]==git("rev-parse",f"HEAD~{j-i}"),ASSET)
        for k,v in seal["outputs"].items(): require(textsha(R/k)==v,ASSET)
    return git("rev-parse","HEAD")
def historical():
    # Check immutable repository receipts, not external data.
    d=read(J/"derived.json")
    require(d["macro_sha256"]==textsha(J/"test-effects-macro.csv") and d["test_seal"]==textsha(J/"test-seal.json") and d["exporter"]==textsha(Path("tools/attribution/export_fixed_area.py")),ASSET)
    for repo,config,last in [(J,"freeze.json","GO_FIXED_AREA_EXPLORATORY"),(H,"frozen.json","STOP_MIISPR_AP")]:
        for s in STAGES:
            q=read(repo/(s+"-seal.json")); require(q["config"]==textsha(repo/config) and q["status"]==(last if s=="test" else "PASS"),ASSET)
            for k,v in q["outputs"].items(): require(textsha(repo/k)==v,ASSET+" "+k)
def source(seal,k,logs):
    return fa.verified(E/"task-013"/seal["attempt"]/k,seal["external"][k],logs["inputs"])
def inputs(c,i,s,seal,logs):
    roles=read(FOLDS)["folds"][c]; target=None
    if s=="test":
        k=c+"-targets.npz"; target=fa.verified(T/k,read(FILES)[k],logs["inputs"])
        with np.load(target) as f: ids=f["objects"].tolist()
        require(set(ids).isdisjoint(sum(roles.values(),[])),ASSET)
    else: ids=roles[s]
    n=len(ids)
    require(n==len(set(ids)) and len(set(sum(roles.values(),[])))==sum(map(len,roles.values())),ASSET)
    dig=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    refs=[z for z in rows(H/(s+"-binding.csv")) if z["category"]==c]
    require(len(refs)==12 and all(z["ids"]==dig and int(z["n"])==n and int(z["view"])==j for j,z in enumerate(refs)),ASSET)
    with np.load(source(seal,c+"-native.npz",logs)) as f:
        require(f.files==mm.KEYS,ASSET)
        raw={k:f[v] for k,v in [("A","M0"),("B","M2")]}
    for k,side in [("A",32),("B",63)]:
        require(raw[k].shape==(n,12,side*side) and raw[k].dtype==np.float32 and np.isfinite(raw[k]).all(),ASSET)
    w=np.load(source(seal,c+"-weights.npy",logs)) if s in ["development","test"] else None
    if s=="development": require(np.array_equal(w,rng(420122,i).multinomial(n,[1/n]*n,10000)),ASSET)
    return ids,raw,target,w
def calibrate(c,ids,raw,a,b,logs):
    cuts,qa,qb,peaks=bm.cuts(raw["A"],raw["B"],a,b,D)
    prior=read(J/"thresholds.json")[c]
    for k in ["A","B","Bcal"]: require(cuts[k]==prior[k],REG)
    for k,qs in [("A",qa),("B",qb)]:
        q=read(H/"thresholds.json")[c]["M0" if k=="A" else "M2"]
        require(q["patch"]==cuts[k] and q["sources"]==[u for u,v in zip(ids,qs) if v==qs.max()],REG)
        p=[z for z in rows(J/"calibration-source.csv") if z["category"]==c and z["method"]==k]
        require([z["identity"] for z in p]==ids and np.array_equal([float(z["p99"]) for z in p],qs),REG)
    ac=(a>cuts["A"]).sum(axis=(1,2,3))
    for j,u in enumerate(ids): logs["source"].append(dict(category=c,identity=u,A=float(qa[j]),B=float(qb[j]),Bpeak=float(peaks[j]),K=int(ac[j]),fraction=float(ac[j]/ac.sum()) if ac.sum() else None))
    logs["thresholds"].append(dict(category=c,**cuts,relaxed=int(cuts["R"]<cuts["Bcal"]),A_max=float(qa.max()),A_second=float(np.sort(qa)[-2]),A_gap=float(qa.max()-np.sort(qa)[-2])))
    loo=[]
    for j,u in enumerate(ids):
        ix=np.arange(len(ids))!=j
        v,*_=bm.cuts(raw["A"][ix],raw["B"][ix],a[ix],b[ix],D)
        loo.append(v); logs["loo-cuts"].append(dict(category=c,excluded=u,**v))
    return cuts,loo
def transform(a,b,cut,g):
    n=len(a); data={"A":a,"B":b}
    p=np.empty_like(a); c=np.empty(a.shape,np.float64); c0=np.empty_like(c)
    f=np.empty(a.shape,bool); cap=np.empty_like(f)
    for j,(x,y) in enumerate(zip(a,b)):
        g.check()
        q,z,pi=bm.project(x,y,cut["A"],cut["R"],D)
        q0,z0,_=bm.project(x,y,cut["A"],cut["Bcal"],D)
        require(np.array_equal(q,q0) and np.all((z>cut["A"])|(z0<=cut["A"])),INV)
        bm.check_all_thresholds(x,y,z,cut["A"],cut["R"],D)
        bm.check_all_thresholds(x,y,z0,cut["A"],cut["Bcal"],D)
        p[j]=q; c[j]=z; c0[j]=z0
        ka=int((q>cut["A"]).sum())
        f[j]=bm.prefix(pi,min(N,ka+cut["m"]),x.shape)
        cap[j]=bm.prefix(pi,min(N,ka+D),x.shape)
    data.update(P=p,C=c,C0=c0,F=f,CAP=cap)
    return data
def alarms(data,k,t,j):
    if k in ("F","CAP"): return data[k][j]
    if k in ("B","Bcal","R","M"): return data["B"][j]>t[k]
    return data[k][j]>t["A"]
def observe(c,ids,data,cut,logs,s,mask=None,y=None,regions=None):
    n=len(ids); ret={}
    hist=rows(J/(f"test-area-{c}.csv" if s=="test" else s+"-area.csv"))
    prior={(z["identity"],z["method"]):z for z in hist if z["category"]==c}
    edge=np.ones((224,224),bool); edge[7:-7,7:-7]=False
    reg=[[] for _ in range(n)]
    if regions is not None:
        for u,j,ix,size in regions: reg[u].append((j,ix,size))
    for k in OPER:
        vals=np.zeros((n,8))
        for j,u in enumerate(ids):
            f=alarms(data,k,cut,j); p=alarms(data,"P",cut,j); ka=int(p.sum()); K=int(f.sum()); added=int((f&~p).sum()); removed=int((p&~f).sum())
            require(K==ka+added-removed,INV)
            if k in ("C","C0"): require(removed==0 and 0<=added<=D,INV)
            if k in ("A","B","P","Bcal"): require(K==int(prior[u,k]["K"]),REG)
            fr=f.any((1,2)); pr=p.any((1,2)); vals[j,:2]=K/N,K>0
            counts=[]; maxima=[]
            for frame in f:
                lab,num=ndimage.label(frame,np.ones((3,3))); counts.append(num);maxima.append(int(np.bincount(lab.ravel())[1:].max(initial=0)))
            rec=dict(category=c,method=k,identity=u,K=K,KA=ka,added=added,cleared=removed,net=K-ka,above_old=max(K-ka,0),above_cap=max(K-ka-D,0),new_views=int((fr&~pr).sum()),lost_views=int((pr&~fr).sum()),edge=int(f[:,edge].sum()),domains=sum(counts),max_domain=max(maxima),view_counts=" ".join(map(str,f.sum((1,2)))))
            if mask is not None:
                m=mask[j]; L=int(m.sum()); TP=int((m&f).sum()); ptp=int((m&p).sum())
                if k in ("A","B","P","Bcal"): require(TP==int(prior[u,k]["TP"]),REG)
                if k in ("C","C0"): require(TP>=ptp,INV)
                pro=tiny=0.; count=nt=0
                for v,ix,size in reg[j]:
                    val=f[v].ravel()[ix].mean(); pro+=val;count+=1
                    if size=="tiny": tiny+=val;nt+=1
                vals[j,2:]=[TP,L,pro,count,tiny,nt]
                rec.update(label=int(y[j]),L=L,TP=TP,FP=K-TP,addedTP=int((f&~p&m).sum()),addedFP=int((f&~p&~m).sum()),removedTP=int((p&~f&m).sum()),removedFP=int((p&~f&~m).sum()),miss=L-TP,area_shortfall=max(L-K,0),rank_shortfall=min(L,K)-TP,old_area_shortfall=max(L-ka,0),old_rank_shortfall=min(L,ka)-ptp,empty=int(f[~m.any((1,2))].sum()),PROsum=pro,regions=count,tinysum=tiny,tiny=nt,old_group="L0" if not L else "K0" if not ka else "K<L" if ka<L else "K>=L")
                require(rec["miss"]==rec["area_shortfall"]+rec["rank_shortfall"],INV)
            logs["area"].append(rec)
        ret[k]=vals
    return ret
def stats_draws(vals,w,y=None):
    out={}
    for k,v in vals.items():
        sel=np.ones(len(v),bool) if y is None else y==0
        for j,m in enumerate(["pixel","footprint"]): out[k,m]=w[:,sel].astype(float)@v[sel,j]/sum(sel)
        if y is not None:
            z=fa.ratios(w,v[:,2:])
            for m,col in zip(["recall","PRO","tiny"],z.T): out[k,m]=col
    return out
def sensitivity(c,ids,a,b,loo,logs):
    arr=defaultdict(list)
    for j,t in enumerate(loo):
        for u,x,y in zip(ids,a,b):
            p,z,_=bm.project(x,y,t["A"],t["R"],D)
            counts=dict(A=int((x>t["A"]).sum()),P=int((p>t["A"]).sum()),Bcal=int((y>t["Bcal"]).sum()),R=int((y>t["R"]).sum()),C=int((z>t["A"]).sum()))
            for k,v in counts.items(): arr[u,k].append(v)
            logs["sensitivity"].append(dict(category=c,excluded=j,identity=u,**counts))
    for (u,k),v in arr.items(): logs["sensitivity-range"].append(dict(category=c,identity=u,method=k,minimum=min(v),maximum=max(v)))
def evaluate(c,i,ids,data,target,cut,sealed,g,logs):
    # Only this scorer opens labels/masks; candidates are complete.
    with np.load(target) as f:
        require(f["objects"].tolist()==ids,ASSET); m,y,meta=f["masks"],f["labels"],f["metadata"]
    n=len(ids)
    require(m.shape==(n,12,224,224) and m.dtype==bool and y.shape==(n,) and meta.shape==(n,12) and not m[y==0].any(),ASSET)
    md=next(z["mask_sha256"] for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"] if z["category"]==c)
    require(hashlib.sha256(m.tobytes()).hexdigest()==md,ASSET)
    raw=[v for v in rows(H/f"test-objects-{c}.csv") if v["method"]=="M0"]
    original=[v for v in rows(P/"objects.csv") if v["category"]==c]
    require([v["identity"] for v in raw]==ids and len(original)==n,REG)
    obj=np.array([float(v["raw_score"]) for v in raw]); t=read(B/"thresholds.json")[c][0]["object"]; fire=flags(obj,t)
    require(all(v["identity"]==ids[j] and float(v["score"])==obj[j] and float(v["threshold"])==t and int(v["trigger"])==fire[j] and int(v["label"])==y[j] for j,v in enumerate(original)),REG)
    regs=r.st.surfaces(m)
    totals=de.totals(m,y,fire,regs)
    require(all(int(v[k])==totals[k][j,1] for j,v in enumerate(original) for k in ("pixels","nonempty","all","tiny","small","large")),REG)
    pop=dict(category=c,n=n,normal=int(sum(y==0)),abnormal=int(sum(y==1)),views=meta.size,pixels=m.size,positive=int(m.sum()),regions=len(regs),tiny=sum(z[3]=="tiny" for z in regs),nonempty=int(m.any((-1,-2)).sum()),fp=int(fire[y==0].sum()),fn=int((~fire[y==1]).sum()),disagreement=int((meta!=m.any((-1,-2))).sum()),oauc=roc_auc_score(y,obj))
    prior=next(z for z in rows(J/"test-population.csv") if z["category"]==c)
    require(all(int(prior[k])==v for k,v in pop.items() if k not in ("category","oauc","tiny")),REG)
    logs["population"].append(pop)
    w=p2.bootstrap_weights(y,rng(420123,i),10000);require(np.array_equal(w,sealed),ASSET);w=np.vstack([np.ones(n,np.int16),w])
    vals=observe(c,ids,data,cut,logs,"test",m,y,regs);out=stats_draws(vals,w,y)
    gp,_=ap.groups(m,y);group=torch.as_tensor(gp,device="cuda");gp_count=np.bincount(gp.ravel(),minlength=7)
    parent={(z["method"],z["metric"]):float(z["point"]) for z in rows(J/f"test-effects-{c}.csv") if z["point"]}
    for k in RANK:
        g.check(True);x=data[k]; v=torch.as_tensor(x,device="cuda")
        key,h,p,t=r.count_tables(v,group)
        z=de.aps(p,t,w,fire,g)
        for j,name in enumerate(("AP","rejection","conditional","gate_coverage")): out[k,name]=z[:,j]
        if c in ["Bird","Car"]:
            ix=[0,1,-1]
            for j,active in enumerate([np.ones(n,bool),fire]): require(np.max(abs(de.independent(x,m,w[ix],active)-z[ix,j]))<=1e-10,REG+" direct AP")
        for level in [.5,.75,.9]:
            at=np.searchsorted(h[0],level*h[0,-1])
            for rad in [7,14]:
                v0=ap.project(h[:,at],rad);sizes=ap.project(gp_count,rad)
                logs["near"].append(dict(category=c,method=k,target=level,radius=rad,cut=key[at],recall=v0[0]/sizes[0],near=int(v0[4]),near_fpr=v0[4]/sizes[4],background=int(v0[1:].sum()),normal=int(v0[1]),empty=int(v0[2])))
        del p,t,v
        pos,neg,official=p2.region_histograms(x,m,"cuda")
        for lim,name in [(.30,"pro30"),(.05,"pro05")]:
            parts=[]
            for j in range(0,len(w),128):
                g.check();q=w[j:j+128].astype(float);parts.append(p2.integrate_histograms(q@pos,q@neg,lim))
            out[k,name]=np.concatenate(parts)
        require(abs(official-out[k,"pro30"][0])<1e-10,REG)
        if k in ["A","B","P"]:
            for metric in ["AP","pro30","pro05"]: require(abs(out[k,metric][0]-parent[k,metric])<=1e-7,REG+" "+c+" "+k+" "+metric)
        logs["operating"].extend(dict(category=c,method=k,**v0) for v0 in de.operating(x,m,y,np.ones(n,bool),regs))
        g.check()
    for k in ["Bcal","R","M"]:
        for metric in ["AP","pro30","pro05","rejection","conditional","gate_coverage"]: out[k,metric]=out["B",metric]
    return out
def summarize(blocks,logs,s):
    metrics={"pixel","footprint"} if s=="development" else {"pixel","footprint","recall","PRO","tiny","AP","pro30","pro05","conditional","rejection","gate_coverage"}
    pairs=[("C",k) for k in OPER if k!="C"]+[("P","A")]
    for c,b in blocks.items():
        for l,r0 in pairs:
            for m in metrics:
                if (l,m) in b and (r0,m) in b: b[l+"-"+r0,m]=b[l,m]-b[r0,m]
    macro={k:np.mean([b[k] for b in blocks.values()],0) for k in next(iter(blocks.values()))}
    point={}
    for c,b in [*blocks.items(),("macro",macro)]:
        for (k,m),v in sorted(b.items()):
            valid=np.isfinite(v).all(); q=np.quantile(v[1:],[.0125,.025,.975,.9875]) if valid else [None]*4
            diffs=[x[k,m][0] for x in blocks.values()] if c=="macro" and "-" in k else []
            z=dict(category=c,method=k,metric=m,point=float(v[0]) if np.isfinite(v[0]) else None,lower975=q[0],low=q[1],high=q[2],upper975=q[3],undefined=int((~np.isfinite(v)).sum()),wins=sum(x>0 for x in diffs) if diffs else None,losses=sum(x<0 for x in diffs) if diffs else None,ties=sum(x==0 for x in diffs) if diffs else None)
            logs["effects"].append(z)
            if c=="macro": point[k,m]=z
    gkeys=[("C-P","pixel"),("C-P","footprint")]
    testkeys=[("C-Bcal","recall"),("C-P","AP"),("C-P","recall"),("C-P","tiny"),("C-P","pro30"),("C-P","pro05"),("C-M","recall"),("C-M","pixel"),("C-F","recall")]
    un=any(point[k]["undefined"] for k in gkeys+(testkeys if s=="test" else []))
    def get(k,m,v): return point[k,m][v] if point[k,m][v] is not None else np.nan
    checks=dict(defined=not un,normal_pixel=get("C-P","pixel","high")<=.001+1e-12,normal_footprint=get("C-P","footprint","high")<=.05+1e-12)
    if s=="test":
        for field,expected in dict(n=699,normal=200,abnormal=499,views=8388,pixels=420876288,positive=88383,regions=5681,tiny=5645,fp=20,fn=94).items(): require(sum(v[field] for v in logs["population"])==expected,REG)
        checks.update(primary_recall=get("C-Bcal","recall","point")>=.005-1e-12 and get("C-Bcal","recall","lower975")>0,primary_AP=get("C-P","AP","lower975")>-.002,recall=get("C-P","recall","point")>=.005-1e-12)
        for m in ("tiny","pro30","pro05"): checks[m]=get("C-P",m,"low")>=-.01-1e-12
        checks.update(M_recall=get("C-M","recall","low")>-.002,M_pixel=get("C-M","pixel","high")<=.001+1e-12,F_recall=get("C-F","recall","point")>0)
        a={(z["category"],z["identity"],z["method"]):z for z in logs["area"]}
        changes=[v for k,v in a.items() if k[2]=="C"]
        checks["relaxation"]=any(v["K"]!=a[v["category"],v["identity"],"C0"]["K"] for v in changes) and any(v["KA"]<v["L"] and v["addedTP"]>0 for v in changes)
        loo=[]
        for c in blocks:
            row=dict(excluded=c)
            for other in ["P","Bcal","M","F"]: row["C-"+other]=float(np.mean([b["C-"+other,"recall"][0] for k,b in blocks.items() if k!=c]))
            loo.append(row)
        logs["leave-class"]=loo
        checks["distributed"]=min(v["C-P"] for v in loo)>=get("C-P","recall","point")*.5-1e-12
    logs["decision"]=[dict(check=k,passed=int(v)) for k,v in checks.items()]
    if un: return "INCONCLUSIVE"
    if not checks["normal_pixel"] or not checks["normal_footprint"]: return "STOP_NORMAL_FOOTPRINT"
    if s!="test": return "PASS"
    if not checks["primary_recall"] or not checks["primary_AP"]: return "STOP_BOUNDED_AREA_PRIMARY"
    if not all(checks[k] for k in ["recall","tiny","pro30","pro05"]): return "STOP_BOUNDED_AREA_GUARDRAIL"
    if not all(checks[k] for k in ["M_recall","M_pixel","F_recall"]): return "INCONCLUSIVE_ADDED_VALUE"
    if not checks["relaxation"]: return "INCONCLUSIVE_RELAXATION"
    if not checks["distributed"]: return "LIMITED_SINGLE_CATEGORY"
    return "GO_BOUNDED_AREA_EXPLORATORY"
def probe(g):
    historical()
    gen=np.random.default_rng(420123); a=gen.random((1,12,224,224),dtype=np.float32);b=gen.random(a.shape,dtype=np.float32)
    t=dict(A=.8,B=.8,Bcal=.8,R=.7,M=.75,m=300)
    data=transform(a,b,t,g)
    mask=np.zeros(a.shape,bool);mask[0,0,100:103,100:103]=True
    x=torch.as_tensor(data["C"],device="cuda");gr=torch.ones_like(x,dtype=torch.long);gr[torch.as_tensor(mask,device="cuda")]=0
    key,h,p,tt=r.count_tables(x,gr); de.aps(p,tt,np.ones((3,1)),np.ones(1,bool),g)
    del x,gr,p,tt
    p2.region_histograms(data["C"],mask,"cuda")
    torch.cuda.synchronize();g.check(True)
    return dict(N=N,**g.cost)
@torch.inference_mode()
def main(s):
    head=gate(s);folder=ROOT/s;folder.mkdir(parents=True,exist_ok=False);logs=defaultdict(list);initial=set(R.iterdir())
    g=None;status="PASS";cfg=textsha(R/"freeze.json")
    try:
        g=fa.Guard(s)
        if s=="probe": logs["probe"].append(probe(g))
        else:
            hs=read(H/(s+"-seal.json"));require(hs["stage"]==s and hs["status"]==("STOP_MIISPR_AP" if s=="test" else "PASS"),ASSET)
            folds=read(FOLDS)["folds"];cuts=read(R/"thresholds.json") if s in ["development","test"] else {};loo=read(R/"loo.json") if s=="development" else {};blocks={}
            for i,c in enumerate(sorted(folds)):
                g.check(True);t0=now();ids,raw,target,w=inputs(c,i,s,hs,logs);readtime=now()-t0
                t0=now();a,b=mm.pixels(raw["A"]),mm.pixels(raw["B"]);readout=now()-t0
                t0=now()
                if s=="calibration":cuts[c],loo[c]=calibrate(c,ids,raw,a,b,logs)
                if s=="fit":
                    # Fit only score shape, order and synthetic rank consistency; no learned cut.
                    for x,y in zip(a,b):
                        pi,av,bv=bm.order(x,y); require(np.array_equal(np.sort(x,axis=None),av[::-1]),INV);g.check()
                    data=None
                else: data=transform(a,b,cuts[c],g)
                transformtime=now()-t0;t0=now()
                if s=="calibration": observe(c,ids,data,cuts[c],logs,s)
                elif s=="development":
                    vals=observe(c,ids,data,cuts[c],logs,s);blocks[c]=stats_draws(vals,np.vstack([np.ones(len(ids)),w]));sensitivity(c,ids,a,b,loo[c],logs)
                elif s=="test": blocks[c]=evaluate(c,i,ids,data,target,cuts[c],w,g,logs)
                if c in blocks: np.savez(folder/(c+"-draws.npz"),**{k+"_"+m:v for (k,m),v in blocks[c].items()})
                torch.cuda.synchronize();logs["cost"].append(dict(category=c,n=len(ids),archive=readtime,readout=readout,projection=transformtime,statistics=now()-t0));del a,b,data,raw,target;g.check(True)
                print(s,c,logs["cost"][-1],g.cost,flush=True)
            require(sum(z["n"] for z in logs["cost"])==dict(fit=180,calibration=60,development=59,test=699)[s],ASSET)
            if s=="calibration":
                require(sum(v["K"] for v in cuts.values())==103456,REG)
                save(R/"thresholds.json",cuts);save(R/"loo.json",loo)
            if blocks: status=summarize(blocks,logs,s)
        for k,v in logs.items():
            if k=="effects":
                for c in sorted(set(z["category"] for z in v)):table(R/f"{s}-{k}-{c}.csv",[z for z in v if z["category"]==c])
            elif k=="area" and s=="test":
                for c in sorted(set(z["category"] for z in v)):table(R/f"{s}-{k}-{c}.csv",[z for z in v if z["category"]==c])
            elif v: table(R/f"{s}-{k}.csv",v)
        require(git("rev-parse","HEAD")==head and bind()==read(R/"freeze.json")["binding"],ASSET)
        ext={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.glob("*.npz")};g.check(True)
        save(R/(s+"-seal.json"),dict(head=head,config=cfg,status=status,stage=s,cost=g.cost,external=ext,outputs={p.name:textsha(p) for p in sorted(set(R.iterdir())-initial)},python=sys.version,numpy=np.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
        print(s,status,g.cost,flush=True)
    except Exception as exc:
        traceback.print_exc()
        status=next((k for k in [LIMIT,ASSET,REG,INV,"BLOCKED_SCALE","INCONCLUSIVE"] if k in str(exc)),ASSET if isinstance(exc,OSError) else "BLOCKED_IMPLEMENTATION")
        save(folder/"failure.json",dict(head=head,stage=s,status=status,error=str(exc),cost=g.cost if g else None));raise

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        require(git("rev-parse","HEAD")==PARENT and git("branch","--show-current")==BRANCH,ASSET)
        require(not ROOT.exists(),ASSET+" output exists")
        historical()
        save(R/"freeze.json",dict(parent=PARENT,branch=BRANCH,binding=bind(),primary="C",d=D,N=N,draws=10000,seeds=[420122,420123],hours=[4,4,2,2,12],GiB=dict(rss=8,gpu=8,output=20,free=30)))
    else: main(sys.argv[1])
