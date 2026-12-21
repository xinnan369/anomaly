"""Issue 62, limited normal-only replay. No target argument or real E3."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from . import phase_run as r, phase_math as pm, phase_stats as ps, phase_audit as pa
from . import stable_e0 as st
from .normal019_score import verify as verify_bridge

START="e83b0775b8967cce63bf4713d082701ba32279e9"
ISSUE=7887891872
BASE=r.ART/"normal-v1"
CFG=BASE/"freeze.json"
ROOT=Path("/mnt/e/date/task-019-normal-e83b077")
SOURCE=Path("/mnt/e/date/task-013")
ROLES={"fit":"fit3","calibration":"calibration3","development":"development4"}
ORDER=("bridge",*ROLES)
AUTH=dict(issue=ISSUE,start=START,allowed=list(ROLES),e3_authorized=False,
          release_authorized=False,attempts=ROLES,seed=420190,dev_seed=420122,draws=10000,
          hours=[4,2,2],rss_gib=8,allocated_gib=8,output_gib=20,free_gib=30)
CL=r.CLASSES
H=r.HIST
FA=r.FA
sha=pa.sha
read=r.read
req=r.req
git=r.git
ACTIVE=None


def config():
    files=["instructions/TASK-019-NORMAL.md","tests/attribution/test_normal019.py",
           "tools/attribution/normal019.py","tools/attribution/normal019_score.py",
           "tools/attribution/normal019_compute.py","tools/attribution/fixed_area_math.py",
           "tools/attribution/miispr.py","tools/attribution/fixed_area.py",
           st.FREEZE.as_posix(),(st.DEST/"receipt.json").as_posix(),(BASE/"authorization.json").as_posix()]
    files+=list(read(st.FREEZE)["inputs"])
    return dict(auth=AUTH,files={k:sha(Path(k)) for k in files})


def check_stage(stage):
    req(type(stage) is str and stage in ORDER,"UNAUTHORIZED","normal-only scope")
    return ORDER.index(stage)


def safe(path):
    req(not path.is_symlink() and path.is_absolute() and path.resolve()==path,
        "ASSET","path outside allowed location")
    return path


def check_predecessor(doc,stage,producer,previous):
    check_stage(stage)
    req(doc["stage"]==stage and doc["producer"]==producer and doc["previous"]==previous
        and doc["issue"]==ISSUE and doc["config"]==sha(CFG) and doc["e3_authorized"] is False
        and doc["synthetic"] is (stage=="bridge") and doc["release_authorized"] is False
        and doc["verdict"]=="PASS" and doc["exit"]==0 and bool(doc["outputs"]),
        "CONFLICT","invalid predecessor")


def producer():
    req(read(CFG)==config() and read(BASE/"authorization.json")==AUTH,"CONFLICT","frozen inputs")
    chain=git("rev-list","--first-parent","--reverse",START+"..HEAD").splitlines()
    req(chain and git("rev-parse",chain[0]+"^")==START and
        git("diff","--name-only",chain[0],"--",*read(CFG)["files"],CFG.as_posix())=="",
        "CONFLICT","producer drift")
    req(git("diff","--name-only",START,"--",H.as_posix(),FA.as_posix(),r.FOLDS.as_posix())=="",
        "CONFLICT","historical registration drift")
    return chain


def check_file(stage,category,name,role):
    req(stage in ROLES and category in CL and Path(name).name==name,"UNAUTHORIZED","scope")
    allowed={category+"-native.npz":"native",**{f"{category}-{j}-lights.npz":"lights" for j in range(12)}}
    if stage=="development":
        allowed[category+"-weights.npy"]="resampling"
    req(name in allowed and allowed[name]==role,"UNAUTHORIZED","file role")


def registrations(stage):
    req(stage in ROLES,"UNAUTHORIZED","unknown normal role")
    seal=read(H/(stage+"-seal.json"))
    req(seal["attempt"]==ROLES[stage],"ASSET","013 attempt")
    for base,doc in ((H,seal),(FA,read(FA/(stage+"-seal.json")))):
        req(doc["stage"]==stage and doc["status"]=="PASS","ASSET","historical seal")
        for k,h in doc["outputs"].items():
            req(Path(k).name==k and "test" not in k.lower() and sha(base/k)==h,"ASSET","public seal")
    prior={Path(a["path"]).name:a for a in r.rows(FA/(stage+"-inputs.csv"))}
    return seal,prior


class Normal:
    # Only reuse fixed decoders. No inheritance of private target or test methods.
    ids=r.Archive.ids
    lights=r.Archive.lights
    native=r.Archive.native

    def __init__(self,stage,aud):
        req(stage in ROLES and ACTIVE is not None and ACTIVE==(stage,aud),"UNAUTHORIZED","no active stage")
        self.stage,self.aud=stage,aud
        self.seal,self.prior=registrations(stage)
        self.bind=r.rows(H/(stage+"-binding.csv"))
        self.bank={c:read(H/(c+"-design.json")) for c in CL}
        self.assign=r.rows(H/"assignments.csv")
        self.folds=read(r.FOLDS)["folds"]
        old=r.rows(FA/(stage+"-replay.csv"))
        req(len(self.bind)==len(old)==120,"ASSET","view count")
        by={(a["category"],a["view"]):a for a in old}
        for c in CL:
            ids=self.ids(c)
            n=18 if stage=="fit" else 5 if stage=="development" and c=="Dice" else 6
            req(len(ids)==n,"ASSET","normal count")
            for a in (x for x in self.bind if x["category"]==c):
                j=int(a["view"])
                req(all(by[c,str(j)][k]==a[k] for k in ("ids","n")) and
                    a["source"]==self.bank[c][j]["bank"][0]["sha256"],"ASSET","role, order or bank")

    def p(self,name,role,c):
        stage=self.stage
        check_file(stage,c,name,role)
        req(ACTIVE==(stage,self.aud),"UNAUTHORIZED","inactive stage")
        expected=self.seal["external"][name]
        prev=self.prior[name]
        req(Path(prev["path"]).parent.name==ROLES[stage] and int(prev["bytes"])==expected["bytes"]
            and prev["sha256"]==expected["sha256"],"ASSET","historical input mismatch")
        path=safe(SOURCE/ROLES[stage]/name)
        self.aud.note(event="open",stage=stage,name=name,role=role)
        req(path.is_file() and path.stat().st_size==expected["bytes"] and r.digest(path)==expected["sha256"],
            "ASSET","missing or changed normal file "+name)
        self.aud.inputs.append(dict(category=c,stage=stage,name=name,role=role,
            ids=hashlib.sha256("\n".join(self.ids(c)).encode()).hexdigest(),
            bytes=expected["bytes"],sha256=expected["sha256"]))
        return path


def jsonable(x):
    return json.loads(json.dumps(x,allow_nan=False))


def audit_design(folder):
    designs={c:read(folder/(c+".json")) for c in CL}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"design.json"
        r.write(p,designs)
        req(pa.design(p)==120,"INVARIANT","matching audit")
    cuts=read(folder/"slices.json")
    for ci,c in enumerate(CL):
        for j in range(12):
            fam=designs[c][str(j)]
            for d in fam.values():
                rng=np.random.default_rng(np.random.SeedSequence([420190,ci,j,0]))
                req(d["signs"]==(2*rng.integers(0,2,5,dtype=np.int64)-1).tolist(),"INVARIANT","signs")
            selected=pm.selections(*(fam[k] for k in "CHV"),ci,j)
            req(cuts[c][str(j)]==jsonable(selected) and
                all(sum(p==k for l,p in selected["C20"])==5 for k in "OHVD"),"INVARIANT","cuts")
    return designs


def risk(objects,errors,weights):
    ordered=[]
    for c in CL:
        for i in range(5 if c=="Dice" else 6):
            group=[a for a in objects if a["category"]==c and int(a["identity"])==i]
            ordered.extend(group)
    data=r.virtual_small_tables(ordered,errors,weights)
    sm=data["summary"]
    if any(v is None for k in ("pixel","object") for v in sm[k]["ordinary"]):
        sm["development"]="INCONCLUSIVE"
    return jsonable(sm)


def development_audit(folder):
    weights=ps.bootstrap_views([5 if c=="Dice" else 6 for c in CL])
    req(read(folder/"weights.json")==[st.digest(a) for a in weights],"ASSET","paired weights")
    objects=read(folder/"objects.json")
    views=r.rows(folder/"views.csv")
    req(len(views)==708*11 and len(objects)==59*11,"INVARIANT","risk coverage")
    groups={}
    for a in views:
        groups.setdefault((a["category"],int(a["identity"]),a["method"]),[]).append(a)
    for a in objects:
        parts=groups[a["category"],a["identity"],a["method"]]
        req([int(z["view"]) for z in parts]==list(range(12)) and
            all(a[k]==sum(int(z[k]) for z in parts) for k in ("K","edge","domains")) and
            a["maximum"]==max(int(z["maximum"]) for z in parts) and
            a["views"]==sum(int(z["K"])>0 for z in parts),"INVARIANT","view rollup")
    hist={(z["category"],z["identity"]):int(z["K"]) for z in r.rows(FA/"development-area.csv") if z["method"]=="P"}
    folds=read(r.FOLDS)["folds"]
    p=[a for a in objects if a["method"]=="P"]
    req(len(hist)==len(p)==59 and all(hist[a["category"],folds[a["category"]]["development"][a["identity"]]]==a["K"]
                                     for a in p) and
        [sum(z[k] for z in p) for k in ("K","domains","views")]+[sum(z["K"]>0 for z in p)]==[117830,1269,496,54],
        "BASELINE_REGRESSION","P regression")
    err=read(folder/"errors.json")
    sm=risk(objects,err,weights)
    req(sm==read(folder/"risk.json"),"INVARIANT","development counts or intervals")
    return sm["development"]

def calibration_audit(folder):
    cuts=read(folder/"thresholds.json")
    records=read(folder/"budgets.json")
    prior={a["category"]:a for a in r.rows(FA/"calibration-budget.csv")}
    total=0
    for c in CL:
        old=prior[c]
        k=int(old["K"])
        total+=k
        req(all(cuts[c][m]==float(old[m]) for m in ("A","B","Bcal")) and
            cuts[c]["P"]==cuts[c]["A"],"BASELINE_REGRESSION","historical thresholds")
        req(set(cuts[c])==set(r.OLD+r.NEW+["Bcal"]),"INVARIANT","method list")
        for m,t in cuts[c].items():
            a=records[c][m]
            req(t==a["threshold"] and a["shortfall"]==k-a["area"],"INVARIANT","budget")
            if m in ("A","P"):
                req(a["area"]==k,"INVARIANT","A/P calibration")
            elif m!="B":
                req(a["area"]<=k<a["area"]+a["ties"],"INVARIANT","strict rank")
    req(total==103456,"BASELINE_REGRESSION","total budget")
    return total


def summary(objects):
    ans=[]
    for c in CL+["ALL"]:
        for k in r.OLD+r.NEW+["Bcal"]:
            z=[v for v in objects if v["method"]==k and (c=="ALL" or v["category"]==c)]
            ans.append(dict(category=c,method=k,objects=len(z),alarmed=sum(v["K"]>0 for v in z),
                maximum=max(v["maximum"] for v in z),
                pixel_pct=100*sum(v["K"] for v in z)/sum(v["denominator"] for v in z),
                **{q:sum(v[q] for v in z) for q in ("K","domains","edge","views",
                    "new_P","clear_P","new_Bcal","clear_Bcal","on_P","off_P","on_Bcal","off_Bcal")}))
    return ans


def counts(c,maps,cuts):
    maps["Bcal"]=maps["B"]
    others={k:v for k,v in maps.items() if k not in ("B","Bcal")}
    objects,views=r.dev_counts(c,range(len(maps["A"])),others,cuts)
    for method in ("B","Bcal"):
        a,b=r.dev_counts(c,range(len(maps["A"])),{method:maps["B"]},
                         {"Bcal":cuts[method]})
        objects.extend(a)
        views.extend(b)
    for a in objects:
        i,k=a["identity"],a["method"]
        sub=[z for z in views if z["identity"]==i and z["method"]==k]
        live=maps[k][i]>cuts[k]
        for ref in ("P","Bcal"):
            old=maps[ref][i]>cuts[ref]
            for name,b in (("new_",live & ~old),("clear_",old & ~live)):
                a[name+ref]=int(b.sum())
                for row in sub:
                    row[name+ref]=int(b[row["view"]].sum())
            for row in sub:
                j=row["view"]
                row["on_"+ref]=int(live[j].any() and not old[j].any())
                row["off_"+ref]=int(old[j].any() and not live[j].any())
            a["on_"+ref]=int(live.any() and not old.any())
            a["off_"+ref]=int(old.any() and not live.any())
    return objects,views


def compute(stage,aud,folder):
    req(ACTIVE==(stage,aud) and stage in ROLES,"UNAUTHORIZED","stage context")
    from .normal019_compute import category,budget
    hist=Normal(stage,aud)
    fit=stage=="fit"
    dev=stage=="development"
    design={} if fit else {c:read(BASE/"fit"/(c+".json")) for c in CL}
    cuts=read(BASE/"calibration"/"thresholds.json") if dev else {}
    weights=ps.bootstrap_views([len(hist.ids(c)) for c in CL]) if dev else []
    errors,objects,views=[],[],[]
    slices,records={},{}
    aud.pre+=time.monotonic()-aud.t
    aud.t=time.monotonic()
    for ci,c in enumerate(CL):
        ids=hist.ids(c)
        n=len(ids)
        maps,es,d,na,nb=category(c,ci,n,hist,design,aud,fit)
        for row in es:
            for i in range(n):
                errors.append(dict(category=c,index=i,view=row["view"],
                                   **{k:float(v[i]) for k,v in row.items() if k!="view"}))
        if fit:
            r.write(folder/(c+".json"),d)
            slices[c]={j:pm.selections(*(d[j][k] for k in "CHV"),ci,j) for j in range(12)}
        elif not dev:
            t,info=r.calibration_from(c,ids,maps,na,nb,False)
            cuts[c]=t
            k=info["budget"]
            records[c]={}
            for name,value in t.items():
                x=maps["B" if name=="Bcal" else name]
                if name not in ("A","B","P"):
                    req(float(budget(x,k))==value,"INVARIANT","014 rank")
                area=int((x>value).sum())
                records[c][name]=dict(threshold=value,area=area,ties=int((x==value).sum()),shortfall=k-area)
        else:
            with hist.p(c+"-weights.npy","resampling",c).open("rb") as f:
                req(np.array_equal(np.load(f,allow_pickle=False),weights[ci][1:]),"ASSET","paired weights")
            a,b=counts(c,maps,cuts[c])
            objects.extend(a)
            views.extend(b)
        aud.categories.append(c)
        aud.probe()
    r.write(folder/"replay.json",aud.replay)
    if fit:
        # Split by category to keep public files small.
        for c in CL:
            r.table(folder/(c+"-errors.csv"),[z for z in errors if z["category"]==c])
        r.write(folder/"slices.json",slices)
        audit_design(folder)
    elif not dev:
        r.write(folder/"thresholds.json",cuts)
        r.write(folder/"budgets.json",records)
        calibration_audit(folder)
    else:
        r.write(folder/"weights.json",[st.digest(a) for a in weights])
        r.write(folder/"errors.json",errors)
        r.write(folder/"objects.json",objects)
        r.table(folder/"views.csv",views)
        r.write(folder/"summary.json",summary(objects))
        # Regression is mandatory before a C20 verdict is written.
        paired=[dict(z,identity=hist.ids(z["category"])[z["identity"]]) for z in objects]
        verdict,baseline=r.all_risk(paired,weights,False)
        sm=risk(objects,errors,weights)
        req(verdict==sm["development"] and all(np.allclose(baseline[k],sm[k]["ordinary"],atol=1e-10,rtol=0)
            for k in ("pixel","object")),"INVARIANT","independent risk")
        r.write(folder/"risk.json",sm)
        return development_audit(folder)
    return "PASS"

def verify_inputs(stage,folder,doc):
    files=read(folder/"access.json")
    if stage=="bridge":
        req(not files,"ASSET","private access")
        return
    expected,prior=registrations(stage)
    ids=read(r.FOLDS)["folds"]
    needed={(c,f"{c}-{j}-lights.npz") for c in CL for j in range(12)}
    needed.update((c,c+"-native.npz") for c in CL)
    if stage=="development":
        needed.update((c,c+"-weights.npy") for c in CL)
    for item in files:
        c,name=item["category"],item["name"]
        check_file(stage,c,name,item["role"])
        needed.remove((c,name))
        req(item["stage"]==stage and item["ids"]==hashlib.sha256(
            "\n".join(ids[c][stage]).encode()).hexdigest() and
            item["bytes"]==int(prior[name]["bytes"])==expected["external"][name]["bytes"] and
            item["sha256"]==prior[name]["sha256"]==expected["external"][name]["sha256"],
            "ASSET","manifest")
    req(not needed and doc["completed"]==CL,"ASSET","missing files")
    replay=read(folder/"replay.json")
    req([(a["category"],a["view"]) for a in replay]==[(c,j) for c in CL for j in range(12)]
        and all(a["A_B"]<=2e-6 and a["F40_node"]<=2e-6 and a["F40_pixel"]<=1e-5
                for a in replay),"BASELINE_REGRESSION","replay evidence")


def validate(stage,producer_id,previous,local=False):
    check_stage(stage)
    folder=BASE/stage
    p=folder/"seal.json"
    req(folder.resolve()==Path.cwd()/folder and not p.is_symlink(),"ASSET","seal path")
    doc=read(p)
    if doc["verdict"]=="PASS":
        check_predecessor(doc,stage,producer_id,previous)
    else:
        req(doc["producer"]==producer_id and doc["previous"]==previous and doc["stage"]==stage
            and doc["config"]==sha(CFG) and doc["e3_authorized"] is False and doc["release_authorized"] is False
            and doc["exit"]==1,"INVARIANT","invalid stop")
    req(not any(f.is_symlink() for f in folder.iterdir()) and
        doc["outputs"]=={f.name:sha(f) for f in folder.iterdir() if f!=p},"INVARIANT","changed artifacts")
    if local:
        req(doc["parent"]==git("rev-parse",git("log","-1","--format=%H","--",p.as_posix())+"^"),"CONFLICT","parent")
        local_seal=safe(ROOT/stage/"seal.json")
        req(sha(local_seal)==sha(p),"CONFLICT","attempt mismatch")
    verdict=doc["verdict"]
    if not verdict.startswith("BLOCKED_"):
        req(verdict=="PASS" or stage=="development","INVARIANT","invalid early verdict")
        verify_inputs(stage,folder,doc)
        res=doc["resources"]
        req(res["peak_rss"]<=8*r.GIB and res["allocated"]<=8*r.GIB and res["free_bytes"]>=30*r.GIB
            and res["seconds"]<=(14400 if stage in ("bridge","fit") else 7200)
            and res["output_bytes"]<=20*r.GIB,"RESOURCE","limits")
        if stage=="bridge":
            verify_bridge(read(folder/"calls.json"))
            req(read(folder/"tests.json")["exit"]==0 and len(set(read(folder/"tests.json")["tests"]))==26,"INVARIANT","regressions")
        elif stage=="fit":
            audit_design(folder)
        elif stage=="calibration":
            calibration_audit(folder)
        else:
            req(summary(read(folder/"objects.json"))==read(folder/"summary.json"),"INVARIANT","summary")
            req(development_audit(folder)==verdict,"INVARIANT","verdict")
    return doc


def gate(stage):
    index=check_stage(stage)
    req(git("branch","--show-current")==r.BRANCH and not git("status","--porcelain"),
        "CONFLICT","clean task branch required")
    chain=producer()
    req(len(chain)==index+1,"CONFLICT","out of order or repeated")
    root=safe(ROOT)
    req(not safe(root/stage).exists() and not (BASE/stage).exists() and
        (BASE/stage).resolve()==Path.cwd()/BASE/stage,"CONFLICT","exclusive attempt")
    previous=None
    for i,prior in enumerate(ORDER[:index]):
        req(git("log","-1","--format=%H","--",(BASE/prior/"seal.json").as_posix())==chain[i+1],
            "CONFLICT","missing committed predecessor")
        doc=validate(prior,chain[0],previous,True)
        req(doc["verdict"]=="PASS","CONFLICT","predecessor not PASS")
        previous=sha(BASE/prior/"seal.json")
    return chain[0],previous


def audit(stage):
    index=check_stage(stage)
    chain=producer()
    previous=None
    for k in ORDER[:index+1]:
        doc=validate(k,chain[0],previous)
        print(k,doc["verdict"],doc["exit"])
        req(k==stage or doc["verdict"]=="PASS","CONFLICT","prior stop")
        previous=sha(BASE/k/"seal.json")
    if stage=="development" and not doc["verdict"].startswith("BLOCKED_"):
        print(read(BASE/stage/"risk.json"))
    print("E3 NOT_RUN")


def run(stage):
    global ACTIVE
    check_stage(stage)
    start=time.monotonic()
    producer_id,previous=gate(stage)
    import torch
    import resource
    torch.set_num_threads(1)
    path=safe(ROOT/stage)
    path.mkdir(exist_ok=False)
    folder=BASE/stage
    folder.mkdir(exist_ok=False)
    pre=read(BASE/"bridge"/"seal.json")["resources"]["seconds"] if stage=="fit" else 0.
    aud=r.Audit(stage,path,False,pre)
    initial=r.stamp()
    done=threading.Event()
    sample=dict(peak_rss=0,allocated=0,output_bytes=0,free_bytes=shutil.disk_usage(path).free)
    exceeded=threading.Event()
    def monitor():
        while True:
            sample.update(seconds=time.monotonic()-start+pre,
                peak_rss=max(r.rss(),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024),
                allocated=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_initialized() else 0,
                output_bytes=sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()),
                free_bytes=min(sample["free_bytes"],shutil.disk_usage(path).free))
            if (sample["seconds"]>(14400 if stage in ("bridge","fit") else 7200)
                or max(sample["allocated"],sample["peak_rss"])>8*r.GIB
                or sample["free_bytes"]<30*r.GIB or sample["output_bytes"]>20*r.GIB):
                import _thread
                exceeded.set()
                _thread.interrupt_main()
                break
            if done.wait(1):
                break
    watch=threading.Thread(target=monitor,daemon=True)
    watch.start()
    error=None
    try:
        req(sample["free_bytes"]>=30*r.GIB,"RESOURCE","disk")
        runtime=read(st.FREEZE)["runtime"]
        req(str(torch.__version__)==runtime["torch"] and np.__version__==runtime["numpy"],"ASSET","runtime mismatch")
        if stage=="bridge":
            from .normal019_score import integrate
            cmd=[sys.executable,"-B","-m","unittest","discover","-s","tests/attribution","-p","test_normal019.py","-v"]
            z=subprocess.run(cmd,capture_output=True,text=True)
            (path/"unittest.log").write_text(z.stderr)
            tests=[s for s in z.stderr.splitlines() if s.endswith("... ok")]
            r.write(folder/"tests.json",dict(command=["python",*cmd[1:]],exit=z.returncode,tests=tests))
            req(z.returncode==0 and len(tests)==26,"IMPLEMENTATION","regression failure")
            r.write(folder/"calls.json",integrate())
            verdict="PASS"
        else:
            ACTIVE=(stage,aud)
            aud.pre=pre+time.monotonic()-start
            aud.t=time.monotonic()
            verdict=compute(stage,aud,folder)
        sample.update(seconds=time.monotonic()-start+pre,peak_rss=max(sample["peak_rss"],r.rss()),
            allocated=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_initialized() else 0)
        req(sample["seconds"]<=(14400 if stage in ("bridge","fit") else 7200) and
            max(sample["allocated"],sample["peak_rss"])<=8*r.GIB and
            sample["free_bytes"]>=30*r.GIB and sample["output_bytes"]<=20*r.GIB,"RESOURCE","cap exceeded")
    except (Exception,KeyboardInterrupt) as exc:
        import traceback
        (path/"first-error.log").write_text(traceback.format_exc())
        verdict=exc.code if isinstance(exc,r.Block) else ("BLOCKED_ASSET" if isinstance(exc,(OSError,KeyError)) else "BLOCKED_IMPLEMENTATION")
        if exceeded.is_set(): verdict="BLOCKED_RESOURCE"
        error=dict(kind=type(exc).__name__,function=traceback.extract_tb(exc.__traceback__)[-1].name,
                   condition=exc.detail if isinstance(exc,r.Block) else "see local first error")
    finally:
        ACTIVE=None
        done.set()
        watch.join()
    r.write(folder/"access.json",aud.inputs)
    doc=dict(stage=stage,issue=ISSUE,producer=producer_id,parent=git("rev-parse","HEAD"),
        config=sha(CFG),previous=previous,synthetic=stage=="bridge",e3_authorized=False,
        release_authorized=False,E3="NOT_RUN",completed=aud.categories,resources=sample,first_error=error,
        estimate_seconds=getattr(aud,"estimate",None),started=initial,finished=r.stamp(),
        versions=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__),
        outputs={f.name:sha(f) for f in folder.iterdir()},verdict=verdict,exit=int(verdict!="PASS"))
    r.write(path/"seal.json",doc)
    r.write(folder/"seal.json",doc)
    print(stage,verdict,error,sample)
    return doc["exit"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run","audit","freeze"])
    parser.add_argument("stage",nargs="?",choices=ORDER)
    args=parser.parse_args()
    if args.action=="freeze" and args.stage is None:
        BASE.mkdir(exist_ok=False)
        r.write(BASE/"authorization.json",AUTH)
        r.write(CFG,config())
    elif args.action=="audit":
        audit(args.stage)
    else:
        sys.exit(run(args.stage))
