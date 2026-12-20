"""TASK-019 v5. Synthetic-only, no real stages or user-specified input paths."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
from . import phase_revision as rev
from .phase_evidence import close, require
METHODS = ('A','B','P','B40','C20','R20','D20','H20','V20','Cflip')

START = "4eed16c23252c11d7a3fe25f85ce610c617f76bb"
DEST = Path(rev.LEDGER, "e0-stable-v5")
OLD = Path(rev.REV)
FREEZE = DEST / "freeze-v5-source.json"
DRAWS = [[1,1,1,1], [2,0,2,0], [0,2,0,2]]
GIB = 1 << 30
SITE = "adeval.mem_effic._trapezoid_intep:302"
WARN = ["mem_effic.py", 302, "RuntimeWarning", "invalid value encountered in scalar divide"]


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def config():
    files = list(rev.binding_paths()) + [
        "instructions/TASK-019-E0-STABLE.md", "tools/attribution/stable_e0.py",
        "tests/attribution/test_stable_e0.py", "vicad_syn/experiment.py",
        (DEST/"freeze-v5.json").as_posix(),
        *[q.as_posix() for q in (DEST/"initial").glob("*.json")],
        *[p.as_posix() for p in OLD.glob("*.json")]]
    return dict(base=START, version=5, seed=420190, draws=DRAWS, release_authorized=False,
                boxes=50, limits=[.30,.05], atol=1e-10, bounds=load(Path(rev.CONFIG))["bounds"],
                runtime=load(OLD/"metrics.json")["versions"],
                inputs={p:rev.lf(Path(p).read_bytes()) for p in files})


def check_input(x, mask):
    require(x.dtype == np.float32 and mask.dtype == bool and mask.shape == x.shape
            and np.isfinite(x).all() and (x>=0).all(), "scores or masks")


def check_hist(h):
    require(h.shape[-1:]==(52,) and np.isfinite(h).all() and (h>=0).all()
            and np.isfinite(h.sum()), "finite nonnegative 52-entry histogram")


def curve(p,n):
    for h in (p,n):
        check_hist(h)
        require(h.shape==(52,) and h.sum()>0, "mass")
    # Same threshold order as ADEval weighted_roc, reversed for integration.
    def vertices(h):
        a=np.cumsum(h)
        return ((a[-1]-a[:-1])/a[-1])[::-1]
    return vertices(n),vertices(p)


def segment(x,y):
    for a in (x,y):
        require(a.shape==(51,) and np.isfinite(a).all() and (a>=0).all()
                and (a<=1).all() and (np.diff(a)>=0).all(), "monotone ROC")
    i=int(np.searchsorted(x,.30,side="right"))
    require(0<i<len(x), "no crossing")
    a,b,c,d=map(float,(x[i-1],x[i],y[i-1],y[i]))
    require(a<=.30<b and b>a, "crossing width")
    return dict(left=[a,c],right=[b,d],width=b-a,ratio=(.30-a)/(b-a),
                denominator=c+.5*(d-c),prior=float(np.sum((y[:i-1]+y[1:i])*np.diff(x[:i])/2)))


def correct(raw, cut, trace, notes, geometric):
    require(math.isfinite(geometric), "undefined reference")
    if math.isfinite(raw):
        close(raw,geometric,"finite parity")
        require(not notes, "unexpected warning")
        return raw, False
    a,c=cut["left"]
    b,d=cut["right"]
    w=b-a
    require(math.isnan(raw) and a<=.30<b and w>0 and w==cut["width"]
            and c==d==cut["denominator"]==0 and notes==[WARN]
            and len(trace)==1, "ineligible nonfinite")
    t=trace[0]
    require(t["site"]==SITE and t["rect_ratio"]=="nan" and t["heights"]==[0.,0.]
            and t["fraction"]==cut["ratio"]==(.30-a)/w and 0<=t["area"]<=1e-10
            and all(math.isfinite(t[k]) for k in ("lo","hi","total","fraction","area"))
            and t["lo"]==cut["prior"] and t["total"]-(t["lo"]+t["hi"])==t["area"],
            "unproven first fault")
    dx=min(w,max(0.,.30-a))
    value=(t["lo"]+dx*(c+(d-c)*dx/(2*w)))/.30
    close(value,geometric,"corrected segment")
    return value,True


def source_site(target):
    import inspect
    lines,start=inspect.getsourcelines(target)
    matches=[i for i,line in enumerate(lines,start)
             if line.strip()=="rect_ratio = y1 / (y1 + 0.5 * (y2 - y1))"]
    require(matches==[302],"unexpected division source")
    return target.__module__+"."+target.__name__+":"+str(matches[0])


def capture(acc):
    # Observe actual frames without changing the library or NumPy's arithmetic.
    target=acc._aupro.__func__.__globals__["_trapezoid_intep"]
    site=source_site(target)
    trace=[]
    def watch(frame,event,result):
        if event=="return" and frame.f_code is target.__code__:
            z=frame.f_locals
            outer=frame.f_back.f_locals
            trace.append(dict(site=site,
                              rect_ratio=str(float(z["rect_ratio"])),
                              heights=[float(z["y1"]),float(z["y2"])],
                              fraction=float(z["interp"]),area=float(z["area"]),
                              lo=outer["lo"],hi=outer["hi"],total=outer["tot"]))
    old=sys.getprofile()
    with warnings.catch_warnings(record=True) as notes, np.errstate(all="warn"):
        warnings.simplefilter("always")
        try:
            sys.setprofile(watch)
            raw=float(acc._aupro())
        finally:
            sys.setprofile(old)
    return raw,trace,[[Path(w.filename).name,w.lineno,w.category.__name__,str(w.message)] for w in notes]


def make_acc(device,bounds):
    require(device in ("cpu","cuda"),"explicit backend")
    if device=="cpu":
        from adeval.iterative import EvalAccumulator
    else:
        from adeval.iterative_cuda import EvalAccumulator
    return EvalAccumulator(0.,1.,*bounds,nstrips=50)


def objects(x,m,device,bounds):
    import torch
    check_input(x,m)
    out=[]
    for a,b in zip(x,m,strict=True):
        acc=make_acc(device,bounds)
        if device=="cpu":
            acc.add_anomap_batch(a.astype(np.float64),b.astype(np.uint8))
        else:
            acc.add_anomap_batch(torch.tensor(a,device=device,dtype=torch.float32),
                                 torch.tensor(b,device=device,dtype=torch.uint8))
        row=[]
        for k in ("weighted_pos_stat","weighted_neg_stat"):
            h=getattr(acc._pixel_acc,k)
            if device=="cuda":
                require(h.is_cuda and h.dtype==torch.float64,"CUDA buffer")
                h=h.cpu().numpy()
            require(isinstance(h,np.ndarray) and h.dtype==np.float64,"stat dtype")
            check_hist(h)
            row.append(h.copy())
        out.append(row)
    return np.array(out)


def score(h,weights,device,bounds,ledger,tag):
    import torch
    from .phase_revised_metrics import independent_integral
    from .p2_metrics import integrate_histograms
    check_hist(h)
    acc=make_acc(device,bounds)
    # Preserve object order, including repeated objects in the direct control.
    for pair,count in zip(h,weights,strict=True):
        for k,a in zip(("weighted_pos_stat","weighted_neg_stat"),pair,strict=True):
            dst=getattr(acc._pixel_acc,k)
            dst += a*count if device=="cpu" else torch.tensor(a,device=device)*count
    p,n=[getattr(acc._pixel_acc,k) for k in ("weighted_pos_stat","weighted_neg_stat")]
    if device=="cuda":
        p,n=p.cpu().numpy(),n.cpu().numpy()
    x,y=curve(p,n)
    fx,fy,_=acc._pixel_acc.weighted_roc()
    require(np.array_equal(x,fx[::-1]) and np.array_equal(y,fy[::-1]),"official vertices")
    cut=segment(x,y)
    raw,trace,notes=capture(acc)
    record=dict(tag=tag,weights=weights,official30=raw if math.isfinite(raw) else str(raw),
                warnings=notes,trace=trace,cut=cut,aggregate_sha256=digest(np.stack([p,n])))
    ledger.append(record)
    area,small=(independent_integral(p,n,t) for t in (.30,.05))
    hist05=float(integrate_histograms(p,n,.05))
    close(hist05,small,"historical .05")
    stable,trigger=correct(raw,cut,trace,notes,area)
    record.update(stable30=stable,historical05=hist05,independent=[area,small],
                  difference=None if trigger else abs(raw-stable),trigger=trigger,
                  reason=SITE if trigger else "finite parity")
    return stable


def control():
    a=np.linspace(.1,.9,12*16*16,dtype=np.float32).reshape(12,16,16)
    x=np.stack([a,a[::-1],a,a])
    m=np.zeros_like(x,dtype=bool)
    m[2:,4,3:9,2:7]=True
    x[2][m[2]]=.05
    x[3][m[3]]=.98
    return x,m


def paired(x,m,device,bounds,rec):
    h=objects(x,m,device,bounds)
    rec["hist"]=h.tolist()
    for j,w in enumerate(DRAWS):
        score(h,w,device,bounds,rec["calls"],f"weighted/{j}")
        ids=np.repeat(np.arange(4),w)
        direct=objects(x[ids],m[ids],device,bounds)
        require(np.array_equal(direct,h[ids]),"direct object mismatch")
        rec.setdefault("repeat_hashes",[]).append(digest(direct))
        score(direct,[1]*4,device,bounds,rec["calls"],f"repeat/{j}")

def matrix_cell(x,m,device,bounds,rec):
    from .phase_evaluation import evaluate_class, METHODS as frozen_methods
    require(frozen_methods==METHODS,"slots")
    with tempfile.TemporaryDirectory(prefix="synthetic-v5-") as td:
        path=Path(td)/"map.npy"
        np.save(path,x,allow_pickle=False)
        rec["seal"]=digest(np.fromfile(path,dtype=np.uint8))
        rec["bytes"]=path.stat().st_size
        z=np.load(path,mmap_mode="r",allow_pickle=False)
        def adapter(a,b,backend):
            require(backend==device and a is z,"backend and sealed prediction")
            name=METHODS[len(rec["calls"])//2]
            h=objects(a,b,backend,bounds)
            if "hist" not in rec:
                rec["hist"]=h.tolist()
            require(np.array_equal(h,rec["hist"]),"object histogram drift")
            for j in range(2):
                value=score(h,[1,1],device,bounds,rec["calls"],f"{name}/{j}")
            return h[:,0],h[:,1],value
        try:
            out=evaluate_class("Bird",dict.fromkeys(METHODS,z),m,np.array([0,1]),
                               np.array([False,True]),dict.fromkeys(METHODS,.5),
                               np.array([[1,1]]),device=device,region_histograms=adapter)
            rec["summary"]={k:{t:out["draws"][k,t].tolist() for t in ("AP","pro30","pro05")}
                            for k in METHODS}
        finally:
            z._mmap.close()
            rec["after"]=digest(np.fromfile(path,dtype=np.uint8))
        require(rec["seal"]==rec["after"],"seal changed")


def inputs():
    for side in (16,224):
        x=np.arange(24*side**2,dtype=np.float32).reshape(2,12,side,side)
        x/=np.float32(x.size)
        m=np.zeros_like(x,dtype=bool)
        m[1,4,3:9,2:7]=True
        yield f"{side}/ramp",x,m
        yield f"{side}/strong",x+np.float32(.35)*m,m
    yield "control",*control()


def bounds_for(x):
    return [float(x.min())-1e-9,float(x.max())+1e-9]


def run_matrix():
    import importlib
    from importlib import metadata
    import platform
    import torch
    torch.set_num_threads(1)
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),
                 cuda=torch.version.cuda,numpy=np.__version__,scipy=metadata.version("scipy"),
                 adeval=metadata.version("adeval"),sources={})
    expected=load(FREEZE)["runtime"]
    for k in expected["sources"]:
        runtime["sources"][k]=hashlib.sha256(Path(importlib.import_module(k).__file__).read_bytes()).hexdigest()
    require(runtime==expected,"runtime and source hashes")
    rows=[]
    for key,x,m in inputs():
        for device in ("cpu","cuda"):
            row=dict(key=key,device=device,bounds=bounds_for(x),x=digest(x),mask=digest(m),calls=[])
            rows.append(row)
            if device=="cuda" and not torch.cuda.is_available():
                row.update(error="CUDA unavailable")
                continue
            try:
                (paired if key=="control" else matrix_cell)(x,m,device,row["bounds"],row)
            except Exception as exc:
                row.update(error=type(exc).__name__+": "+str(exc)[:220])
    return dict(runtime=runtime,rows=rows,cuda_bytes=int(torch.cuda.max_memory_allocated()))


def check_call(call,h,weights,tag):
    """Independent prefix-mass and clipped-segment reconstruction from public evidence."""
    require(call["tag"]==tag and call["weights"]==weights,"call identity")
    a=np.sum(h*np.asarray(weights)[:,None,None],axis=0)
    require(digest(a)==call["aggregate_sha256"],"aggregate")
    p,n=a
    for hist in (p,n):
        require(len(hist)==52 and np.isfinite(hist).all() and (hist>=0).all()
                and math.fsum(hist)>0,"histogram")
    def coords(v):
        mass=math.fsum(v)
        return [(mass-math.fsum(v[:j]))/mass for j in range(51,0,-1)]
    x,y=coords(n),coords(p)
    def area(limit):
        total=0.
        for u,v,l,r in zip(x,x[1:],y,y[1:]):
            if v<=u or u>=limit:
                continue
            dx=min(limit,v)-u
            total+=dx*(l+.5*(r-l)*dx/(v-u))
        return total/limit
    for k,t in enumerate((.3,.05)):
        close(call["independent"][k],area(t),"reference")
        close(call[("stable30","historical05")[k]],area(t),"summary integral")
    j=next(i for i,u in enumerate(x) if u>.30)
    require(j>0,"cut")
    left,right=[x[j-1],y[j-1]],[x[j],y[j]]
    z=call["cut"]
    require(z["left"]==left and z["right"]==right and z["width"]==right[0]-left[0]>0
            and z["ratio"]==(.3-left[0])/z["width"]
            and z["denominator"]==(left[1]+right[1])/2,"recorded segment")
    raw=call["official30"]
    trigger=raw=="nan"
    require(call["trigger"] is trigger and len(call["trace"])==1,"cause")
    t=call["trace"][0]
    require(t["site"]==SITE and t["heights"]==[left[1],right[1]]
            and t["fraction"]==z["ratio"],"interpolation trace")
    def trap(start,end):
        return math.fsum((x[i]-x[i-1])*(y[i]+y[i-1])/2 for i in range(start+1,end))
    for field,expected in (("lo",trap(0,j)),("hi",trap(j,len(x))),("total",trap(0,len(x)))):
        close(t[field],expected,field)
    close(z["prior"],t["lo"],"prior")
    close(t["area"],t["total"]-(t["lo"]+t["hi"]),"strip")
    if trigger:
        require(call["warnings"]==[WARN] and call["reason"]==SITE and t["rect_ratio"]=="nan"
                and left[1]==right[1]==z["denominator"]==0 and 0<=t["area"]<=1e-10
                and call["difference"] is None,"fault evidence")
        close(call["stable30"],t["lo"]/.3,"prior preserved")
    else:
        require(call["warnings"]==[] and call["reason"]=="finite parity","finite source")
        close(raw,area(.3),"official")
        close(call["difference"],abs(raw-call["stable30"]),"difference")
    return trigger


def verify_cell(row,x,m,prior):
    require(row["x"]==digest(x) and row["mask"]==digest(m) and row["bounds"]==bounds_for(x),
            "frozen inputs")
    h=np.asarray(row["hist"])
    check_hist(h)
    calls=row["calls"]
    if row["key"]=="control":
        require(h.shape==(4,2,52) and len(calls)==6,"control count")
        flags=[]
        for i,w in enumerate(DRAWS):
            a,b=calls[2*i:2*i+2]
            repeated=h[np.repeat(np.arange(4),w)]
            require(row["repeat_hashes"][i]==digest(repeated),"fresh repetition")
            flag=check_call(a,h,w,f"weighted/{i}")
            require(flag==check_call(b,repeated,[1]*4,f"repeat/{i}"),"repeat trigger")
            for k in ("stable30","historical05"):
                close(a[k],b[k],"repetition parity")
            flags.append(flag)
        require(flags==[False,True,False],"nonidentity change")
        return
    old=prior["revision"]
    require(row["x"]==prior["x_hash"] and row["mask"]==prior["m_hash"]
            and np.array_equal(h[:,0],old["positive"]) and np.array_equal(h[:,1],old["negative"]),
            "v4 per-object arrays")
    buf=io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    require(row["seal"]==row["after"]==hashlib.sha256(buf.getvalue()).hexdigest()
            and set(row["summary"])==set(METHODS) and len(calls)==20,"sealed slots")
    scores=x[m]
    ap=sum(int((scores>=s).sum())/int((x>=s).sum()) for s in scores)/len(scores)
    for i,k in enumerate(METHODS):
        table=row["summary"][k]
        require(all(len(table[key])==2 for key in ("AP","pro30","pro05")),"two draws")
        for j in (0,1):
            a=calls[2*i+j]
            check_call(a,h,[1,1],f"{k}/{j}")
            require(a["official30"]==old["official_30"],"v4 raw parity")
            for key,u in (("AP",ap),("pro30",a["stable30"]),("pro05",a["historical05"])):
                close(table[key][j],u,"draw "+key)

def counts(rows):
    def summary(path):
        run=sum(bool(r["calls"]) for r in rows)
        passed=sum("error" not in r and bool(r["calls"]) and
                   all(path in c and c[path]!="nan" for c in r["calls"]) for r in rows)
        return dict(run=run,passed=passed,failed=run-passed,not_run=len(rows)-run)
    calls=[c for r in rows for c in r["calls"]]
    return dict(official=summary("official30"),stable=summary("stable30"),
                calls=len(calls),triggers=sum(c.get("trigger",False) for c in calls),
                official_nan=sum(c.get("official30")=="nan" for c in calls),
                triggered_cells=sum(any(c.get("trigger",False) for c in r["calls"]) for r in rows),
                slots=sum(len(r.get("summary",{})) for r in rows),
                triggered_slots=sum(len({c["tag"].split("/")[0] for c in r["calls"]
                                         if c.get("trigger")}) for r in rows if r["key"]!="control"))


def verdict(data,v):
    require(data["runtime"]==config()["runtime"],"versions")
    ledger={(str(c["side"])+"/"+c["fixture"],c["device"]):c
            for c in load(OLD/"metrics.json")["cases"]}
    rows={(a["key"],a["device"]):a for a in data["rows"]}
    require(len(rows)==len(data["rows"])==10,"unique cells")
    tests=v["tests"]
    require(len(tests)==len(set(tests))==46 and all(t.endswith(("... ok"," PASS")) for t in tests)
            and v["command_exit"]==[0,0,0,0] and v["commands"]==COMMANDS,"regressions")
    require(min(v["free_before"],v["free_after"])>=30*GIB
            and 0<v["rss_bytes"]<=8*GIB and 0<data["cuda_bytes"]<=8*GIB
            and 0<v["elapsed_seconds"]<=14400 and v["output_bytes"]<=20*GIB,"resource limits")
    result=dict(release_authorized=False,stages={s:"NOT_RUN" for s in rev.STAGES})
    for dev in ("cpu","cuda"):
        for key,x,m in inputs():
            row=rows[key,dev]
            if "error" not in row:
                verify_cell(row,x,m,ledger.get((key,dev)))
        main=counts([r for (k,d),r in rows.items() if d==dev and k!="control"])
        control_stats=counts([rows["control",dev]])
        result[dev]=dict(matrix=main,control=control_stats,
                         stable_pass=main["stable"]["passed"]==4 and control_stats["stable"]["passed"]==1)
    result["official_compatible"]=all(result[d]["matrix"]["official"]["passed"]==4 for d in ("cpu","cuda"))
    return result


COMMANDS=[
    ["python","-B","-m","unittest","discover","-s","tests/attribution","-p","test_phase_*.py","-v"],
    ["python","-B","-c","import runpy; m=runpy.run_path('tests/attribution/test_phase_math.py'); "
     "[(m[k](),print(k,'PASS')) for k in sorted(m) if k.startswith('test_')]"],
    ["python","-B","-m","unittest","discover","-s","tests/attribution","-p","test_stable_e0.py","-v"],
    ["python","-B","-m","tools.attribution.phase_revision","audit"],
]


def collect(dest):
    import resource
    from datetime import datetime, timezone
    start=time.monotonic()
    producer=rev.git("rev-parse","HEAD").decode().strip()
    require(rev.git("rev-parse","HEAD^").decode().strip()==START and
            not rev.git("status","--porcelain").strip() and config()==load(FREEZE),"clean producer")
    require(not dest.resolve().is_relative_to(Path.cwd()),"external directory")
    dest.mkdir(exist_ok=False)
    free=lambda:shutil.disk_usage(dest).free
    v=dict(started=datetime.now(timezone.utc).isoformat(),producer=producer,
           free_before=free(),commands=COMMANDS,tests=[],command_exit=[],seconds=[])
    require(v["free_before"]>=30*GIB,"disk")
    for cmd in COMMANDS:
        t=time.monotonic()
        a=subprocess.run(cmd,capture_output=True,text=True,timeout=14400-(t-start))
        v["command_exit"].append(a.returncode)
        v["seconds"].append(time.monotonic()-t)
        v["tests"].extend(s for s in (a.stdout+a.stderr).splitlines() if s.startswith("test_"))
        print(a.returncode,v["seconds"][-1],flush=True)
        if a.returncode:
            save(dest/"validation.json",v)
            print(a.stderr[-1500:])
            return 1
    require(len(set(v["tests"]))==46,"test count")
    data=run_matrix()
    save(dest/"calls.json",data)
    v.update(free_after=free(),elapsed_seconds=time.monotonic()-start,
             rss_bytes=max(resource.getrusage(k).ru_maxrss for k in
                           (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))*1024,
             output_bytes=(dest/"calls.json").stat().st_size+max(r.get("bytes",0) for r in data["rows"]))
    save(dest/"validation.json",v)
    result=verdict(data,v)
    result.update(producer=producer,base=START,config=rev.lf(FREEZE.read_bytes()),
                  outputs={k:rev.lf((dest/k).read_bytes()) for k in ("validation.json","calls.json")},
                  exit=int(not result["cuda"]["stable_pass"]))
    save(dest/"receipt.json",result)
    print(json.dumps(result))
    return result["exit"]


def audit():
    r=load(DEST/"receipt.json")
    v=load(DEST/"validation.json")
    cfg=load(FREEZE)
    prod=r["producer"]
    require(cfg==config() and r["base"]==START and prod==v["producer"]
            and rev.git("rev-parse",prod+"^").decode().strip()==START
            and rev.git("merge-base",prod,"HEAD").decode().strip()==prod
            and r["config"]==rev.lf(FREEZE.read_bytes())==rev.lf(rev.show(prod,FREEZE.as_posix())),
            "producer freeze")
    for p,h in cfg["inputs"].items():
        require(rev.lf(rev.show(prod,p))==h,"producer "+p)
    require(r["outputs"]=={k:rev.lf((DEST/k).read_bytes()) for k in ("validation.json","calls.json")},
            "outputs")
    expected=verdict(load(DEST/"calls.json"),v)
    require(all(r[k]==val for k,val in expected.items()) and r["exit"]==int(not expected["cuda"]["stable_pass"]),
            "derived verdict")
    print(json.dumps(expected,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","collect","audit"))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.action=="freeze":
        DEST.mkdir(exist_ok=True)
        save(FREEZE,config())
    elif args.action=="collect":
        sys.exit(collect(args.output))
    else:
        audit()
