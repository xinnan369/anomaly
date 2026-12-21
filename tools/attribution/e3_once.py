"""One-shot E3. No private path parameters, no training, no fallback."""
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from . import e3_prepare as p, e3_device, e3_score, e3_ledger, normal019_compute
from . import phase_run as r, stable_e0 as st
from .phase_run import read, write, git, req, CLASSES as CL
from .phase_evaluation import METHODS

BASE = "a775d2506dc779c29dc173455d93789d94a427c6"
VOL = Path("/mnt/e/date")
ENV = VOL/"task-019-env-fd34f5a/ref"
HERE = r.ART/"e3-v1"
LOCK = HERE/"reservation.json"
ROOT = VOL/"task-019-e3-7888684517"
CFG = HERE/"freeze.json"
PRE = HERE/"preflight.json"
LIVE = None


def configuration():
    files = list(read(p.NORMAL/"freeze.json")["files"])
    files += [str(r.HIST/(c+"-design.json")) for c in CL]
    files += [str(r.HIST/"assignments.csv"),str(r.FOLDS)]
    files += ["instructions/TASK-019-E3.md", "tests/attribution/test_e3_once.py",
              "tests/attribution/test_e3_prepare.py", str(p.NORMAL/"freeze.json")]
    files += [str(q) for q in Path("tools/attribution").glob("e3_*.py")]
    return dict(issue=7888684517, base=BASE, env=p.ENV, seed=420123, draws=10000,
                release_authorized=False, only="E3", methods=list(METHODS),
                test="test4", limits=[43200,8,8,20,30], normal=p.verify_normal(),
                files={k:r.digest(Path(k),True) for k in sorted(set(files))},
                environment_files={k:p.digest(ENV/k) for k in
                read(ENV/"tools/environment/compatibility-v1.json")["bindings"]})


def check_chain(stage):
    req(git("rev-parse",BASE+"^")==p.BASE and git("branch","--show-current")==r.BRANCH and not git("status","--porcelain")
        and not LOCK.exists() and not ROOT.exists() and not ROOT.is_symlink(),
        "CONFLICT","dirty, wrong branch or already reserved")
    chain=git("rev-list","--first-parent","--reverse",p.BASE+"..HEAD").splitlines()
    req(len(chain)==stage and chain[0]==BASE and read(CFG)==configuration(),
        "CONFLICT","production chain")
    history=git("rev-list","--first-parent","--reverse","e83b077.."+p.BASE).splitlines()
    req(history==p.CHAIN+["089373ae445ac66e912efa5791254b295ca3e06c",p.BASE],
        "CONFLICT","normal history")
    req(git("diff","--name-only",p.BASE,"--",str(p.NORMAL),str(r.HIST),str(r.FA),
            "results/connected_reconstruction","results/conditional_tail","results/raw_t2_baseline",
            "results/st_nrc_real_defect","results/decoupled_endpoints")=="","CONFLICT","prior seals")
    req(git("log","-1","--format=%H","--",str(CFG))==chain[1],"CONFLICT","freeze origin")
    if stage==3:
        req(git("diff","--name-only",chain[1],chain[2])==str(PRE)
            and read(PRE)["producer"]==chain[1] and read(PRE)["status"]=="PASS"
            and read(PRE)["config"]==p.digest(CFG),"CONFLICT","preflight")
    return chain


def fingerprint():
    import torch
    path=ENV/"tools/environment/fingerprint.py"
    spec=importlib.util.spec_from_file_location("env019",path)
    fp=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    policy=fp.load_policy()
    profile=fp.capture(ENV,VOL,"Codex","local","cuda","float32",420123,
                       "on" if torch.are_deterministic_algorithms_enabled() else "off",policy)
    req(profile["git"]==dict(sha=p.ENV,dirty=False) and
        profile["bindings"]==read(CFG)["environment_files"],"CONFLICT","ENV binding")
    return fp.manifest("E3-7888684517","e3",profile,policy)


def device():
    import torch
    d=e3_device.check(VOL)
    rt=read(r.ART/"e0-stable-v5/freeze-v5-source.json")["runtime"]
    # PyTorch distribution metadata and compiled local version have distinct meanings.
    d["torch_runtime"]=str(torch.__version__)
    req(d["mismatches"]==["torch"] and d["version"]["torch"]=="2.2.2"
        and d["torch_runtime"]==rt["torch"]=="2.2.2+cu121"
        and d["gpu"]=="NVIDIA GeForce RTX 3090" and d["cuda_available"]
        and d["normal_table_verdict"]=="PASS" and d["designs"]==120 and
        d["source_hashes"]==rt["sources"],"IMPLEMENTATION","CUDA runtime mismatch")
    return d


def preflight():
    import torch
    chain=check_chain(2)
    d=device()
    from . import normal019 as normal
    normal.audit("development")
    profile=fingerprint()
    checks=[]
    for names in ("test_e3_prepare test_phase_revision_stats test_phase_evaluation test_phase_stats test_phase_revision_diagnostics test_stable_e0","test_e3_once"):
        res=subprocess.run([sys.executable,"-B","-m","unittest","-v",*names.split()],
                           capture_output=True,text=True)
        if res.returncode:
            print(res.stderr)
            raise RuntimeError("regression")
        checks.extend(x for x in res.stderr.splitlines() if x.endswith(" ... ok"))
    x,m=st.control()
    b=st.bounds_for(x)
    h=st.objects(x,m,"cuda",b)
    counts=[]
    for i,w in enumerate(st.DRAWS):
        rows=[]
        st.score(h,list(w),"cuda",b,rows,"C20/"+str(i))
        e3_ledger.check_row(rows[0],np.asarray(w),"C20",i)
        counts.append(rows[0]["stable30"])
    req(np.allclose(counts,[2/3,0,1],rtol=0,atol=1e-10),"INVARIANT","bridge")
    h=h[np.arange(70)%4]
    w=np.ones(70,dtype=int)
    t=time.perf_counter()
    for i in range(256):
        rows=[]
        st.score(h,w.tolist(),"cuda",b,rows,"C20/"+str(i))
        e3_ledger.check_row(rows[0],w,"C20",i)
        json.dumps(rows,allow_nan=False)
    dt=(time.perf_counter()-t)/256
    estimate=dt*1000100*1.5+7200
    # Ten mapped predictions of a class, plus label/distances, AP blocks and runtime.
    mem=70*12*224*224*4*19+3*r.GIB
    space=16835051520+1000100*2048+1024**3
    req(estimate<43200 and mem<8*r.GIB and space<20*r.GIB and
        shutil.disk_usage(VOL).free>50*r.GIB,"RESOURCE","preflight")
    write(PRE,dict(status="PASS",producer=chain[1],config=p.digest(CFG),utc=r.stamp(),
        device=d,environment=profile,attempts=0,tests=checks,synthetic=counts,
        seconds_per_call=dt,estimate_seconds=estimate,rss_estimate=mem,space_estimate=space,
        allocated_probe=torch.cuda.max_memory_allocated(),rss_probe=r.rss(),
        comparison="SEPARATE; historical manifests unavailable",runtime_check="MATCH"))
    print(len(checks),dt,estimate,mem,space)


def reserve():
    import torch
    chain=check_chain(3)
    torch.set_num_threads(1)
    d=device()
    env=fingerprint()
    req(d["target_free_bytes"]>50*r.GIB,"RESOURCE","reserve space")
    manifest=dict(issue=7888684517,nonce=secrets.token_hex(16),producer=chain[1],
        preflight=chain[2],preflight_sha=p.digest(PRE),config=p.digest(CFG),
        previous=p.verify_normal()["development_seal"],utc=r.stamp(),profile=env)
    # A unique child of the exact preflight commit. Two workers cannot both fast-forward.
    with LOCK.open("x") as f:
        json.dump(manifest,f,indent=2,sort_keys=True)
        f.write("\n")
    git("-c","core.autocrlf=false","add","--",str(LOCK))
    git("-c","user.name=xinnan369","-c","user.email=56459961+xinnan369@users.noreply.github.com",
        "commit","-qm","Reserve single TASK-019 E3 attempt on the verified CUDA host","--",str(LOCK))
    head=git("rev-parse","HEAD")
    req(git("rev-parse","HEAD^")==chain[2] and not git("status","--porcelain"),"CONFLICT","lease parent")
    git("push","origin",head+":refs/heads/"+r.BRANCH)
    ROOT.mkdir(exist_ok=False)
    write(ROOT/"manifest.json",manifest)
    return head


class Monitor:
    stage="test"
    pre=0
    def __init__(self):
        self.t=time.monotonic()
        self.start=self.t
        self.replay=[]
        self.peak=0
        self.minimum=shutil.disk_usage(VOL).free
        self.failure=None
        self.done=threading.Event()
        self.inputs=[]
        self.predicted={}
        self.completed=[]

    def note(self,**item):
        with (ROOT/"events.jsonl").open("a") as f:
            print(json.dumps(dict(utc=r.stamp(),**item)),file=f)

    def sample(self):
        import torch
        self.peak=max(self.peak,sum(q.stat().st_size for q in ROOT.rglob("*") if q.is_file()))
        self.minimum=min(self.minimum,shutil.disk_usage(VOL).free)
        stats=dict(seconds=time.monotonic()-self.start,rss=r.rss(),allocated=torch.cuda.max_memory_allocated(),
                   output=self.peak,free=self.minimum)
        self.stats=stats
        req(stats["seconds"]<=43200 and max(stats["rss"],stats["allocated"])<=8*r.GIB
            and self.peak<=20*r.GIB and self.minimum>=30*r.GIB,"RESOURCE","monitor")

    def watch(self):
        try:
            while not self.done.wait(2):
                self.sample()
                self.note(**self.stats)
        except BaseException as e:
            self.failure=e
            import _thread
            _thread.interrupt_main()

    def probe(self):
        if self.failure:
            raise self.failure
        req(time.monotonic()-self.start<43200,"RESOURCE","timeout")


def active(a):
    req(a is LIVE and LIVE is not None and not a.done.is_set(),"CONFLICT","inactive E3")
    a.probe()


class Archive:
    stage="test"
    native=r.Archive.native
    def __init__(self,a):
        active(a)
        self.a=a
        self.seal=read(r.HIST/"test-seal.json")
        req(self.seal["attempt"]=="test4" and self.seal["stage"]=="test" and
            self.seal["status"]=="STOP_MIISPR_AP","ASSET","013 role")
        self.bind=r.rows(r.HIST/"test-binding.csv")
        req(len(self.bind)==120 and r.digest(r.HIST/"test-binding.csv",True)==
            self.seal["outputs"]["test-binding.csv"],"ASSET","013 order")
        self.bank={c:read(r.HIST/(c+"-design.json")) for c in CL}
        self.assign=r.rows(r.HIST/"assignments.csv")
        self.high={}

    def order(self,c):
        rows=[z for z in self.bind if z["category"]==c]
        req([int(z["view"]) for z in rows]==list(range(12)) and
            len({(z["ids"],z["n"]) for z in rows})==1 and
            all(z["source"]==self.bank[c][j]["bank"][0]["sha256"] for j,z in enumerate(rows)),
            "ASSET","identity and view order")
        return int(rows[0]["n"]),rows[0]["ids"]

    def p(self,name,role,c):
        active(self.a)
        req(c in CL and role in ("native","lights","weights","targets"),"ASSET","role")
        if role in ("weights","targets"):
            req(self.a.ready==c and list(self.a.predicted)==CL,"CONFLICT","unsealed")
        else:
            req(c not in self.a.predicted,"CONFLICT","sealed class")
        allowed={"native":[c+"-native.npz"],"lights":[f"{c}-{j}-lights.npz" for j in range(12)],
                 "weights":[c+"-weights.npy"],"targets":[c+"-targets.npz"]}
        req(name in allowed[role],"ASSET","file role")
        if role=="targets":
            path=VOL/"task-008c3-st-nrc"/name
            rec=read(r.ASSESS)[name]
        else:
            path=VOL/"task-013/test4"/name
            rec=self.seal["external"][name]
        self.a.note(event="open",category=c,role=role,name=name)
        size=rec.get("bytes",rec.get("size"))
        req(path.resolve()==path and path.is_file() and path.stat().st_size==size
            and p.digest(path)==rec["sha256"],"ASSET",name)
        self.a.inputs.append(dict(name=name,category=c,role=role,bytes=size,sha256=rec["sha256"]))
        return path

    def lights(self,c,j,n):
        z=r.Archive.lights(self,c,j,n)
        self.high[c][:,j]=(z[0]>self.bank[c][j]["high"]).sum(1)
        return z

def predict(h,c,ci):
    a=h.a
    active(a)
    n,order=h.order(c)
    req(n==(69 if c=="Holder" else 70),"ASSET","frozen count")
    h.high[c]=np.empty((n,12,32,32),dtype=np.uint8)
    maps,blocks,_,_,_=normal019_compute.category(c,ci,n,h,h.design,a,False)
    src=[x for x in a.inputs if x["category"]==c]
    req(len(src)==13,"ASSET","source count")
    cuts=read(p.NORMAL/"fit/slices.json")[c]
    inputs={k:dict(source=src,views=list(range(12)),slices=[cuts[str(j)][k] for j in range(12)]
        if k in r.NEW else {"A":"M0","B":"M2","P":"M0+M2","B40":"OHVD x 10"}[k],
        count_per_view=40 if k=="B40" else 10 if k=="A" else 20) for k in METHODS}
    folder=ROOT/c
    sha=p.seal_predictions(folder,c,maps,n,order,inputs)
    del maps
    a.predicted[c]=dict(order=order,inputs=inputs,sha=sha)
    write(ROOT/(c+"-index.json"),a.predicted[c])
    write(HERE/(c+"-seal.json"),dict(sha256=sha,**read(folder/"predictions.json")))
    a.note(event="sealed",category=c,sha=sha)
    a.sample()
    return p.error_rows(c,blocks,n)


def checked(h,c):
    active(h.a)
    req(list(h.a.predicted)==CL and h.a.completed==CL[:CL.index(c)]
        and read(CFG)==configuration(),"CONFLICT","seal order or version")
    n,order=h.order(c)
    item=h.a.predicted[c]
    req(item==read(ROOT/(c+"-index.json")) and order==item["order"],"ASSET","index")
    maps=p.verified_maps(ROOT/c,c,item["sha"],order,item["inputs"])
    req(all(z.shape[0]==n and not z.flags.writeable for z in maps.values()),"ASSET","shape")
    h.a.ready=c
    return maps


def targets(h,c):
    n,order=h.order(c)
    file=h.p(c+"-targets.npz","targets",c)
    with np.load(file,allow_pickle=False) as archive:
        ids=archive["objects"].tolist()
        masks,y,meta=archive["masks"],archive["labels"],archive["metadata"]
    normal=sum(read(r.FOLDS)["folds"][c].values(),[])
    req(len(set(normal))==len(normal) and not set(ids).intersection(normal)
        and p.identity_digest(ids)==order and len(ids)==n and masks.shape==(n,12,224,224)
        and masks.dtype==bool and meta.shape==(n,12) and y.shape==(n,)
        and set(y)=={0,1} and not masks[y==0].any(),"ASSET","target order")
    expected=next(z["mask_sha256"] for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"]
                  if z["category"]==c)
    req(hashlib.sha256(masks.tobytes()).hexdigest()==expected,"ASSET","mask identity")
    y=y.astype(np.int64)
    fire=r.fire_hist(c,ids,y)
    gatecut=read(Path("results/raw_t2_baseline/thresholds.json"))[c][0]["object"]
    base=[z for z in r.rows(r.HIST/f"test-objects-{c}.csv") if z["method"]=="M0"]
    req([z["identity"] for z in base]==ids and
        np.array_equal([float(z["raw_score"])>gatecut for z in base],fire),
        "BASELINE_REGRESSION","R0")
    w=np.load(h.p(c+"-weights.npy","weights",c),allow_pickle=False)
    labels=[y if k==c else np.array([0,1]) for k in CL]
    generated=r.ps.bootstrap_views(list(map(len,labels)),labels,420123)[CL.index(c)]
    req(np.array_equal(w,generated[1:]),"ASSET","historical weights")
    return ids,masks,y,fire,generated


def extra(c,maps,m,fire,cuts,high):
    diag=[]
    grid=np.arange(224)
    edge=np.minimum.outer(np.minimum(grid,223-grid),np.minimum(grid,223-grid))<7
    for name,x in maps.items():
        t=cuts[name]
        errors={k:[0,0.] for k in ("tail","edge","positive","background")}
        sums=np.zeros(9,dtype=np.int64)
        for i in range(len(x)):
            ref=maps["B40"][i]
            sq=(x[i].astype(float)-ref)**2
            tail=ref>=np.quantile(ref,.99,axis=(1,2),method="higher",keepdims=True)
            for k,mask in (("tail",tail),("edge",np.broadcast_to(edge,ref.shape)),
                           ("positive",m[i]),("background",~m[i])):
                errors[k][0]+=int(mask.sum())
                errors[k][1]+=float(sq[mask].sum())
            pred=x[i]>t
            few=(high[i]<=3)&m[i]
            sums+=[pred.sum(),(pred&m[i]).sum(),(pred&~m[i]).sum(),few.sum(),(pred&few).sum(),
                   (m[i]&~fire[i]).sum(),(pred&m[i]&~fire[i]).sum(),
                   (pred&~(maps["P"][i]>cuts["P"])).sum(),(~pred&(maps["P"][i]>cuts["P"])).sum()]
        diag.append(dict(category=c,method=name,errors=errors,threshold=t,**dict(zip(
            "area tp fp low_positive low_tp rejected_positive rejected_tp new_P cleared_P".split(),sums.tolist()))))
    return diag


def scalar(v):
    return float(v) if np.isfinite(v) else None


def export(c,out,ids):
    idx={v:i for i,v in enumerate(ids)}
    for k in ("objects","views","mechanism"):
        for row in out[k]:
            row["identity"]=idx[row["identity"]]
    for k in ("objects","views","near"):
        r.table(HERE/f"{c}-{k}.csv",out[k])
    lamp=[]
    for method in METHODS:
        for start in (0,1,4,7):
            z=[v for v in out["mechanism"] if v["method"]==method and v["lo"]==start]
            lamp.append(dict(method=method,lo=start,positive=sum(v["positive"] for v in z),
                             tp=sum(v["tp"] for v in z)))
    r.table(HERE/f"{c}-lamps.csv",lamp)
    del out["mechanism"],out["views"]
    for k,v in out["calls"].items():
        v.pop("hist")
    write(HERE/f"{c}-score.json",dict(population=out["population"],calls=out["calls"],
        metrics={k:{metric:dict(point=scalar(v[0]),missing=int(np.count_nonzero(~np.isfinite(v))))
                 for (name,metric),v in out["draws"].items() if name==k} for k in METHODS}))


def evaluate(h,c):
    a=h.a
    maps=checked(h,c)
    ids,m,y,fire,w=targets(h,c)
    a.ready=None
    high=h.high.pop(c).repeat(7,axis=2).repeat(7,axis=3)
    cuts=read(p.NORMAL/"calibration/thresholds.json")[c]
    out=e3_score.evaluate_class(c,maps,m,y,fire,cuts,w[1:],device="cuda",
            deadline=time.perf_counter()+43200-(time.monotonic()-a.start),
            ids=ids,high=high,ledger_dir=ROOT/c)
    r.archived_test_gates(c,out)
    reference={(z["method"],z["metric"]):float(z["point"]) for z in r.rows(r.FA/f"test-effects-{c}.csv")
               if z["method"] in r.OLD and z["metric"] in ("AP","pro30","pro05")
               and (z["method"]!="B40" or z["metric"]=="AP")}
    req(len(reference)==10,"BASELINE_REGRESSION","ten references")
    write(HERE/f"{c}-regression.json",{k+"-"+v:[x,float(out["draws"][k,v][0])] for (k,v),x in reference.items()})
    write(HERE/f"{c}-diagnostics.json",extra(c,maps,m,fire,cuts,high))
    write(ROOT/c/"hist.json",out["calls"])
    write(ROOT/c/"detail.json",out["mechanism"])
    np.savez(ROOT/c/"draws.npz",**{k+"_"+v:x for (k,v),x in out["draws"].items()})
    for k in METHODS:
        log=ROOT/c/(k+".jsonl.gz")
        check=e3_ledger.audit_log(log,k,w)
        rec=out["calls"][k]
        req(check["point_trigger"]==rec["point_trigger"] and check["resample_trigger"]==rec["resample_trigger"]
            and p.digest(log)==rec["ledger_sha256"],"INVARIANT","ledger")
    write(HERE/f"{c}-private-hashes.json",{k:p.digest(ROOT/c/k) for k in ("draws.npz","hist.json","detail.json")})
    export(c,out,ids)
    a.completed.append(c)
    a.note(event="evaluated",category=c)
    return out,w


def main():
    global LIVE
    req(LIVE is None,"CONFLICT","already running")
    head=reserve()
    a=Monitor()
    LIVE=a
    a.ready=None
    a.stats={}
    a.note(event="attempt",lease=head)
    th=threading.Thread(target=a.watch,daemon=True)
    th.start()
    err=None
    verdict="BLOCKED_IMPLEMENTATION"
    try:
        a.sample()
        h=Archive(a)
        h.design={c:read(p.NORMAL/"fit"/(c+".json")) for c in CL}
        errors=[]
        for i,c in enumerate(CL):
            t=time.monotonic()
            z=predict(h,c,i)
            errors.extend(z)
            r.table(HERE/(c+"-errors.csv"),z)
            a.note(event="prediction_time",category=c,seconds=time.monotonic()-t)
        write(HERE/"prediction-index.json",{c:a.predicted[c]["sha"] for c in CL})
        # Before any target I/O, verify the entire set, including filenames and order.
        for c in CL:
            item=a.predicted[c]
            p.verified_maps(ROOT/c,c,item["sha"],item["order"],item["inputs"])
        scored=[]
        weights=[]
        timing={}
        for c in CL:
            t=time.monotonic()
            out,w=evaluate(h,c)
            timing[c]=time.monotonic()-t
            scored.append(out)
            weights.append(w)
            a.sample()
            write(HERE/"score-time.json",timing)
        verdict,summary=p.summarize(scored,errors,weights)
        macro={}
        for key in scored[0]["draws"]:
            v=np.mean([s["draws"][key] for s in scored],axis=0)
            macro["/".join(key)]=r.ps.interval(v)
        write(HERE/"macro.json",macro)
        write(HERE/"summary.json",summary)
        a.sample()
    except BaseException as exc:
        with (ROOT/"failure.log").open("x") as f:
            traceback.print_exc(file=f)
        exc=a.failure or exc
        verdict=getattr(exc,"code","BLOCKED_IMPLEMENTATION")
        if isinstance(exc,TimeoutError): verdict="BLOCKED_RESOURCE"
        if isinstance(exc,FileNotFoundError): verdict="BLOCKED_ASSET"
        for code in ("BASELINE_REGRESSION","RESOURCE","ASSET","INVARIANT"):
            if "BLOCKED_"+code in str(exc): verdict="BLOCKED_"+code
        err=dict(kind=type(exc).__name__,where=traceback.extract_tb(exc.__traceback__)[-1].name)
    finally:
        a.done.set()
        th.join()
        write(HERE/"costs.json",[v for v in map(json.loads,(ROOT/"events.jsonl").read_text().splitlines())
              if v.get("event") in ("prediction_time","evaluated","first_category_first_view")])
        write(HERE/"access.json",a.inputs)
        write(HERE/"replay.json",a.replay)
        write(HERE/"receipt.json",dict(lease=head,attempts=1,utc=r.stamp(),resources=a.stats,
            first_error=err,verdict=verdict,exit=int(err is not None),predicted=list(a.predicted),
            completed=a.completed,not_scored=[c for c in CL if c not in a.completed],
            outputs={q.name:p.digest(q) for q in HERE.iterdir() if q.name!="receipt.json"}))
    print(verdict,err)
    return int(err is not None)


if __name__=="__main__":
    if sys.argv[1:]==["freeze"] and git("rev-parse","HEAD")==BASE and not CFG.exists():
        HERE.mkdir(exist_ok=False)
        write(CFG,configuration())
    elif sys.argv[1:]==["preflight"] and not PRE.exists():
        preflight()
    elif sys.argv[1:]==["once"]:
        sys.exit(main())
    else:
        raise SystemExit("refuse stage or duplicate")
