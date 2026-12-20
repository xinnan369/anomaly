"""TASK-019 offline stage runner. Inputs are sealed score/target archives only."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from scipy import ndimage
from . import phase_math as pm
from . import phase_stats as ps

PARENT = "131fcf3ef11bfa496f952c6f71b05823675a2643"
BRANCH = "research/task-019-complementary-phases"
ART = Path("results/complementary_phases")
HIST = Path("results/multi_illumination_residual")
FA = Path("results/fixed_area_localization")
FOLDS = Path("results/mechanism_audit/frozen-splits.json")
ASSESS = Path("results/conditional_tail/assets.json")
OLD = ["A", "B", "P", "B40"]
NEW = ["C20", "R20", "D20", "H20", "V20", "Cflip"]
NATIVE_KEYS = ["M0", "M1", "M2", "M3", "M4", "M5", "G"]
STAGES = ["fit", "calibration", "development", "test"]
HOURS = dict(zip(STAGES, (4, 2, 2, 12)))
NORM_N = {"fit": 18, "calibration": 6}
CLASSES = "Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split()
GIB = 1 << 30

class Block(RuntimeError):
    def __init__(self, code, detail):
        self.code = "BLOCKED_" + code
        self.detail = detail
        super().__init__(self.code + ": " + detail)

def req(ok, code, note):
    if not ok:
        raise Block(code, note)

def stamp():
    return datetime.now(timezone.utc).isoformat()

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def write(p, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(p)

def rows(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def table(p, data):
    if not data:
        return
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)

def digest(p, text=False):
    if text:
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()

def git(*args):
    return subprocess.check_output(("git", *args), text=True).strip()

def rss():
    try:
        import resource
        s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return s if sys.platform == "darwin" else s * 1024
    except ImportError:
        raise Block("RESOURCE", "Peak RSS requires the existing Linux/WSL executor") from None

def paths():
    return sorted({Path("instructions/TASK-019.md"), FOLDS,
                   HIST / "assignments.csv", HIST / "thresholds.json",
                   FA / "calibration-budget.csv", FA / "development-area.csv",
                   Path("results/core_validation/ap-percent.csv"), ASSESS,
                   *[HIST / (t + "-seal.json") for t in STAGES],
                   *[HIST / (t + "-binding.csv") for t in STAGES],
                   *[HIST / (c + "-design.json") for c in CLASSES],
                   *Path("tools/attribution").glob("phase_*.py"),
                   *Path("tests/attribution").glob("test_phase_*.py")})

def frozen():
    return dict(parent=PARENT, seed=420190, stages=STAGES, hours=HOURS,
                rss_gib=8, free_gib=30, output_gib=20, nominal_budget=20,
                classes=CLASSES, view_order=list(range(12)),
                bindings={p.as_posix(): digest(p, True) for p in paths() if p.is_file()})

def gate(stage, root, virtual=False):
    if virtual:
        cfg = read(root / "virtual-config.json")
        expect = cfg["bindings"]
        for name, hash_ in expect.items():
            req(digest(root / name, True) == hash_, "ASSET", "virtual config input changed")
        anchor = cfg["head"]
    else:
        req(git("branch", "--show-current") == BRANCH and not git("status", "--porcelain"),
            "CONFLICT", "wrong branch or dirty worktree")
        cfgp = ART / "freeze.json"
        cfg = read(cfgp)
        req(cfg == frozen(), "ASSET", "configuration or bound file changed")
        k = STAGES.index(stage)
        anchor = git("rev-parse", f"HEAD~{k}")
        req(git("merge-base", PARENT, anchor) == PARENT, "CONFLICT", "unexpected stage ancestry")
        e0 = read(ART / "e0.json")
        req(e0["status"] == "PASS" and e0["config"] == digest(cfgp, True), "ASSET", "E0 not passed")
    k = STAGES.index(stage)
    ar = root if virtual else ART
    for j, s in enumerate(STAGES[:k]):
        p = ar / (s + "-seal.json")
        req(p.is_file(), "ASSET", "missing predecessor seal: " + s)
        prior = read(p)
        req(prior["verdict"] == "PASS" and prior["anchor"] == anchor
            and prior["stage"] == s and prior["virtual"] == virtual
            and prior["config"] == cfg["bindings"], "ASSET", "predecessor seal invalid: " + s)
        if not virtual:
            req(prior["head"] == git("rev-parse", f"HEAD~{k-j}"),
                "CONFLICT", "predecessor head mismatch: " + s)
        for n, d in prior["outputs"].items():
            req(digest(ar / n, True) == d, "ASSET", "predecessor output changed: " + n)
    return cfg, anchor

class Audit:
    def __init__(self, stage, path, virtual, e0_seconds=0):
        self.stage, self.path, self.virtual = stage, path, virtual
        self.t = time.monotonic()
        self.pre = e0_seconds
        self.inputs = []
        self.categories = []
        self.replay = []
        self.rebound = set()

    def probe(self):
        elapsed = time.monotonic() - self.t + self.pre
        used = sum(p.stat().st_size for p in self.path.parent.rglob("*") if p.is_file())
        mem = rss()
        free = shutil.disk_usage(self.path).free
        req(elapsed <= HOURS[self.stage] * 3600 and mem <= 8 * GIB,
            "RESOURCE", "time or RSS cap")
        req(used <= 20 * GIB and (self.virtual or free >= 30 * GIB),
            "RESOURCE", "capacity or free-space floor")
        return dict(seconds=elapsed, output_bytes=used, peak_rss=mem, free_bytes=free, accelerator_allocated=0)

    def note(self, **record):
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(utc=stamp(), **record), sort_keys=True) + "\n")

    def verify(self, path, rec, role, category, *, prediction=None):
        req(path.is_file(), "ASSET", "missing " + role + ": " + path.name)
        req(self.stage == "test" or role != "target", "INVARIANT", "private target before test")
        req(role != "target" or (prediction and prediction.is_file()), "INVARIANT", "target before prediction seal")
        item = dict(stage=self.stage, role=role, category=category, name=path.name)
        self.note(event="open_for_digest", **item)
        n = path.stat().st_size
        wants = rec.get("bytes", rec.get("size"))
        h = digest(path)
        req(n == wants and h == rec["sha256"], "ASSET", "bytes or digest mismatch: " + path.name)
        self.inputs.append(dict(**item, bytes=n, sha256=h))
        return path

def selected_maps(arrays, cuts, j):
    return {method: np.stack([
        pm.score({(l, p): arrays[pm.PHASES.index(p)][i, l-1] for l, p in select}, select)
        for i in range(arrays[0].shape[0])
    ]) for method, select in cuts.items()}

def aligned(arrays):
    n = arrays[0].shape[0]
    out = np.empty((n, 10, 4, 63, 63), dtype=np.float64)
    for p, z in enumerate(arrays):
        for i, row in enumerate(z):
            for l, x in enumerate(row):
                out[i, l, p] = pm.align(x, pm.PHASES[p])
    return out

def temporary_readout(flat):
    """Virtual fixture only; real stages call the frozen parent reader."""
    a = np.asarray(flat, dtype=np.float32)
    n = round(a.shape[-1] ** .5)
    u = np.clip((np.arange(224) + .5) * n / 224 - .5, 0, n - 1)
    i = u.astype(int)
    j = np.minimum(i + 1, n - 1)
    w = (u - i).astype("f")
    a = a.reshape(*a.shape[:-1], n, n)
    a = (1-w) * a[..., i] + w * a[..., j]
    return (1-w[:, None]) * a[..., i, :] + w[:, None] * a[..., j, :]

def readout(x, virtual):
    if virtual and os.environ.get("TASK019_VIRTUAL_PARENT_KERNEL") != "1":
        return temporary_readout(x)
    from . import miispr_math as mm
    return mm.pixels(x)

def transfer(a, b):
    idx = np.lexsort((a.ravel(), b.ravel()))
    out = np.empty(a.size, a.dtype)
    out[idx] = np.sort(a, axis=None)
    return out.reshape(a.shape)

def threshold(a, k):
    n = a.size
    req(0 <= k <= n and np.isfinite(a).all(), "INVARIANT", "invalid strict budget")
    j = n - k - 1
    z = np.partition(a.ravel(), j)[j] if j >= 0 else np.nextafter(a.min(), a.dtype.type(-np.inf))
    req(np.isfinite(z) and (a > z).sum() <= k, "INVARIANT", "strict ties broken")
    return float(z)

def fits(c, ci, j, z, virtual):
    aa = aligned(z)
    return {family: pm.design(aa, ci, j, family) for family in ("C", "H", "V")}

class Archive:
    def __init__(self, stage, normal, targets, audit):
        self.stage, self.normal, self.targets, self.audit = stage, normal, targets, audit
        self.seal = read(HIST / (stage + "-seal.json"))
        req(self.seal["stage"] == stage and self.seal["status"] == ("STOP_MIISPR_AP" if stage == "test" else "PASS"), "ASSET", "historical stage not PASS")
        for name, d in self.seal["outputs"].items():
            req(digest(HIST / name, True) == d, "ASSET", "historical seal output changed: " + name)
        self.bind = rows(HIST / (stage + "-binding.csv"))
        self.folds = read(FOLDS)["folds"]
        self.bank = {c: read(HIST / (c + "-design.json")) for c in CLASSES}
        self.assign = rows(HIST / "assignments.csv")

    def p(self, name, role, c):
        req(name in self.seal["external"], "ASSET", "unregistered file: " + name)
        return self.audit.verify(self.normal / self.seal["attempt"] / name,
                                 self.seal["external"][name], role, c)

    def ids(self, c):
        r = self.folds[c]
        flat = r["fit"] + r["calibration"] + r["development"]
        req(len(flat) == len(set(flat)), "ASSET", "non-disjoint normal split")
        if self.stage == "test":
            return None
        out = r[self.stage]
        h = hashlib.sha256("\n".join(out).encode()).hexdigest()
        rr = [x for x in self.bind if x["category"] == c]
        req([(int(x["view"]), int(x["n"]), x["ids"]) for x in rr] ==
            [(j, len(out), h) for j in range(12)], "ASSET", "role or identity order binding")
        return out

    def lights(self, c, j, n):
        hws = ((32,32),(32,31),(31,32),(31,31))
        with np.load(self.p(f"{c}-{j}-lights.npz", "lights", c), allow_pickle=False) as f:
            req(f.files == list("01234"), "ASSET", "phase ordering")
            a = [f[k] for k in "0123"]  # Phase 4 is neither inflated nor provided to inference.
        req(all(x.shape == (n,10,*hw) and x.dtype == np.float32 and np.isfinite(x).all()
                for hw,x in zip(hws,a)), "ASSET", "bad phase shape, dtype or finite check")
        return a

    def native(self, c, n):
        with np.load(self.p(c + "-native.npz", "native", c), allow_pickle=False) as f:
            req(f.files == NATIVE_KEYS, "ASSET", "native ordering")
            o = {k:f[k] for k in ("M0","M2")}
        req(o["M0"].shape == (n,12,1024) and o["M2"].shape == (n,12,3969)
            and all(z.dtype == np.float32 and np.isfinite(z).all() for z in o.values()), "ASSET", "native shape/dtype")
        return o

    def test_size(self, c):
        r = [x for x in self.bind if x["category"] == c]
        req(len(r) == 12 and len({int(x["n"]) for x in r}) == 1,
            "ASSET", "test declaration missing")
        return int(r[0]["n"])

    def target(self, c, sealed):
        needed = c + "-targets.npz"
        p = self.audit.verify(self.targets / needed, read(ASSESS)[needed],
                              "target", c, prediction=sealed)
        with np.load(p, allow_pickle=False) as f:
            ids, masks, labels, metadata = f["objects"].tolist(), f["masks"], f["labels"], f["metadata"]
        h = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        req(not set(ids).intersection(sum(self.folds[c].values(), []))
            and len(ids)==len(set(ids)) and
            all(x["ids"]==h for x in self.bind if x["category"]==c), "ASSET", "test identity binding")
        return ids, masks, labels, metadata

    def weights(self, c):
        return np.load(self.p(c + "-weights.npy", "resampling", c), allow_pickle=False)

def phase_replay(c, ci, j, z, native, hist, virtual):
    if virtual:
        a = z[0].mean(1, dtype=np.float32)
        b = ((aligned(z)[:, :, 0].sum(1) + aligned(z)[:, :3, 1].sum(1)
             + aligned(z)[:, 3:6, 2].sum(1) + aligned(z)[:, 6:, 3].sum(1))/20).astype("f")
        return a.reshape(len(a), -1), b.reshape(len(a),-1), aligned(z).mean(axis=(1,2)).astype("f").reshape(len(a),-1), 0.
    from . import miispr_math as mm
    from .fixed_area_math import replay
    a = native["M0"][:, j].reshape(-1,32,32)
    d = hist.bank[c][j]["design"]
    if hist.stage == "fit":
        actual = mm.design(z[0], ci, j)
        req(all(d[k]==actual[k] for k in ("random","winner","rotation","candidates"))
            and np.allclose(d["loss"], actual["loss"],rtol=0,atol=1e-12),"BASELINE_REGRESSION","013 fit design changed")
    for key, groups in zip(("M234","M5"),mm.validate(d)[:2]):
        locked = [r for r in hist.assign if r["category"]==c and int(r["view_index"])==j and r["method"]==key]
        req([r["phase"] for r in locked]==list("hvd") and
            all(np.array_equal(np.array(r["lamps"].split(),int)-1,g) for r,g in zip(locked,groups)),
            "ASSET","historical assignment mismatch")
    b, _, _, b40 = replay(z[0], a, z[1:], d)
    dist = max(float(abs(z[0].mean(1)-a).max()),
               float(abs(b.reshape(len(a),-1)-native["M2"][:,j]).max()))
    req(dist <= 2e-6,"BASELINE_REGRESSION", "historical native A/B mismatch")
    return a.reshape(len(a),-1), b.reshape(len(a),-1), b40.reshape(len(a),-1), dist

def category(c, ci, n, hist, virtual, virtual_payload, design, audit, fit):
    maps = {}
    errors = []
    native = None if virtual else hist.native(c,n)
    locked, made = {}, []
    if not fit:
        locked = {int(k):v for k,v in design[c].items()}
    b_native, a_native = [], []
    for j in range(12):
        audit.probe()
        if virtual:
            z = virtual_payload(c,j,n)
        else:
            z = hist.lights(c,j,n)
        a,b,b40,d = phase_replay(c,ci,j,z,native,hist,virtual)
        if fit:
            make = fits(c,ci,j,z,virtual)
            assert len(make)==3
            locked[j] = make
            made.append(j)
        cuts = pm.selections(*(locked[j][f] for f in ("C","H","V")),ci,j)
        light = selected_maps(z,cuts,j)
        data = aligned(z)
        f40 = data.mean(axis=(1,2))
        mm40 = f40.astype("f").reshape(n,-1)
        nd = float(abs(f40.reshape(n,-1)-b40).max())
        px40 = readout(b40,virtual)
        pd = float(abs(readout(mm40,virtual)-px40).max())
        req(nd<=2e-6 and pd<=1e-5,"BASELINE_REGRESSION","F40 vs B40 readout")
        audit.replay.append(dict(category=c,view=j,A_B=d,F40_node=nd,F40_pixel=pd))
        diag = pm.errors(data,locked[j])
        if not fit:
            views = {"A":readout(a,virtual),"B":readout(b,virtual),"B40":px40}
            for k,m in light.items():
                views[k]=readout(m.reshape(n,-1),virtual)
            errors.append(dict(view=j, **{k:v for k,v in diag.items()},
                               M_C=((views["C20"].astype(float)-px40)**2).mean((1,2)),
                               M_B=((views["B"].astype(float)-px40)**2).mean((1,2))))
            for k,m in views.items():
                if k not in maps:
                    maps[k] = np.empty((n,12,224,224),dtype=np.float32)
                maps[k][:,j] = m
            a_native.append(a); b_native.append(b)
        else:
            errors.append(dict(view=j, **diag))
        if ci==j==0 and not virtual:
            dt=time.monotonic()-audit.t+audit.pre
            audit.note(event="first_category_first_view", seconds=dt,
                       rough_upper_seconds=audit.pre+(dt-audit.pre)*120)
            req(audit.pre+(dt-audit.pre)*120<=HOURS[audit.stage]*3600,
                "RESOURCE","first-view conservative elapsed estimate exceeds cap")
    if not fit:
        maps["P"]=np.stack([transfer(x,y) for x,y in zip(maps["A"],maps["B"])])
    return maps, errors, locked, a_native, b_native

def dev_counts(c, ids, maps, cuts):
    area, views = [], []
    for k,x in maps.items():
        t = cuts["Bcal"] if k=="B" else cuts[k]
        for i,u in enumerate(ids):
            parts=[]
            for j,b in enumerate(x[i]>t):
                lbl,n = ndimage.label(b,np.ones((3,3),dtype=bool))
                edge = b[0].sum()+b[-1].sum()+b[1:-1,0].sum()+b[1:-1,-1].sum()
                v = dict(category=c,identity=u,method=k,view=j,K=int(b.sum()),domains=int(n),
                         maximum=int(np.bincount(lbl.ravel())[1:].max(initial=0)),edge=int(edge))
                views.append(v); parts.append(v)
            area.append(dict(category=c,identity=u,method=k,K=sum(v["K"] for v in parts),
                             denominator=int(x[i].size),domains=sum(v["domains"] for v in parts),
                             views=sum(v["K"]>0 for v in parts),edge=sum(v["edge"] for v in parts),
                             maximum=max(v["maximum"] for v in parts),threshold=t))
    return area,views

def calibration_from(c, ids, maps, a, b, virtual):
    n=len(ids)
    q=dict(A=np.quantile(np.stack(a,1).reshape(n,-1),.99,axis=1,method="higher"),
           B=np.quantile(np.stack(b,1).reshape(n,-1),.99,axis=1,method="higher"))
    cut={k:float(z.max()) for k,z in q.items()}
    k=int((maps["A"]>cut["A"]).sum())
    for m in ["B40",*NEW]:
        cut[m]=threshold(maps[m],k)
    cut["P"]=cut["A"]
    cut["Bcal"]=threshold(maps["B"],k)
    if not virtual:
        old={x["category"]:x for x in rows(FA/"calibration-budget.csv")}[c]
        ht=read(HIST/"thresholds.json")[c]
        for m,g in (("A","M0"),("B","M2")):
            req(cut[m] == float(old[m]) == ht[g]["patch"] and
                [u for u,v in zip(ids,q[m]) if v==cut[m]]==ht[g]["sources"],
                "BASELINE_REGRESSION","historical threshold source mismatch")
        req(k==int(old["K"]) and cut["Bcal"]==float(old["Bcal"]),
            "BASELINE_REGRESSION","historical Bcal or budget changed")
    return cut,dict(category=c,budget=k,**{f"{m}_realized":int((maps[m]>cut[m]).sum())
                for m in ["A","B","P","B40",*NEW]},Bcal_realized=int((maps["B"]>cut["Bcal"]).sum()))

def all_risk(objects, weights, virtual):
    by = {(c,m): [v for v in objects if v["category"]==c and v["method"]==m]
          for c in CLASSES for m in ("C20","P")}
    a = [np.array([[100*v["K"]/v["denominator"],100*(v["K"]>0)] for v in by[c,"C20"]]) for c in CLASSES]
    b = [np.array([[100*v["K"]/v["denominator"],100*(v["K"]>0)] for v in by[c,"P"]]) for c in CLASSES]
    p = [v for v in objects if v["method"]=="P"]
    vals=tuple(sum(v[k] for v in p) for k in ("K","domains","views"))+(sum(v["K"]>0 for v in p),)
    if not virtual:
        req(vals==(117830,1269,496,54),"BASELINE_REGRESSION","development P totals")
        old={(r["category"],r["identity"]):r for r in rows(FA/"development-area.csv") if r["method"]=="P"}
        req(len(old)==len(p)==59 and all(int(old[v["category"],v["identity"]]["K"])==v["K"] for v in p),
            "BASELINE_REGRESSION","development P object flags")
    hi=ps.paired_risk(a,b,weights)
    px,ob=ps.interval(hi[:,0]),ps.interval(hi[:,1])
    d={"domains_c":sum(v["domains"] for v in objects if v["method"]=="C20"),"domains_p":vals[1],
       "pixel":px,"object":ob,"P_totals":vals}
    return ps.development(d["domains_c"],d["domains_p"],px[2],ob[2]),d

def archived_test_gates(c, result):
    from .phase_evaluation import METHODS
    old = {(r["method"],r["metric"]):float(r["point"])
           for r in rows(FA/f"test-effects-{c}.csv") if r["method"] in OLD}
    for (method,metric),point in old.items():
        if metric=="AP" or (metric in ("pro30","pro05") and method != "B40"):
            req(abs(result["draws"][method,metric][0]-point)<=1e-7,
                "BASELINE_REGRESSION",f"historical score {c} {method} {metric}")
    base = Path("results/connected_reconstruction/recovery")
    ledger={r["identity"]:r for r in rows(base/f"test-area-{c}.csv") if r["method"]=="P"}
    p=[v for v in result["objects"] if v["method"]=="P"]
    req(len(ledger)==len(p) and all((int(ledger[v["identity"]]["K"]), int(ledger[v["identity"]]["TP"]))
                ==(v["area"],v["tp"]) for v in p),"BASELINE_REGRESSION","P test K/TP")
    earlier=[r for r in rows(base/"test-population.csv") if r["category"]==c][0]
    for k in ("normal","abnormal","views","positive","regions","tiny","fp","fn"):
        req(int(earlier[k])==result["population"][k],"BASELINE_REGRESSION", "historical population "+k)
    assert set(METHODS)==set((*OLD,*NEW))

def test_summarize(scored, error_rows, weights, virtual):
    methods=OLD+NEW
    ap={m:100*np.mean([s["draws"][m,"AP"] for s in scored],axis=0) for m in methods}
    by=lambda k:[np.asarray([r[k] for r in error_rows if r["category"]==c]).reshape(-1,12).mean(1)
                 for c in CLASSES]
    mr={k:ps._mean_weighted(by(k),weights) for k in ("E_C","E_R","E_H","E_V","M_C","M_B")}
    main=ps.main_intervals(ap,ec=mr["E_C"],er=mr["E_R"],ehv=(mr["E_H"]+mr["E_V"])/2,
                           mc=mr["M_C"],mb=mr["M_B"])
    p=[v for s in scored for v in s["objects"] if v["method"]=="P"]
    normal=[v for v in p if not v["label"]]
    ds=sum(v["domains"] for v in normal)
    if not virtual:
        req((len(p),sum(v["area"] for v in p),sum(v["tp"] for v in p),ds)==(699,5581054,69136,4433),
            "BASELINE_REGRESSION","test P aggregate")
    delta=lambda metric:100*np.mean([s["draws"]["C20",metric]-s["draws"]["P",metric] for s in scored],axis=0)
    pairs={metric:ps.interval(delta(metric)) for metric in
           ("normal_pixels","normal_objects","recall","tiny","pro30","pro05")}
    dc=sum(v["domains"] for s in scored for v in s["objects"] if v["method"]=="C20" and not v["label"])
    fpr=[]
    for s in scored:
        d={r["method"]:r["near_fpr"] for r in s["near"] if r["target"]==.5 and r["radius"]==7}
        fpr.append(None if None in (d["C20"],d["P"]) else d["C20"]-d["P"])
    guards=dict(domains_p=ds,domains_c=dc,pixel_hi=pairs["normal_pixels"][2],object_hi=pairs["normal_objects"][2],
                recall_lo=pairs["recall"][1],tiny_lo=pairs["tiny"][1],aupro30_lo=pairs["pro30"][1],
                aupro05_lo=pairs["pro05"][1],near_fpr_delta=None if None in fpr else 100*float(np.mean(fpr)))
    cls=[100*(s["draws"]["C20","AP"][0]-s["draws"]["B","AP"][0]) for s in scored]
    leave=[float(np.mean(cls[:i]+cls[i+1:])) for i in range(10)]
    verdict=ps.decide({k:v["adjusted"] for k,v in main.items()},sum(x>0 for x in cls),leave,guards)
    return verdict,dict(main=main,guards=guards,guard_intervals=pairs,class_c20_b=cls,
                        leave_one=leave,category_flag=ps.category_flag(main["CB"]["ordinary"][0],leave),
                        comparisons={m:ps.interval(ap["C20"]-ap[m]) for m in methods if m!="C20"})

def virtual_lights(c,j,n):
    # Synthetic separable field raises no false confidence about real performance.
    base=np.full((n,10,1,1),(j+1+CLASSES.index(c))/64, dtype="f")
    return [np.broadcast_to(base,(n,10,h,w)).copy() for h,w in ((32,32),(32,31),(31,32),(31,31))]

def virtual_targets(c,n):
    y=np.r_[0,np.ones(n-1,dtype=int)]
    m=np.zeros((n,12,224,224),dtype=bool)
    m[1:,:,110:115,109:114]=1
    return [f"{c}-{i}" for i in range(n)],m,y,np.zeros((n,12),bool)

def virtual_histograms(x, masks, *args, **kw):
    # Fixture backend with known deterministic histograms; never used in real E3.
    n=len(x)
    bins=50
    p=np.ones((n,bins),dtype=float); q=p.copy()
    from .phase_evaluation import region_integral
    return p,q,float(region_integral(p.sum(0),q.sum(0),.30))

def fire_hist(c,ids,labels):
    results=rows(Path("results/decoupled_endpoints/objects.csv"))
    old=[r for r in results if r["category"]==c]
    req([r["identity"] for r in old]==ids and
        all(int(r["label"])==v for r,v in zip(old,labels)), "BASELINE_REGRESSION", "R0 identity binding")
    return np.array([int(r["trigger"]) for r in old],dtype=bool)

def run(stage, normal, targets, root, virtual=False, virtual_payload=virtual_lights):
    stage_i=STAGES.index(stage)
    ar=root if virtual else ART
    if virtual:
        req(root.name.startswith("virtual-"),"ASSET","virtual output directory must start virtual-")
    else:
        root=root.resolve()
        repo=Path.cwd().resolve()
        req(not root.is_relative_to(repo) and not repo.is_relative_to(root),
            "ASSET","real output must be isolated outside checkout")
    cfg,anchor=gate(stage,root,virtual)
    root.mkdir(parents=True,exist_ok=True)
    sdir=root/stage
    try:
        sdir.mkdir()
    except FileExistsError:
        raise Block("CONFLICT","existing stage attempt; never overwrite") from None
    h=anchor if virtual else git("rev-parse","HEAD")
    started=stamp()
    write(sdir/"attempt.json",dict(stage=stage,utc=started,head=h,anchor=anchor,virtual=virtual,
                                  config_digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()))
    aud=Audit(stage,sdir,virtual,0 if stage!="fit" or virtual else read(ART/"e0.json")["seconds"])
    o,v,err,test_blocks,pops,budgets=[],[],[],[],[],[]
    cuts={}; design={}; allw=[]
    try:
        aud.probe()
        if not virtual:
            req(normal.is_dir(),"ASSET","registered 013 score root not accessible")
            # Frozen FP32 historical pixel kernel: never approximate in real replay.
            try:
                import torch
            except ImportError:
                raise Block("ASSET","existing PyTorch CPU runtime not available") from None
            torch.set_num_threads(1)
        hst=None if virtual else Archive(stage,normal,targets,aud)
        if stage_i:
            design=read(ar/"fit-design.json")
        if stage_i>=2:
            cuts=read(ar/"calibration-thresholds.json")
        norms=[(2 if virtual else (NORM_N.get(stage) or len(hst.ids(c))))
               for c in CLASSES] if stage!="test" else []
        dw=ps.bootstrap_views(norms,draws=40 if virtual else 10000) if stage=="development" else []
        for ci,c in enumerate(CLASSES):
            aud.probe()
            n=(2 if virtual else (hst.test_size(c) if stage=="test" else norms[ci]))
            ids=([f"{c}-{i}" for i in range(n)] if virtual else hst.ids(c))
            maps, es, d, na, nb=category(c,ci,n,hst,virtual,virtual_payload,design,aud,stage=="fit")
            if stage=="fit":
                design[c]=d
            if stage=="calibration":
                cuts[c],bu=calibration_from(c,ids,maps,na,nb,virtual); budgets.append(bu)
            if stage=="development":
                a,b=dev_counts(c,ids,maps,cuts[c]);o.extend(a);v.extend(b)
                if not virtual:
                    req(np.array_equal(dw[ci][1:],hst.weights(c)),"ASSET","development historical bootstrap mismatch")
                allw.append(dw[ci])
            if stage=="test":
                from .phase_evaluation import evaluate_class
                class_dir=sdir/c; class_dir.mkdir()
                # Create durable predictions and attest each file before opening targets.
                predictions={}
                for k,z in maps.items():
                    p=class_dir/(k+".npy");np.save(p,z,allow_pickle=False)
                    predictions[p.name]=digest(p)
                sealed=class_dir/"prediction-seal.json"
                write(sealed,dict(predictions=predictions,head=h,created=stamp(),
                    selected={int(j):{m:[list(x) for x in cut] for m,cut in pm.selections(
                         *(design[c][str(j)][f] for f in ("C","H","V")),ci,j).items()} for j in range(12)}))
                del maps
                maps={p[:-4]:np.load(class_dir/p,mmap_mode="r",allow_pickle=False) for p in predictions}
                req(all(digest(class_dir/p)==d for p,d in predictions.items()), "INVARIANT","prediction hash changed")
                if virtual:
                    ids,m,y,_=virtual_targets(c,n); fire=np.ones(n,bool)
                    w=ps.bootstrap_views([n]*10,labels=[y]*10,draws=12)[ci][1:]
                else:
                    ids,m,y,_=hst.target(c,sealed); fire=fire_hist(c,ids,y)
                    w=hst.weights(c)
                    # Exact historical class RNG and stratification.
                    from .p2_metrics import bootstrap_weights
                    rng=np.random.default_rng(np.random.SeedSequence(420123).spawn(10)[ci])
                    req(np.array_equal(w,bootstrap_weights(y,rng,10000)),"ASSET","test historical bootstrap mismatch")
                sb=evaluate_class(c,maps,m,y,fire,cuts[c],w,ids=ids,
                                  region_histograms=virtual_histograms if virtual else None,
                                  deadline=aud.t+HOURS[stage]*3600)
                if not virtual:
                    archived_test_gates(c,sb)
                o.extend(sb["objects"]);v.extend(sb["views"]);pops.append(sb["population"])
                test_blocks.append({k:sb[k] for k in ("draws","near","objects")})
                allw.append(np.vstack((np.ones(n,dtype=int),w)))
                for p in maps.values():
                    p._mmap.close()
                maps={}
                # Keep digest ledger and the checked per-class tables, not dense arrays.
                # Failed scoring bypasses this removal, preserving the first failure evidence.
                for p in predictions:
                    (class_dir/p).unlink()
            for i in range(n):
                for e in es:
                    err.append(dict(category=c,index=i,view=e["view"],
                                **{k:float(a[i]) for k,a in e.items() if k!="view"}))
            aud.categories.append(c)
            aud.note(event="category_complete",category=c)
        prefix=stage+"-"
        outs={}
        def put(name, data):
            path=ar/(prefix+name)
            write(path,data) if name.endswith(".json") else table(path,data)
            if path.exists():
                outs[path.name]=digest(path,True)
        put("errors.csv",err);put("replay.csv",aud.replay)
        put("inputs.csv",aud.inputs);put("objects.csv",o);put("views.csv",v)
        verdict="PASS"
        if stage=="fit":
            put("design.json",design)
        elif stage=="calibration":
            req(virtual or sum(b["budget"] for b in budgets)==103456,
                "BASELINE_REGRESSION","historical calibration total")
            put("thresholds.json",cuts);put("budget.csv",budgets)
        elif stage=="development":
            verdict,res=all_risk(o,allw,virtual);put("risk.json",res)
        else:
            verdict,res=test_summarize(test_blocks,err,allw,virtual)
            put("population.csv",pops);put("near.csv",[r for sb in test_blocks for r in sb["near"]])
            put("decision.json",res)
        put("exit.json",dict(stage=stage,utc=stamp(),exit=0,verdict=verdict,completed=aud.categories))
        seal=dict(stage=stage,virtual=virtual,anchor=anchor,head=h,config=cfg["bindings"],
                  verdict=verdict,outputs=outs,resources=aud.probe())
        write(ar/(prefix+"seal.json"),seal)
        write(sdir/"exit.json",dict(stage=stage,exit=0,verdict=verdict,utc=stamp()))
        return verdict
    except Exception as e:
        m=re.search(r"BLOCKED_[A-Z_]+",str(e))
        code=m.group(0) if m else "BLOCKED_IMPLEMENTATION"
        details=str(e) if isinstance(e,Block) else type(e).__name__
        f=dict(exit=1,stage=stage,utc=stamp(),verdict=code,detail=details,
               completed=aud.categories, head=h, attempted_inputs=aud.inputs, virtual=virtual)
        write(sdir/"exit.json",f)
        if not virtual:
            write(ART/(stage+"-failure.json"),f)
        raise

def qualify_e0(output):
    import importlib.util
    t=time.monotonic()
    cfgp=ART/"freeze.json"
    req(read(cfgp)==frozen(), "ASSET", "E0 freeze mismatch")
    req(git("branch","--show-current")==BRANCH and not git("status","--porcelain"),
        "CONFLICT","E0 requires committed clean branch")
    head=git("rev-parse","HEAD")
    output=output.resolve()
    repo=Path.cwd().resolve()
    req(not output.is_relative_to(repo) and not repo.is_relative_to(output),
        "ASSET","E0 output must be isolated outside checkout")
    req(output.is_dir() and shutil.disk_usage(output).free>=30*GIB,
        "RESOURCE","E0 free-space floor")
    req(all(importlib.util.find_spec(k) is not None for k in ("torch","adeval")),
        "ASSET","existing historical readout/metric runtime not installed")
    rd=output/"e0"
    rd.mkdir(exist_ok=False)
    write(rd/"attempt.json",dict(utc=stamp(),head=head,stage="e0"))
    sink=rd/"tests.log"
    env=dict(os.environ,TASK019_VIRTUAL_PARENT_KERNEL="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             TMPDIR=str(rd))
    commands=[[sys.executable,"-B","-m","unittest","discover","-s","tests/attribution","-p","test_phase_" + m + ".py"]
              for m in ("stats","evaluation","pipeline")]
    commands.append([sys.executable,"-B","-c",
        "import runpy; m=runpy.run_path('tests/attribution/test_phase_math.py'); "
        "[(print(k),m[k]()) for k in sorted(m) if k.startswith('test_')]"])
    passed=False
    try:
        with sink.open("w",encoding="utf-8") as f:
            for args in commands:
                subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=HOURS["fit"]*3600-(time.monotonic()-t))
        req(shutil.disk_usage(output).free>=30*GIB,"RESOURCE","E0 final free-space floor")
        passed=True
    finally:
        exit_record=dict(status="PASS" if passed else "BLOCKED_IMPLEMENTATION",head=head,
               config=digest(cfgp,True),seconds=time.monotonic()-t,log_sha256=digest(sink),utc=stamp())
        write(rd/"exit.json",exit_record)
        write(ART/("e0.json" if passed else "e0-failure.json"),exit_record)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["freeze","e0",*STAGES])
    ap.add_argument("--score-root",type=Path)
    ap.add_argument("--target-root",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--virtual",action="store_true")
    a=ap.parse_args(argv)
    if a.stage=="freeze":
        req(not a.virtual,"ASSET","freeze real repository config only")
        write(ART/"freeze.json",frozen());return
    if a.stage=="e0":
        req(not a.virtual and a.output is not None,"ASSET","E0 needs an isolated output path")
        qualify_e0(a.output)
        return
    req(a.output is not None and (a.virtual or a.score_root is not None),
        "ASSET","logical score and isolated output roots required")
    req(a.stage!="test" or a.virtual or a.target_root is not None,"ASSET","logical test target root required")
    print(run(a.stage,a.score_root,a.target_root,a.output,a.virtual))

if __name__=="__main__":
    main()
