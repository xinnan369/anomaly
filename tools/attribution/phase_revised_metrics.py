"""E0-only ADEval probes and a strict 50-bin compatibility adapter."""
import hashlib
import importlib.metadata as metadata
import json
import math
import resource
import shutil
import time
import tempfile
from pathlib import Path
import warnings

import numpy as np

LIMITS = (.30, .05)


def independent_integral(pos, neg, limit):
    """Scalar segment integral; no division on zero-width or inactive segments."""
    p, n = (np.asarray(a, dtype=np.float64) for a in (pos, neg))
    if p.shape != n.shape or p.shape != (52,) or not np.isfinite([p, n]).all() or (p < 0).any() or (n < 0).any():
        raise ValueError("invalid 50-bin ADEval histogram")
    if not 0 < limit <= 1:
        raise ValueError("invalid FPR limit")
    P, N = math.fsum(p), math.fsum(n)
    if P == 0 or N == 0:
        return float("nan")
    x1, y1 = n[-1]/N, p[-1]/P
    areas = []
    for j in range(len(p)-2,0,-1):
        x0,y0=x1,y1
        x1,y1=(math.fsum(n[j:])/N, math.fsum(p[j:])/P)
        if x0 >= limit:
            break
        if x1 == x0:
            continue
        dx=min(x1,limit)-x0
        end=y0+(y1-y0)*dx/(x1-x0)
        areas.append(dx*(y0+end)/2)
    return math.fsum(areas)/limit


class MetricBlocked(ValueError):
    def __init__(self, message, receipt):
        super().__init__("BLOCKED_IMPLEMENTATION " + message)
        self.receipt = receipt


def tensor_info(x):
    if isinstance(x, np.ndarray):
        return ["cpu", "numpy."+str(x.dtype)]
    return [str(x.device), str(x.dtype)]


def probe_mixed():
    """Minimal v3 CPU reproduction, isolated from the revised CPU route."""
    import torch
    from adeval.iterative_cuda import EvalAccumulator
    acc = EvalAccumulator(0.,1.,0.,1.,nstrips=50)
    x = torch.ones((2,2), dtype=torch.float64, device="cpu") * .5
    y = torch.zeros_like(x, dtype=torch.uint8)
    try:
        acc.add_anomap(x,y)
    except RuntimeError as exc:
        import traceback
        for frame, _ in traceback.walk_tb(exc.__traceback__):
            if frame.f_code.co_name == "accum":
                return dict(reason=str(exc), operation=traceback.extract_tb(exc.__traceback__)[-1].line,
                            score=tensor_info(x), mask=tensor_info(y),
                            buffer=tensor_info(acc._pixel_acc.pos_stat),
                            locals={k:tensor_info(t) for k,t in frame.f_locals.items()
                                    if isinstance(t,torch.Tensor)})
        raise
    return {"reason":"no failure"}


def cut_probe(full):
    f,y,_ = full._pixel_acc.weighted_roc()
    ix = np.flatnonzero(f <= .30)
    if not len(ix) or not ix[0]:
        return {"straddles":False}
    i = ix[0]
    x0,x1,y0,y1 = map(float,(f[i],f[i-1],y[i],y[i-1]))
    den = y0 + .5*(y1-y0)
    return dict(straddles=True, left=[x0,y0], right=[x1,y1], width=x1-x0,
                interpolation=(.30-x0)/(x1-x0), rect_denominator=den,
                rect_ratio=y0/den if den else None)


def region_histograms_bound(maps, masks, device, receipt=None):
    """Use the library's NumPy CPU or native CUDA accumulator explicitly."""
    from .phase_evaluation import region_integral
    if device not in ("cpu","cuda","cuda:0"):
        raise ValueError("BLOCKED_IMPLEMENTATION unsupported or implicit ADEval device")
    if maps.dtype != np.float32 or masks.dtype != bool or maps.shape != masks.shape:
        raise ValueError("BLOCKED_IMPLEMENTATION ADEval expects frozen Float32 scores and bool masks")
    import torch
    cpu = device=="cpu"
    if cpu:
        from adeval.iterative import EvalAccumulator
    else:
        from adeval.iterative_cuda import EvalAccumulator
    report = {} if receipt is None else receipt
    report.update(device=device, backend=EvalAccumulator.__module__, score_dtype=str(maps.dtype),
                  boxes=50, torch=str(torch.__version__), adeval=metadata.version("adeval"))
    lo, hi = float(maps.min())-1e-9, float(maps.max())+1e-9
    acc = EvalAccumulator(0.,1.,lo,hi,nstrips=50)
    full = EvalAccumulator(0.,1.,lo,hi,nstrips=50)
    p,n=[],[]
    for a,b in zip(maps,masks,strict=True):
        acc.reset()
        if cpu:
            x,y = a.astype(np.float64), b.astype(np.uint8)
        else:
            x = torch.tensor(a,device=device,dtype=torch.float32)
            y = torch.tensor(b,device=device,dtype=torch.uint8)
        report.update(dtype=tensor_info(x)[1], mask_dtype=tensor_info(y)[1])
        if receipt is not None and "temporaries" not in report:
            # Observe the library's own temporaries without replacing its functions.
            import sys
            temps=report["temporaries"]={}
            def observe(frame,event,value):
                if (event=="return" and frame.f_code.co_name in ("accum","add_anomap")
                        and frame.f_globals.get("__name__","").startswith("adeval.")):
                    for k,t in frame.f_locals.items():
                        if isinstance(t,(np.ndarray,torch.Tensor)):
                            temps[frame.f_code.co_name+"."+k]=tensor_info(t)
            previous=sys.getprofile()
            try:
                sys.setprofile(observe)
                acc.add_anomap_batch(x,y)
            finally:
                sys.setprofile(previous)
        else:
            acc.add_anomap_batch(x,y)
        for target,key in ((p,"weighted_pos_stat"),(n,"weighted_neg_stat")):
            hist=getattr(acc._pixel_acc,key)
            dest=getattr(full._pixel_acc,key)
            report[key]=[tensor_info(hist),tensor_info(dest)]
            if tensor_info(hist)!=tensor_info(dest) or tensor_info(hist)[0]!=tensor_info(x)[0]:
                raise ValueError("mixed histogram devices")
            target.append(hist.copy() if cpu else hist.detach().cpu().numpy().copy())
            dest += hist
    p,n=np.stack(p),np.stack(n)
    if receipt is not None:
        report.update(positive=p.tolist(),negative=n.tolist(),cut=cut_probe(full),
                      upper=hi,upper_float32=float(np.float32(hi)),maximum=float(maps.max()),
                      maxima=int((maps==maps.max()).sum()),maxima_positive=int(masks[maps==maps.max()].sum()))
    sp,sn=p.sum(0),n.sum(0)
    if receipt is not None:
        report["stage"]="official_30"
    raw=float(full._aupro())
    report["official_30_finite"]=math.isfinite(raw)
    report["official_30"]=raw if math.isfinite(raw) else str(raw)
    report["stage"]="independent_integrals"
    for limit in LIMITS:
        ref=independent_integral(sp,sn,limit)
        actual=float(region_integral(sp,sn,limit))
        report[str(limit)]={"reference":ref if math.isfinite(ref) else None,
                            "actual":actual if math.isfinite(actual) else None,
                            "defined":math.isfinite(ref),
                            "zero":bool(ref==0),
                            "abs_difference":abs(ref-actual) if math.isfinite(ref) and math.isfinite(actual) else None}
        if math.isfinite(ref) != math.isfinite(actual) or (math.isfinite(ref) and abs(ref-actual)>1e-10):
            raise MetricBlocked("independent histogram integral mismatch",report)
    report["stage"]="official_parity"
    ref=report[str(.3)]["reference"]
    report["official_30_abs_difference"]=abs(ref-raw) if ref is not None and math.isfinite(raw) else None
    if ref is None or not math.isfinite(raw) or abs(ref-raw)>1e-10:
        raise MetricBlocked("official ADEval curve integral mismatch",report)
    return p,n,raw


def fixtures():
    """Byte-identical input generation to archived audit_e0.py."""
    for side in (16,224):
        x=np.arange(2*12*side*side,dtype=np.float32).reshape(2,12,side,side)
        x /= np.float32(x.size)
        m=np.zeros_like(x,dtype=bool)
        m[1,4,3:9,2:7]=True
        for name,z in (("ramp",x),("strong",x+np.float32(.35)*m)):
            yield side,name,z,m


def diagnose(rec):
    """Geometric diagnostic only. Never override an official value or gate."""
    if "positive" not in rec:
        return dict(status="NOT_RUN",reason="no object histograms")
    from .phase_evidence import integral
    from .p2_metrics import integrate_histograms
    ans=dict(status="FAIL")
    try:
        p,n=(np.sum(rec[k],axis=0) for k in ("positive","negative"))
        for t in LIMITS:
            u=integral(rec["positive"],rec["negative"],t)
            v=float(integrate_histograms(p,n,t))
            ans[str(t)]=dict(geometric=u,historical=v,abs_difference=abs(u-v))
            if not (math.isfinite(v) and abs(u-v)<=1e-10):
                return ans
        ans["status"]="PASS"
    except ValueError as exc:
        ans["reason"]=str(exc)
    return ans


def matrix():
    import platform
    start=time.monotonic()
    free=shutil.disk_usage(".").free
    versions={"python":platform.python_version(),"numpy":np.__version__}
    try:
        import adeval
        import torch
        torch.set_num_threads(1)
        versions.update(adeval=metadata.version("adeval"),torch=str(torch.__version__),
                        cuda=torch.version.cuda,scipy=metadata.version("scipy"))
        # Frozen historical runtime; a different build is not a compatibility pass.
        pinned=(versions["adeval"]=="1.1.0" and versions["torch"].split("+")[0]=="2.2.2"
                and versions["numpy"]=="1.26.4" and versions["scipy"]=="1.13.0"
                and versions["python"]=="3.11.11")
        missing=None
    except (ImportError,metadata.PackageNotFoundError) as exc:
        missing=type(exc).__name__+": "+str(exc)
        pinned=False
    mixed = None
    if pinned and torch.cuda.is_available():
        mixed = probe_mixed()
        import inspect
        from adeval import iterative, iterative_cuda
        modules = {inspect.getmodule(obj) for mod in (iterative,iterative_cuda)
                   for obj in (mod.EvalAccumulator,mod._AccumulateStatCurve,
                               mod.EvalAccumulator._aupro.__globals__["_trapezoid_intep"])}
        versions["sources"] = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                               for m in modules}
    rows=[]
    peak_synthetic_output_bytes=0
    for side,name,x,m in fixtures():
        dig=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
        for device in ("cpu","cuda"):
            row=dict(side=side,fixture=name,device=device,x_hash=dig(x),m_hash=dig(m),boxes=50)
            rows.append(row)
            if missing or (device=="cuda" and not torch.cuda.is_available()):
                row.update(candidate={"status":"NOT_RUN","reason":"backend unavailable"},original={"status":"UNAVAILABLE","reason":missing or "CUDA unavailable"},
                           revision={"status":"UNAVAILABLE","reason":missing or "CUDA unavailable"})
                continue
            paths=("original","revision")
            for path in paths:
                rec={ "dtype":"torch.float32" } if path=="original" else {}
                row[path]=rec
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    try:
                        if path=="original":
                            from .p2_metrics import region_histograms
                            from adeval.iterative_cuda import EvalAccumulator
                            # Preserve the raw legacy result even if original raises on parity.
                            acc=EvalAccumulator(0.,1.,float(x.min())-1e-9,float(x.max())+1e-9,nstrips=50)
                            for a,b in zip(x,m,strict=True):
                                acc.add_anomap_batch(torch.as_tensor(a,device=device),
                                                     torch.as_tensor(b,device=device,dtype=torch.uint8))
                            raw=float(acc._aupro())
                            rec.update(official_30=raw if math.isfinite(raw) else str(raw),
                                       official_30_finite=math.isfinite(raw))
                            region_histograms(x,m,device)
                        else:
                            rec["stage"]="accumulator"
                            region_histograms_bound(x,m,device,rec)
                            rec["stage"]="seal"
                            from .phase_evaluation import METHODS,evaluate_class
                            # Copy and freeze exactly the scored predictions before the
                            # label receiver is handed masks. No fallback is injected.
                            with tempfile.TemporaryDirectory(prefix="task019-virtual-metric-") as td:
                                p=Path(td)/"synthetic-prediction.npy"
                                np.save(p,x,allow_pickle=False)
                                seal=hashlib.sha256(p.read_bytes()).hexdigest()
                                frozen=np.load(p,mmap_mode="r",allow_pickle=False)
                                peak_synthetic_output_bytes=max(peak_synthetic_output_bytes,p.stat().st_size)
                                rec.update(stage="evaluate_class",prediction_seal=seal)
                                out=evaluate_class("Bird",dict.fromkeys(METHODS,frozen),m,
                                                   np.array([0,1]),np.array([False,True]),
                                                   dict.fromkeys(METHODS,.5),np.array([[1,1]]),
                                                   device=device)
                                frozen._mmap.close()
                                if seal!=hashlib.sha256(p.read_bytes()).hexdigest():
                                    raise MetricBlocked("synthetic prediction seal changed",rec)
                                rec.update(stage="complete",summary={method:{
                                    key:out["draws"][method,key].tolist() for key in ("AP","pro30","pro05")
                                } for method in METHODS},population=out["population"],prediction_seal=seal,seal_after=hashlib.sha256(p.read_bytes()).hexdigest(),
                                           draws={str(t):out["draws"]["A",k].tolist()
                                                  for t,k in zip(LIMITS,("pro30","pro05"))},draw_count=len(out["draws"]["A","pro30"]))
                        rec["status"]="PASS" if pinned else "UNVERIFIED_VERSION"
                    except Exception as exc:
                        rec.update(status="FAIL",exception=type(exc).__name__,reason=str(exc))
                rec["warnings"]=[str(w.message) for w in recorded]
            row["candidate"]=diagnose(row["revision"])
    peak_cuda=int(torch.cuda.max_memory_allocated()) if missing is None and torch.cuda.is_available() else None
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    remaining=shutil.disk_usage(".").free
    st={r["revision"]["status"] for r in rows}
    status=("BLOCKED_RESOURCE" if min(free,remaining)<30*2**30 or peak_synthetic_output_bytes>20*2**30 or max(rss,peak_cuda or 0)>8*2**30 or time.monotonic()-start>4*3600
            else "BLOCKED_IMPLEMENTATION" if "FAIL" in st
            else "E0_SYNTHETIC_PASS" if st=={"PASS"} else "BLOCKED_ASSET")
    return dict(cases=rows,v3_cpu_probe=mixed,versions=versions,status=status,release_authorized=False,
                elapsed_seconds=time.monotonic()-start,rss_bytes=rss,
                peak_cuda_allocated_bytes=peak_cuda,free_before=free,free_after=remaining,
                peak_synthetic_output_bytes=peak_synthetic_output_bytes)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",action="store_true",required=True)
    parser.parse_args()
    report=matrix()
    public_json=json.dumps(report,indent=2,allow_nan=False)
    report["output_bytes"]=len(public_json.encode())+len(',\n  "output_bytes": 0')
    while True:
        public_json=json.dumps(report,indent=2,allow_nan=False)
        measured=len(public_json.encode())+1
        if measured==report["output_bytes"]:
            break
        report["output_bytes"]=measured
    print(public_json)
    raise SystemExit(0 if report["status"]=="E0_SYNTHETIC_PASS" else 1)
