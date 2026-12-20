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
    if p.shape != n.shape or p.shape != (51,) or not np.isfinite([p, n]).all() or (p < 0).any() or (n < 0).any():
        raise ValueError("invalid 50-bin ADEval histogram")
    if not 0 < limit <= 1:
        raise ValueError("invalid FPR limit")
    P, N = math.fsum(p), math.fsum(n)
    if P == 0 or N == 0:
        return float("nan")
    x1, y1 = n[-1]/N, p[-1]/P
    areas = []
    for j in range(49,0,-1):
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


def region_histograms_bound(maps, masks, device, receipt=None):
    """The CUDA path keeps legacy Float32; CPU requests Float64 explicitly."""
    import torch
    from adeval.iterative_cuda import EvalAccumulator
    from .phase_evaluation import region_integral
    if device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("BLOCKED_IMPLEMENTATION unsupported or implicit ADEval device")
    if maps.dtype != np.float32 or masks.dtype != bool or maps.shape != masks.shape:
        raise ValueError("BLOCKED_IMPLEMENTATION ADEval expects frozen Float32 scores and bool masks")
    d = torch.device(device)
    report = {} if receipt is None else receipt
    dtype = torch.float64 if d.type == "cpu" else torch.float32
    report.update(device=device, dtype=str(dtype), score_dtype=str(maps.dtype), mask_dtype="torch.uint8",
                  boxes=50, torch=str(torch.__version__), adeval=metadata.version("adeval"))
    lo, hi = float(maps.min())-1e-9, float(maps.max())+1e-9
    acc = EvalAccumulator(0.,1.,lo,hi,nstrips=50)
    full = EvalAccumulator(0.,1.,lo,hi,nstrips=50)
    p,n=[],[]
    for a,b in zip(maps,masks,strict=True):
        acc.reset()
        x,y=(torch.as_tensor(a,device=d,dtype=dtype),torch.as_tensor(b,device=d,dtype=torch.uint8))
        acc.add_anomap_batch(x,y)
        for target,key in ((p,"weighted_pos_stat"),(n,"weighted_neg_stat")):
            hist=getattr(acc._pixel_acc,key)
            report[key+"_dtype"]=str(hist.dtype)
            target.append(hist.detach().cpu().numpy().copy())
            getattr(full._pixel_acc,key).add_(hist)
    p,n=np.stack(p),np.stack(n)
    if receipt is not None:
        report.update(positive=p.tolist(),negative=n.tolist())
    sp,sn=p.sum(0),n.sum(0)
    raw=float(full._aupro())
    report["official_30_finite"]=math.isfinite(raw)
    report["official_30"]=raw if math.isfinite(raw) else str(raw)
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
    rows=[]
    peak_synthetic_output_bytes=0
    for side,name,x,m in fixtures():
        dig=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
        for device in ("cpu","cuda"):
            row=dict(side=side,fixture=name,device=device,x_hash=dig(x),m_hash=dig(m),boxes=50)
            rows.append(row)
            if missing or (device=="cuda" and not torch.cuda.is_available()):
                row.update(original={"status":"UNAVAILABLE","reason":missing or "CUDA unavailable"},
                           revision={"status":"UNAVAILABLE","reason":missing or "CUDA unavailable"})
                continue
            paths=("original","revision")
            for path in paths:
                rec={"dtype":"torch.float32" if path=="original" or device=="cuda" else "torch.float64"}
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
                            region_histograms_bound(x,m,device,rec)
                            from .phase_evaluation import METHODS,evaluate_class
                            # Copy and freeze exactly the scored predictions before the
                            # label receiver is handed masks. No fallback is injected.
                            with tempfile.TemporaryDirectory(prefix="task019-virtual-metric-") as td:
                                p=Path(td)/"synthetic-prediction.npy"
                                np.save(p,x,allow_pickle=False)
                                seal=hashlib.sha256(p.read_bytes()).hexdigest()
                                frozen=np.load(p,mmap_mode="r",allow_pickle=False)
                                peak_synthetic_output_bytes=max(peak_synthetic_output_bytes,p.stat().st_size)
                                out=evaluate_class("Bird",dict.fromkeys(METHODS,frozen),m,
                                                   np.array([0,1]),np.array([False,True]),
                                                   dict.fromkeys(METHODS,.5),np.array([[1,1]]),
                                                   device=device)
                                frozen._mmap.close()
                                if seal!=hashlib.sha256(p.read_bytes()).hexdigest():
                                    raise MetricBlocked("synthetic prediction seal changed",rec)
                                rec.update(prediction_seal=seal,seal_after=hashlib.sha256(p.read_bytes()).hexdigest(),
                                           draws={str(t):out["draws"]["A",k].tolist()
                                                  for t,k in zip(LIMITS,("pro30","pro05"))},draw_count=len(out["draws"]["A","pro30"]))
                        rec["status"]="PASS" if pinned else "UNVERIFIED_VERSION"
                    except Exception as exc:
                        rec.update(status="FAIL",exception=type(exc).__name__,reason=str(exc))
                rec["warnings"]=[str(w.message) for w in recorded]
    peak_cuda=int(torch.cuda.max_memory_allocated()) if missing is None and torch.cuda.is_available() else None
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    remaining=shutil.disk_usage(".").free
    st={r["revision"]["status"] for r in rows}
    status=("BLOCKED_RESOURCE" if min(free,remaining)<30*2**30 or peak_synthetic_output_bytes>20*2**30 or max(rss,peak_cuda or 0)>8*2**30 or time.monotonic()-start>4*3600
            else "BLOCKED_IMPLEMENTATION" if "FAIL" in st
            else "E0_SYNTHETIC_PASS" if st=={"PASS"} else "BLOCKED_ASSET")
    return dict(cases=rows,versions=versions,status=status,release_authorized=False,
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
