"""TASK-019: derive synthetic E0 status from individual observations, without torch."""
from math import isfinite, fsum
from pathlib import Path
import json
import re

PASS = "E0_SYNTHETIC_PASS"
RESOURCE = "BLOCKED_RESOURCE"
IMPLEMENTATION = "BLOCKED_IMPLEMENTATION"
ASSET = "BLOCKED_ASSET"
GIB = 1 << 30
PIN = dict(python="3.11.11", torch="2.2.2", numpy="1.26.4", scipy="1.13.0", adeval="1.1.0")
PREVIOUS = Path("results/complementary_phases/e0-revision")


def require(condition, field):
    if not condition:
        raise ValueError("inconsistent E0 evidence: "+field)


def finite(v):
    return type(v) in (float,int) and isfinite(v)


def close(x,y,label):
    require(finite(x) and finite(y) and abs(x-y)<=1e-10,label)


def integral(p,n,limit):
    """Recompute from stored object histograms with the registered endpoint convention."""
    for h in (p,n):
        require(len(h)==2 and all(len(a)==52 and all(finite(v) and v>=0 for v in a)
                                  for a in h),"object histograms")
    pp,nn=([fsum(col) for col in zip(*h)] for h in (p,n))
    require(fsum(pp)>0 and fsum(nn)>0,"empty histogram")
    x=y=area=0.
    for j in range(len(pp)-1,0,-1):
        u,v=fsum(nn[j:])/fsum(nn),fsum(pp[j:])/fsum(pp)
        if j<len(pp)-1 and x<limit and u>x:
            w=min(limit,u)-x
            area+=w*(y+.5*(v-y)*w/(u-x))
        x,y=u,v
    return area/limit


def check_pass(a,versions):
    r=a["revision"]
    device=a["device"]
    dtype="numpy.float64" if device=="cpu" else "torch.float32"
    require(r["device"]==device and r["dtype"]==dtype and r["score_dtype"]=="float32"
            and r["mask_dtype"]==("numpy.uint8" if device=="cpu" else "torch.uint8") and r["boxes"]==50,"device or dtype")
    require(all(versions.get(k,"").split("+")[0]==v for k,v in PIN.items())
            and versions.get("cuda") and r["torch"]==versions["torch"]
            and r["adeval"]==versions["adeval"],"runtime version")
    require(r["official_30_finite"] is True and finite(r["official_30"]),"official finite")
    require(re.fullmatch("[a-f0-9]{64}",r["prediction_seal"])
            and r["prediction_seal"]==r["seal_after"] and r["draw_count"]==2,"prediction seal")
    for t in (.30,.05):
        d=r[str(t)]
        expected=integral(r["positive"],r["negative"],t)
        require(d["defined"] is True and d["zero"] is (expected==0),"defined area")
        for k in ("reference","actual"):
            close(d[k],expected,"integral "+k)
        close(d["abs_difference"],abs(d["reference"]-d["actual"]),"absolute difference")
        close(d["actual"],d["reference"],"parity")
        draws=r["draws"][str(t)]
        require(len(draws)==2,"identity and paired draw")
        for x in draws:
            close(x,expected,"resampled integral")
    close(r["official_30"],r["0.3"]["reference"],"official parity")
    close(r["official_30_abs_difference"],abs(r["official_30"]-r["0.3"]["reference"]),"official error")


def derive(m):
    """Only revised cells count. Legacy failures remain visible in the matrix."""
    previous=json.loads((PREVIOUS/"metrics.json").read_text())
    def key(a):
        return a["side"],a["fixture"],a["device"]
    fixed={key(a):(a["x_hash"],a["m_hash"]) for a in previous["cases"]}
    rows=m["cases"]
    require(m["release_authorized"] is False and len(rows)==8 and
            set(map(key,rows))==set(fixed) and len(fixed)==8,"eight unique cells")
    states=set()
    for a in rows:
        require((a["x_hash"],a["m_hash"])==fixed[key(a)] and a["boxes"]==50,"fixture")
        for path in ("original","revision"):
            r=a[path]
            require(r["status"] in ("FAIL","PASS","UNAVAILABLE","UNVERIFIED_VERSION"),path)
            if r["status"] in ("FAIL","UNAVAILABLE"):
                require(bool(r["reason"]),"missing reason")
        states.add(r["status"])
        if r["status"]=="PASS":
            check_pass(a,m["versions"])
    peak=m["peak_cuda_allocated_bytes"]
    if states=={"PASS"}:
        require(finite(peak) and peak>0 and m["peak_synthetic_output_bytes"]>0,"missing measurement")
    fields=("free_before","free_after","rss_bytes","elapsed_seconds","peak_synthetic_output_bytes")
    require(all(finite(m[k]) and m[k]>=0 for k in fields)
            and (peak is None or finite(peak) and peak>=0),"resource fields")
    if (min(m["free_before"],m["free_after"])<30*GIB or max(m["rss_bytes"],peak or 0)>8*GIB
        or m["elapsed_seconds"]>14400 or m["peak_synthetic_output_bytes"]>20*GIB):
        return RESOURCE
    if "FAIL" in states:
        return IMPLEMENTATION
    return PASS if states=={"PASS"} else ASSET


def validate(m,v):
    status=derive(m)
    require(m["status"]==status,"matrix verdict")
    codes=v["command_exit"]
    require(len(codes)==len(v["commands"])==4 and all(type(x) is int for x in codes)
            and v["synthetic_exit"]==int(any(codes[:3]))
            and v["metrics_exit"]==codes[3]==int(status!=PASS),"command exits")
    if "tests" in v and not v["synthetic_exit"]:
        tests=v["tests"]
        require(len(tests)>=28 and len(set(tests))==len(tests)
                and all(t.endswith(("... ok"," PASS")) for t in tests),"incomplete tests")
    if v["synthetic_exit"]:
        return IMPLEMENTATION
    for k in ("elapsed_seconds","free_before","free_after","peak_child_rss_bytes","output_bytes"):
        require(finite(v[k]) and v[k]>=0,k)
    if (v["elapsed_seconds"]>14400 or min(v["free_before"],v["free_after"])<30*GIB
        or v["peak_child_rss_bytes"]>8*GIB or v["output_bytes"]>20*GIB):
        return RESOURCE
    return status
