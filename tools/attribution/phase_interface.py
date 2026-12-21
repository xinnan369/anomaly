"""E0-v4 independent cross-check of sealed synthetic observations only."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import numpy as np
from .phase_evidence import close, finite, integral, require


def verify(m, v):
    require(len(v["tests"]) == 33 and v["synthetic_exit"] == 0, "v4 test ledger")
    counts = {}
    for path in ("original","revision","candidate"):
        c = Counter(row[path]["status"] for row in m["cases"])
        counts[path] = dict(run=c["PASS"]+c["FAIL"],passed=c["PASS"],failed=c["FAIL"],
                            not_run=8-c["PASS"]-c["FAIL"])
    for row in m["cases"]:
        s = row["side"]
        x = np.arange(24*s*s,dtype=np.float32).reshape(2,12,s,s)
        x /= np.float32(x.size)
        mask = np.zeros_like(x,dtype=bool)
        mask[1,4,3:9,2:7] = True
        if row["fixture"] == "strong":
            x[mask] += np.float32(.35)
        for a,k in ((x,"x_hash"),(mask,"m_hash")):
            require(sha256(a.tobytes()).hexdigest()==row[k],k)
        r,o,d = (row[k] for k in ("revision","original","candidate"))
        cpu = row["device"]=="cpu"
        if cpu:
            require(o["status"]=="FAIL" and "hist double" in o["reason"],"CPU control")
        if "positive" not in r:
            require(r["status"]!="PASS" and d["status"]=="NOT_RUN","missing histogram")
            continue
        require(r["backend"]==("adeval.iterative" if cpu else "adeval.iterative_cuda"),"library")
        raw = r["official_30"]
        require(r["official_30_finite"] is finite(raw),"raw finiteness")
        if not cpu:
            require(raw==o["official_30"] and o["official_30_finite"] is finite(raw),"CUDA control")
        p,n = r["positive"],r["negative"]
        for t in (.3,.05):
            key=str(t)
            area=integral(p,n,t)
            a,b=r[key],d[key]
            for value in (a["reference"],a["actual"],b["geometric"],b["historical"]):
                close(area,value,"integral parity")
            close(a["abs_difference"],abs(a["reference"]-a["actual"]),"error")
            close(b["abs_difference"],abs(b["geometric"]-b["historical"]),"control error")
            require(a["defined"] is True and a["zero"] is (area==0),"area state")
        require(d["status"]=="PASS","candidate status")
        cut=r["cut"]
        pp,nn = (np.sum(h,axis=0) for h in (p,n))
        xx,yy = (np.cumsum(h[::-1])[:-1]/h.sum() for h in (nn,pp))
        j=int(np.searchsorted(xx,.3,side="right"))
        for k,i in (("left",j-1),("right",j)):
            close(cut[k][0],float(xx[i]),"FPR")
            close(cut[k][1],float(yy[i]),"PRO")
        close(cut["width"],float(xx[j]-xx[j-1]),"cut width")
        close(cut["rect_denominator"],float((yy[j]+yy[j-1])/2),"height")
        if not finite(raw):
            require(raw=="nan" and cut["rect_denominator"]==0 and cut["rect_ratio"] is None
                    and r["official_30_abs_difference"] is None and r["stage"]=="official_parity"
                    and r["status"]=="FAIL" and "prediction_seal" not in r and "draws" not in r,
                    "nonfinite first error")
            continue
        close(raw,integral(p,n,.30),"official")
        if r["status"]!="PASS":
            require(bool(r["reason"]),"later failure")
            continue
        buf=BytesIO()
        np.save(buf,x,allow_pickle=False)
        require(sha256(buf.getvalue()).hexdigest()==r["prediction_seal"]==r["seal_after"]
                and r["stage"]=="complete","sealed fixture")
        require(set(r["summary"])==set("A B P B40 C20 R20 D20 H20 V20 Cflip".split()),"methods")
        scores=x[mask]
        ap=sum(int((scores>=a).sum())/int((x>=a).sum()) for a in scores)/len(scores)
        for obj in r["summary"].values():
            for k,expected in (("AP",ap),("pro30",integral(p,n,.3)),("pro05",integral(p,n,.05))):
                require(len(obj[k])==2,"paired draw")
                for z in obj[k]:
                    close(z,expected,"summary")
    return counts
