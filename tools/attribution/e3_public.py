"""CPU-only public checks. No calls to inference, target files, ADEval or torch."""
from pathlib import Path
import json
import numpy as np
from . import e3_prepare as p, phase_run as r, phase_stats as ps, normal019 as normal

D=r.ART/"e3-v1"


def main():
    if not __debug__:
        raise RuntimeError("use normal Python without -O")
    receipt=r.read(D/"receipt.json")
    assert receipt["attempts"]==1 and p.verify_normal()["outputs"]==38
    assert p.verify_cuts()==120 and p.verify_risk()=="PASS"
    normal.audit_design(p.NORMAL/"fit")
    normal.calibration_audit(p.NORMAL/"calibration")
    for name,digest in receipt["outputs"].items():
        assert Path(name).name==name and p.digest(D/name)==digest,name
    for c in receipt["predicted"]:
        x=r.read(D/(c+"-seal.json"))
        d=x.pop("sha256")
        import hashlib
        assert hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()==d
        assert x["category"]==c and set(x["files"])==set(p.METHODS)
        assert x["inputs"]["C20"]["slices"]==[r.read(p.NORMAL/"fit/slices.json")[c][str(j)]["C20"]
                                              for j in range(12)]
    print("prior design, calibration, hashes, seals OK",receipt["predicted"])
    if receipt["exit"]:
        assert receipt["verdict"].startswith("BLOCKED_") and receipt["first_error"]
        print(receipt["verdict"],receipt["completed"],"no scientific decision")
        return
    summary=r.read(D/"summary.json")
    labels=[]
    objects=[]
    errors=[]
    delta=[]
    wins=0
    near=[]
    groups=[]
    for c in r.CLASSES:
        doc=r.read(D/f"{c}-score.json")
        groups.append(doc)
        assert all(abs(x-y)<=1e-7 for x,y in r.read(D/f"{c}-regression.json").values())
        score=lambda k:doc["metrics"][k]["AP"]["point"]
        delta.append(100*(score("C20")-score("B")))
        wins+=int(score("C20")>score("P"))
        fpr={z["method"]:float(z["near_fpr"]) for z in r.rows(D/f"{c}-near.csv")
             if float(z["target"])==.5 and int(z["radius"])==7}
        near.append(fpr["C20"]-fpr["P"])
        items=r.rows(D/f"{c}-objects.csv")
        views=r.rows(D/f"{c}-views.csv")
        assert len(views)==12*len(items)==120*doc["population"]["n"]
        for i,z in enumerate(items):
            block=views[12*i:12*i+12]
            assert [(v["method"],v["identity"],int(v["view"])) for v in block]==[
                (z["method"],z["identity"],j) for j in range(12)]
            for key in ("area","tp","fp","domains","edge"):
                z[key]=int(z[key])
                assert z[key]==sum(int(v[key]) for v in block)
            z["identity"]=int(z["identity"])
            z["label"]=int(z["label"])
        objects.extend(items)
        labels.append(np.array([v["label"] for v in items if v["method"]=="P"]))
        for z in r.rows(D/f"{c}-errors.csv"):
            errors.append(dict(category=c,index=int(z["index"]),view=int(z["view"]),
                **{k:float(z[k]) for k in ("E_C","E_R","E_H","E_V","M_C","M_B")}))
    assert p.validate_population(groups)==summary["population"]
    assert np.allclose(delta,summary["class_c20_b"],atol=1e-12,rtol=0)
    weights=ps.bootstrap_views(list(map(len,labels)),labels,420123)
    arr={}
    for k in ("P","C20"):
        group=[v for v in objects if v["method"]==k]
        by=lambda key: [np.array([float(z[key]) for z in group if z["category"]==c]) for c in r.CLASSES]
        arr[k]=dict(domains=sum(z["domains"] for z in group if not z["label"]))
        if k=="P":
            assert (sum(by("area")[i].sum() for i in range(10)),sum(z["tp"] for z in group),
                    arr[k]["domains"])==(5581054,69136,4433)
        for name,num,den in (("tiny","tiny_sum","tiny"),("recall","tp","positive")):
            with np.errstate(divide="ignore",invalid="ignore"):
                arr[k][name]=np.mean([(w@x)/(w@y) for w,x,y in zip(weights,by(num),by(den))],axis=0)
        for name in ("normal_pixels","normal_objects"):
            arr[k][name]=np.mean([w[:,y==0]@(x[y==0]/(12*224**2) if name=="normal_pixels" else
                (x[y==0]>0))/(y==0).sum() for x,y,w in zip(by("area"),labels,weights)],axis=0)
    def verify(x,y):
        assert np.allclose(np.array(x,float),np.array(y,float),atol=1e-10,rtol=0,equal_nan=True),(x,y)
    for name in ("tiny","recall","normal_pixels","normal_objects"):
        verify(ps.interval(100*(arr["C20"][name]-arr["P"][name])),summary["guard_intervals"][name])
    by=lambda k:[np.array([v[k] for v in errors if v["category"]==c]).reshape(-1,12).mean(1)
                 for c in r.CLASSES]
    avg=lambda k:ps._mean_weighted(by(k),weights)
    ec=avg("E_C")
    for name,u,v in (("ER",ec,avg("E_R")),("EHV",ec,(avg("E_H")+avg("E_V"))/2),("MB",avg("M_C"),avg("M_B"))):
        with np.errstate(divide="ignore",invalid="ignore"):
            for adjusted,key in enumerate(("ordinary","adjusted")):
                verify(ps.interval(u/v,adjusted),summary["main"][name][key])
    for k,m in (("CB","B"),("CP","P"),("CB40","B40")):
        verify(summary["main"][k]["ordinary"][0],100*np.mean([
            s["metrics"]["C20"]["AP"]["point"]-s["metrics"][m]["AP"]["point"] for s in groups]))
    guards=summary["guards"]
    verify(100*np.mean(near),guards["near_fpr_delta"])
    for k,m in (("domains_c","C20"),("domains_p","P")):
        assert guards[k]==arr[m]["domains"]
    for k,m in zip(("pixel_hi","object_hi","recall_lo","tiny_lo","aupro30_lo","aupro05_lo"),
                   ("normal_pixels","normal_objects","recall","tiny","pro30","pro05")):
        assert guards[k]==summary["guard_intervals"][m][2 if k.endswith("hi") else 1]
    leave=[float(np.mean(delta[:i]+delta[i+1:])) for i in range(10)]
    verify(leave,summary["leave_one"])
    det=ps.decision_details({k:z["adjusted"] for k,z in summary["main"].items()},
                            sum(v>0 for v in delta),leave,guards,wins)
    assert det==summary["decision"] and det["verdict"]==receipt["verdict"]
    print("population, object rollups, normal risks, recall, tiny, mechanism intervals, decision OK")
    print(det)


if __name__=="__main__":
    main()
