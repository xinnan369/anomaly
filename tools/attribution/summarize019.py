"""Post-run summaries from public counts only. Run from repository root."""
from . import phase_run as r
from .phase_evaluation import METHODS
from statistics import mean

D=r.ART/"e3-v1"


def report():
    metric_rows=[]
    errors=[]
    hits=[]
    fixed=[]
    for c in r.CLASSES:
        score=r.read(D/f"{c}-score.json")
        detail=r.read(D/f"{c}-diagnostics.json")
        objects=r.rows(D/f"{c}-objects.csv")
        lamp=r.rows(D/f"{c}-lamps.csv")
        mse=r.rows(D/f"{c}-errors.csv")
        for k in METHODS:
            v=score["metrics"][k]
            call=score["calls"][k]
            assert v["official30"]["missing"]==call["point_trigger"]+call["resample_trigger"]
            assert call["total_calls"]==10001
            tag=dict(category=c,method=k)
            metric_rows.append(dict(**tag,**{name:b["point"] for name,b in v.items()},
                point_trigger=call["point_trigger"],draw_trigger=call["resample_trigger"]))
            sub=[z for z in objects if z["method"]==k]
            tally=lambda name:sum(int(z[name]) for z in sub)
            normal=[z for z in sub if not int(z["label"])]
            rejected=[z for z in sub if int(z["label"]) and z["gate"]=="False"]
            lamp_rows=[x for x in lamp if x["method"]==k]
            a=next(x for x in detail if x["method"]==k)
            assert sum(int(v["tp"]) for v in lamp_rows)==tally("tp")
            assert sum(int(v["positive"]) for v in lamp_rows)==tally("positive")
            for lo,hi in ((0,0),(1,3),(4,6),(7,10),(0,3)):
                z=[v for v in lamp_rows if lo<=int(v["lo"])<=hi]
                hits.append(dict(**tag,lo=lo,hi=hi,positive=sum(int(i["positive"]) for i in z),
                                 tp=sum(int(i["tp"]) for i in z)))
            fixed.append(dict(category=c,method=k if k!="B" else "Bcal",area=tally("area"),
                tp=tally("tp"),fp=tally("fp"),normal_area=sum(int(v["area"]) for v in normal),
                normal_domains=sum(int(v["domains"]) for v in normal),
                normal_alarmed=sum(int(v["area"])>0 for v in normal),
                gate_fn=len(rejected),gate_fn_tp=sum(int(v["tp"]) for v in rejected),
                gate_fn_positive=sum(int(v["positive"]) for v in rejected)))
            if k=="B":
                fixed.append(dict(category=c,method="B",**{name:a[name] for name in ("area","tp","fp")},
                    gate_fn=len(rejected),gate_fn_tp=a["rejected_tp"],gate_fn_positive=a["rejected_positive"]))
            errors.append(dict(**tag,**{name:total/n if n else None for name,(n,total) in a["errors"].items()},
                node=mean(float(z[k]) for z in mse) if k in r.NEW else None,
                pixel=mean(float(z["pixel_"+k if k in r.NEW else "M_B"]) for z in mse)
                if k in r.NEW or k=="B" else None))
    for row in fixed:
        for m in ("P","Bcal"):
            ref=next(z for z in fixed if z["category"]==row["category"] and z["method"]==m)
            for key in ("area","tp","fp"):
                row[key+"_minus_"+m]=row[key]-ref[key]
    for name,table in (("points",metric_rows),("fixed",fixed),("groups",hits),("mse",errors)):
        r.table(D/(name+".csv"),table)
        print(name,len(table))


if __name__=="__main__":
    report()
