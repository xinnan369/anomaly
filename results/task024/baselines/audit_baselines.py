"""Recompute TASK-024C descriptive common-support comparisons, offline and without predictions.

python audit_baselines.py [--check]  (Python >=3.9, standard library)
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
CATS=("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
ARMS=("A","B","P","C20","R20","B40")
FAMILIES=("INP-Former","Dinomaly original","Dinomaly stabilized","PatchCore","AnomalyDINO")
ALL_METHODS=tuple("ViT-"+f+"/"+a for f in ("B","S") for a in ARMS)+FAMILIES
SCOPES={"ALL10":CATS,"COMMON9_EX_DOLL":tuple(c for c in CATS if c!="Doll"),"DOLL_ONLY_DIAGNOSTIC":("Doll",)}
BUDGET={"A":10,"B":20,"P":20,"C20":20,"R20":20,"B40":40}
PINNED_BASE="b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
PINNED_23A="745da52a80cea4a2d1d028ea50618bdfcef188e7"
TOL=2e-10   # percentage points, only cross-checks of the same frozen endpoints

def require(ok,message):
    if not ok: raise ValueError(message)

def percent_metrics(r,fields):
    values=tuple(float(r[k])*100 for k in fields)
    require(all(math.isfinite(x) and 0<=x<=100 for x in values),"missing/nonfinite/out-of-range metric")
    return values

def inputs():
    entries=json.loads((BASE/"source-manifest.json").read_text("utf-8"))
    require(len({r["id"] for r in entries})==len(entries),"duplicate source")
    tables={}
    for r in entries:
        require(r["ref"] in (PINNED_BASE,PINNED_23A),"unbound ref")
        if not r["local"]:continue
        dat=(BASE/"inputs"/r["local"]).read_bytes()
        require(len(dat)==r["bytes"] and hashlib.sha256(dat).hexdigest()==r["sha256"],r["id"]+" digest")
        git=hashlib.sha1(b"blob "+str(len(dat)).encode()+b"\0"+dat).hexdigest()
        require(git==r["git_blob_sha1"],r["id"]+" git blob")
        tables[r["id"]]=list(csv.DictReader(io.StringIO(dat.decode("utf-8-sig"))))
    return tables,entries

def pack_csv(cols,rows):
    buf=io.StringIO(newline="");w=csv.writer(buf,lineterminator="\n");w.writerow(cols);w.writerows(rows)
    return buf.getvalue().encode("utf-8")

def audit(t):
    prim={}; status={}; keys={}; chosen={}
    def add(c,m,vs,flag,key):
        require(c in CATS and m in ALL_METHODS and (c,m) not in prim,"duplicate/wrong source key")
        prim[c,m]=vs;status[c,m]=flag;keys[c,m]=key
    for eid,fam in (("vitb19","B"),("vits23a","S")):
        for r in t[eid]:
            if eid=="vits23a" and r["mask"]!="H":continue
            c,m=r["category"],r["method"]
            # These four TASK-019 orientation diagnostics are outside the six preregistered comparison arms.
            if fam=="B" and m in ("D20","H20","V20","Cflip"):continue
            fields=("AP","official30","pro05") if fam=="B" else ("AP","AUPRO30","AUPRO05")
            if fam=="B": require(abs(float(r["official30"])-float(r["pro30"]))<1e-12,"AUPRO 30 verification")
            if fam=="S": require(r["AUPRO30_status"]=="VERIFIED" and r["AUPRO05_status"]=="VERIFIED_HISTOGRAM_INTEGRAL","source AUPRO unavailable")
            add(c,"ViT-"+fam+"/"+m,percent_metrics(r,fields),"ARCHIVED_H" if fam=="B" else "POSTHOC_H",eid)
    for r in t["p2-history"]:
        raw=r["reference"]; c=r["category"]
        if raw not in ("INP-Former","Dinomaly","Dinomaly-stabilized"):continue
        m={"INP-Former":"INP-Former","Dinomaly":"Dinomaly original","Dinomaly-stabilized":"Dinomaly stabilized"}[raw]
        require(r["seed"]=="42","baseline seed changed")
        if m=="Dinomaly original" and c=="Doll":
            require(r["identity"]=="OFFICIAL_FAILED" and not any(r[k] for k in ("Pixel_AP","AUPRO_030","AUPRO_005")),"Doll failure leaked")
            add(c,m,None,"NA_FAILED_ORIGINAL","p2-history"); continue
        if m=="Dinomaly stabilized" and c!="Doll":
            require(r["identity"]=="NOT_APPLICABLE" and not r["Pixel_AP"],"stabilized arm scope expanded")
            add(c,m,None,"NOT_APPLICABLE","p2-history");continue
        expected="NUMERICALLY_STABILIZED" if m=="Dinomaly stabilized" else "OFFICIAL_CLEAN"
        require(r["identity"]==expected and r["common_mask"]=="True" and len(r["receipt_sha256"])==64,"unattested historical row")
        add(c,m,percent_metrics(r,("Pixel_AP","AUPRO_030","AUPRO_005")),expected,"p2-history")
    for m in ("PatchCore","AnomalyDINO"):
        for c in CATS:add(c,m,None,"NA_NO_COMPLIANT_RESULT","baseline-audit;author-bridge;closure")
    require(len(prim)==len(CATS)*len(ALL_METHODS),"missing coverage records")
    inc={r["category"]:r for r in t["cohort"]}; byH={r["category"]:r for r in t["pop"] if r["mask"]=="H"}
    require(set(inc)==set(byH)==set(CATS) and len(t["cohort"])==10,"cohort coverage")
    for c in CATS:
        for vb,ss in (("objects","n"),("normal","normal"),("abnormal","abnormal"),("views","views"),("positive","positive"),("regions","regions"),("tiny","tiny")):
            require(int(inc[c][vb])==int(byH[c][ss]),f"H support mismatch: {c}/{vb}")
        require(int(inc[c]["views"])==int(inc[c]["objects"])*12,"view count mismatch")
    def cohort(classes):
        return tuple(sum(int(inc[c][col]) for c in classes) for col in ("objects","normal","abnormal","views"))
    sums=[]; rows=[]; crossrows=[]
    for name,classes in SCOPES.items():
        for m in ALL_METHODS:
            xs=[prim[c,m] for c in classes]; av=sum(x is not None for x in xs)
            met=tuple(math.fsum(x[j] for x in xs)/len(classes) for j in range(3)) if av==len(classes) else None
            sums.append((name,len(classes),";".join(classes),*cohort(classes),m,av,"OBSERVED" if met else "NA_INCOMPLETE_SUPPORT",*(["NA"]*3 if met is None else [f"{v:.10f}" for v in met])))
            chosen[name,m]=met
    for c in CATS:
        for m in ALL_METHODS:
            val=prim[c,m];rows.append((c,*cohort((c,)),m,status[c,m],keys[c,m],*(["NA"]*3 if val is None else [f"{v:.10f}" for v in val])))
    for r in t["published"]:
        scope={"all10_original":"ALL10","common9_original":"COMMON9_EX_DOLL","Doll_stabilized_only":"DOLL_ONLY_DIAGNOSTIC"}.get(r["scope"])
        if not scope:
            require(r["scope"]=="all10_mixed_stabilized_alternative","unknown published scope");continue
        m=r["method"];m="ViT-B/"+m if m in ARMS else {"Dinomaly":"Dinomaly original","Dinomaly-stabilized":"Dinomaly stabilized"}.get(m,m)
        require(tuple(r["categories"].split(";"))==SCOPES[scope],"published cohort mismatch")
        vs=chosen[scope,m]; require(vs is not None,"published validation missing estimate")
        for j,k in enumerate(("pixel_AP_pct","AUPRO_030_pct","AUPRO_005_pct")):
            delta=vs[j]-float(r[k]);require(abs(delta)<TOL,"published numeric mismatch")
            crossrows.append((scope,m,k,f"{vs[j]:.12f}",r[k],f"{delta:.3e}"))
    for r in t["sklearn"]:
        if r["method"]=="INP-Former":
            c=r["category"]; val=prim[c,"INP-Former"][0];actual=float(r["sklearn"])*100
            require(abs(val-actual)<TOL,"INP sklearn check")
            crossrows.append((c,"INP-Former","Pixel_AP_pct_vs_009A_sklearn",f"{val:.12f}",f"{actual:.12f}",f"{val-actual:.3e}"))
    require(sum(x[2]=="Pixel_AP_pct_vs_009A_sklearn" for x in crossrows)==10,"INP 9A coverage")
    require(len(t["published"])==17 and len(crossrows)==58,"published support count")
    return prim,status,rows,sums,crossrows,chosen

def tabular(q):
    methods=("ViT-B/P","ViT-B/C20","INP-Former","Dinomaly original","Dinomaly stabilized","PatchCore","AnomalyDINO")
    labels=("Retained P (ViT-B)","C20 (ViT-B)","INP-Former (strict)","Dinomaly (strict)","Dinomaly (stabilized)","PatchCore","AnomalyDINO")
    lines=[r"% Generated by results/task024/baselines/audit_baselines.py; include from a table environment.",r"\begin{tabular}{lrrr}",r"\hline",r"Method & All 10 & Common 9 & Doll only \\",r"\hline"]
    for m,label in zip(methods,labels):
        row=[label]
        for scope in SCOPES:
            vs=q[scope,m];row.append("--" if vs is None else f"{vs[0]:.2f}")
        lines.append(" & ".join(row)+r" \\")
    lines.extend([r"\hline",r"\end{tabular}"])
    return ("\n".join(lines)+"\n").encode()

def outputs(t):
    prim,status,rows,sums,cross,q=audit(t)
    mcols=("Pixel_AP_pct","AUPRO_0_30_pct","AUPRO_0_05_pct")
    matrix=[(m,*(status[c,m] for c in CATS),sum(prim[c,m] is not None for c in CATS)) for m in ALL_METHODS]
    return {
      BASE/"class-points.csv":pack_csv(("category","objects","normal","abnormal","views","method","cell_status","source_id",*mcols),rows),
      BASE/"coverage-matrix.csv":pack_csv(("method",*CATS,"available_categories_of_10"),matrix),
      BASE/"common-support.csv":pack_csv(("panel","denominator_categories","included_categories","objects","normal","abnormal","views","method","available_categories","status",*mcols),sums),
      BASE/"reconciliation.csv":pack_csv(("scope","method","metric","independent_pct","frozen_comparator_pct","difference_pp"),cross),
      ROOT/"paper/task024/tables/baseline-comparison.tex": tabular(q)
    }

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument("--check",action="store_true");ns=arg.parse_args()
    t,e=inputs(); q=outputs(t)
    for p,dat in q.items():
        if ns.check:require(p.exists() and p.read_bytes()==dat,str(p.name)+" differs")
        else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(dat)
    print(f"PASS: {len(t)} verified input tables; {len(e)} pinned sources; 170 coverage cells; 3 separate panels; {len(q)} artifacts.")
if __name__=="__main__":main()
