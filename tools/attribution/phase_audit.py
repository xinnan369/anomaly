"""Framework-free TASK-019 public receipt and design audit."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from .phase_stats import decision_details, verify_small_table_claims

CLASSES = "Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split()
PARENT = "131fcf3ef11bfa496f952c6f71b05823675a2643"
ROOT = Path("results/complementary_phases")

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def csvrows(p):
    with p.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()

def need(cond,msg):
    if not cond: raise ValueError(msg)

def pairs(xs):
    if not xs:
        yield ()
        return
    for x in xs[1:]:
        for tail in pairs(tuple(z for z in xs[1:] if z!=x)):
            yield ((xs[0],x),)+tail

def public_parent(path):
    data=csvrows(path)
    need([r["category"] for r in data[:-1]]==CLASSES,"class order")
    a,b,p,f,m1,bal=[mean(float(r[k]) for r in data[:-1]) for k in ("A","B","P","B40","M1","Bbal")]
    n1=sum(float(r["B40"])>float(r["B"]) for r in data[:-1])
    n2=sum(float(r["B40"])>float(r["P"]) for r in data[:-1])
    return dict(A=a,B=b,P=p,B40=f,B40_minus_B=f-b,positive_B40_B=n1,
                positive_B40_P=n2,Bbal_minus_B=bal-b,M1=m1)

def design(p):
    data=read(p)
    need(sorted(data)==CLASSES,"design classes")
    lights=tuple(range(1,11))
    edges=tuple(combinations(lights,2))
    population=list(pairs(lights))
    need(len(population)==945,"matching population")
    for ci,c in enumerate(CLASSES):
        dc=data[c]
        need(set(dc)=={str(j) for j in range(12)},"design views")
        for j,fams in dc.items():
            need(set(fams)=={"C","H","V"},"design families")
            for family,z in fams.items():
                need(z["family"]==family and z["class_index"]==ci and z["view"]==int(j),"design keys")
                need(tuple(map(tuple,z["edges"]))==edges and len(z["costs"])==45,"45 edges")
                need(all(isfinite(v) and v>=0 for v in z["costs"]),"finite nonnegative edge costs")
                d=dict(zip(edges,z["costs"]))
                ranked=sorted((sum(d[e] for e in p),p) for p in population)
                best,pp=ranked[0]
                need(best==z["best"] and pp==tuple(map(tuple,z["pairs"]))
                     and ranked[1][0]==z["second"] and sum(v==best for v,_ in ranked)==z["ties"],
                     "matching objective, tie or runner-up")
                need(best/100 <= sum(d.values())/900+1e-14,"mean balanced assignment dominates optimum")
                cut=list(map(tuple,z["selected"]))
                family_phases={"C":"OD","H":"OH","V":"OV"}
                pos=set(family_phases[family]); neg=set("OHVD")-pos
                need(len(cut)==len(set(cut))==20 and len(z["signs"])==5,"cut size")
                for (a,b),s in zip(pp,z["signs"]):
                    need(s in (-1,1),"sign")
                    expected={a:pos if s==1 else neg,b:neg if s==1 else pos}
                    for l in (a,b):
                        need({p for i,p in cut if l==i}==expected[l],"phase allocation")
    return len(data)*12

def same(a,b,what):
    if isinstance(a,(list,tuple)):
        need(isinstance(b,(list,tuple)) and len(a)==len(b),what)
        for u,v in zip(a,b):
            same(u,v,what)
    elif a is None:
        need(b is None,what)
    else:
        need(type(b) in (int,float) and isfinite(b) and abs(a-b)<=1e-10,what)


def verify_stage(root,stage,seal):
    """Rebuild the decision inputs independently from the sealed virtual ledgers."""
    from .phase_stats import interval
    def path(suffix):
        name=stage+"-"+suffix
        p=root/name
        need(name in seal["outputs"] and not p.is_symlink() and sha(p)==seal["outputs"][name],
             "missing or unbound "+name)
        return p

    verdict=seal["verdict"]
    ex=read(path("exit.json"))
    need(ex["stage"]==stage and ex["verdict"]==verdict and ex["exit"]==0,"stage exit mismatch")
    sm=read(path("small-tables.json"))
    actual=verify_small_table_claims(sm["rows"],sm["weights"],sm["summary"],sm["labels"])
    dev=stage=="development"
    if dev:
        risk=read(path("risk.json"))
        for k in ("domains_c","domains_p"):
            same(actual[k],risk[k],"development "+k)
        for k in ("pixel","object"):
            same(actual[k]["ordinary"],risk[k],"development "+k)
        need(actual["development"]==verdict,"development verdict")
    else:
        d=read(path("decision.json"))
        g=d["guards"]
        for k in ("domains_c","domains_p"):
            same(actual[k],g[k],"test "+k)
        for k in ("pixel","object"):
            same(actual[k]["ordinary"],d["guard_intervals"]["normal_"+k+"s"],"normal "+k)
            same(actual[k]["ordinary"][2],g[k+"_hi"],k+" upper")
        for k in ("ER","EHV","MB"):
            for q in ("ordinary","adjusted"):
                same(actual[k][q],d["main"][k][q],"mechanism "+k+" "+q)

    objects=csvrows(path("objects.csv"))
    errors=csvrows(path("errors.csv"))
    need((sm["labels"] is None)==dev,"stage labels")
    need(all(r["category"] in CLASSES for r in objects+errors),"unknown class")
    paired=[]
    for ci,c in enumerate(CLASSES):
        pairs=[[r for r in objects if r["category"]==c and r["method"]==k] for k in ("C20","P")]
        group=sm["rows"][ci]
        err=[r for r in errors if r["category"]==c]
        need(len(err)==12*len(group),"view count")
        need(len(set(r["identity"] for r in pairs[0]))==len(group),"identity count")
        for i,(a,b,row) in enumerate(zip(*pairs,group,strict=True)):
            need(a["identity"]==b["identity"]==row["identity"] and row["category"]==c,"identity order")
            need(row["total_pixels"]==12*224*224,"pixel denominator")
            for prefix,r in zip(("c","p"),(a,b)):
                need(int(r["K" if dev else "area"])==row[prefix+"_pixels"]
                     and int(r["domains"])==row[prefix+"_domains"],"object counts")
                if not dev:
                    need(int(r["label"])==sm["labels"][ci][i],"object role")
            views=[r for r in err if int(r["index"])==i]
            need(sorted(int(r["view"]) for r in views)==list(range(12)),"view order")
            for key in ("E_C","E_R","E_H","E_V","M_C","M_B"):
                same(mean(float(r[key]) for r in views),row[key.lower().replace("_","")],"object "+key)
        paired.append(pairs)
    if dev:
        return

    def rate(group,w,num,den):
        total=sum(n*int(r[den]) for n,r in zip(w,group))
        return sum(n*float(r[num]) for n,r in zip(w,group))/total if total else float("nan")

    for k,num,den in (("recall","tp","positive"),("tiny","tiny_sum","tiny")):
        draws=[100*mean(rate(a,w,num,den)-rate(b,w,num,den)
                        for (a,b),w in zip(paired,ws)) for ws in zip(*sm["weights"],strict=True)]
        same(interval(draws),d["guard_intervals"][k],k+" interval")
        same(interval(draws)[1],g[k+"_lo"],k+" lower")
    for k,guard in (("pro30","aupro30_lo"),("pro05","aupro05_lo")):
        same(d["guard_intervals"][k][1],g[guard],guard)
    near=csvrows(path("near.csv"))
    deltas=[]
    for c in CLASSES:
        rates=[]
        for method in ("C20","P"):
            r,=[x for x in near if x["category"]==c and x["method"]==method
                and float(x["target"])==.5 and int(x["radius"])==7]
            den=int(r["denominator"])
            rates.append(int(r["near"])/den if den else None)
        deltas.append(None if None in rates else rates[0]-rates[1])
    same(None if None in deltas else 100*mean(deltas),g["near_fpr_delta"],"near FPR")
    cls=d["class_c20_b"]
    need(len(cls)==10,"class deltas")
    same(mean(cls),d["main"]["CB"]["adjusted"][0],"macro AP difference")
    same([mean(cls[:i]+cls[i+1:]) for i in range(10)],d["leave_one"],"leave one")
    check=decision_details({k:v["adjusted"] for k,v in d["main"].items()},
                           sum(x>0 for x in cls),d["leave_one"],g,d["p_positive_classes"])
    need(check==d["decision"] and check["verdict"]==verdict,"test decision")


def audit(root=ROOT):
    if root.resolve() == ROOT.resolve():
        from .phase_revision import audit as revision_audit
        return revision_audit()
    need(root.name.startswith("virtual-") and not root.is_symlink(), "synthetic audit only")
    stage_names=("fit","calibration","development","test")
    found={}
    for name in stage_names:
        p=root/(name+"-seal.json")
        if not p.exists(): continue
        d=read(p)
        need(d["stage"]==name and d["virtual"] is True,"synthetic seal role")
        need(all(s in found and found[s]=="PASS" for s in stage_names[:stage_names.index(name)]),"stage order")
        for n,h in d["outputs"].items():
            need(Path(n).name==n and sha(root/n)==h,"hash mismatch "+n)
        found[name]=d["verdict"]
    if "fit" in found:
        need(design(root/"fit-design.json")==120,"design count")
    for stage in ("development","test"):
        if stage in found:
            verify_stage(root,stage,read(root/(stage+"-seal.json")))
    return dict(seals=found,release_authorized=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    print(json.dumps(audit(args.root),sort_keys=True,indent=2,allow_nan=False))
