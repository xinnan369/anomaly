"""Framework-free TASK-019 public receipt and design audit."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from .phase_stats import development, decide, decision_details, verify_small_table_claims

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
    if "development" in found:
        rr=read(root/"development-risk.json")
        need(development(rr["domains_c"],rr["domains_p"],rr["pixel"][2],rr["object"][2])==found["development"],"dev verdict")
    for stage in ("development","test"):
        if stage in found:
            sm=read(root/(stage+"-small-tables.json"))
            verify_small_table_claims(sm["rows"],sm["weights"],sm["summary"],sm["labels"])
    if "test" in found:
        d=read(root/"test-decision.json")
        if d["class_c20_b"]:
            need(decide({k:v["adjusted"] for k,v in d["main"].items()},sum(x>0 for x in d["class_c20_b"]),
                        d["leave_one"],d["guards"])==found["test"],"test verdict")
            check=decision_details({k:v["adjusted"] for k,v in d["main"].items()},
                                   sum(x>0 for x in d["class_c20_b"]),d["leave_one"],
                                   d["guards"],d["p_positive_classes"])
            need(check==d["decision"],"full decision evidence")
    return dict(seals=found,release_authorized=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    print(json.dumps(audit(args.root),sort_keys=True,indent=2,allow_nan=False))
