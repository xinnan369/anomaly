"""Independent read-only verification of the historical archive, not an E3 scorer."""
import csv, hashlib, io, json, math, subprocess
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
PARENT="b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
ROOT=Path(__file__).resolve().parents[2]
ARCH=ROOT/"results/backbones_baselines/archive"
E3="results/complementary_phases/e3-v1/"
CLASSES="Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split()
METHODS="A B P C20 R20 B40".split()
def dig(b):return hashlib.sha256(b).hexdigest()
def ck(test,what):
    if not test:raise ValueError(str(what))
def close(a,b):
    ck(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b))
def git(p):return subprocess.check_output(["git","show",PARENT+":"+p],cwd=ROOT)
def csvbytes(b):return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
def avg(seq):
    seq=list(seq)
    return math.fsum(seq)/len(seq)
def check_hashes(archive):
    m=json.loads((archive/"manifest.json").read_text())
    ck(m["parent"]==PARENT,"parent")
    ck(set(m["output_sha256"])=={p.name for p in archive.iterdir() if p.name!="manifest.json"},"file set")
    for p,h in m["output_sha256"].items():ck(dig((archive/p).read_bytes())==h,p)
    for p,h in m["source_sha256"].items():ck(dig(git(p))==h,p)
    return m
def verify(archive=ARCH):
    manifest=check_hashes(archive)
    def load(p):return csvbytes((archive/p).read_bytes())
    def src(p):
        ck(p in manifest["source_sha256"],("source not recorded",p))
        return csvbytes(git(p))
    points={(r["category"],r["method"]):r for r in src(E3+"points.csv")}
    fixed={(r["category"],r["method"]):r for r in src(E3+"fixed.csv")}
    historical=load("comparable_class.csv")
    p2={(r["category"],r["reference"]):r for r in src("results/real_defect_evaluation/historical.csv")}
    metrics=["pixel_AP_pct","AUPRO_030_pct","AUPRO_005_pct"]
    for row in historical:
        c,m=row["category"],row["method"]
        if m in METHODS:
            raw=points[c,m];keys=["AP","pro30","pro05"]
        else:
            raw=p2[c,m];keys=["Pixel_AP","AUPRO_030","AUPRO_005"]
        for k,r in zip(metrics,keys):close(row[k],100*float(raw[r]))
    ck(len(historical)==80,"coverage scores")
    coverage=load("coverage.csv")
    for r in coverage:
        expect=any(q["category"]==r["category"] and q["method"]==r["method"] for q in historical)
        for k in ("pixel_AP","AUPRO_030","AUPRO_005"):ck(r[k]==("AVAILABLE" if expect else "NA"),("coverage",r))
    ck(len(coverage)==180,"coverage rows")
    ck(len({(r["category"],r["method"]) for r in coverage})==len(coverage),"coverage duplicates")
    for r in load("common_support.csv"):
        cats=r["categories"].split(";")
        method=r["method"]
        subset=[q for q in historical if q["category"] in cats and (q["method"]==method or (method=="Dinomaly mixed original+stabilized" and q["method"] in ("Dinomaly","Dinomaly-stabilized")))]
        ck(len(subset)==int(r["classes"])==len(cats),"common support")
        ck(set(q["category"] for q in subset)==set(cats),"common classes")
        for k in metrics:close(r[k],avg(float(q[k]) for q in subset))
    classrows=load("vitb_class.csv")
    ck(len(classrows)==60,"class count")
    for r in classrows:
        raw=points[r["category"],r["method"]]
        for k,rawk in zip(metrics+["tiny_pct","recall_pct"],["AP","pro30","pro05","tiny","recall"]):close(r[k],float(raw[rawk])*100)
    for r in load("backbone_macro.csv"):
        if r["backbone"].startswith("ViT-S"):
            ck(r["classes"]=="0" and not any(r[k] for k in metrics+["tiny_pct","recall_pct"]),"ViT-S NA")
        else:
            rr=[q for q in classrows if q["method"]==r["method"]]
            for k in metrics+["tiny_pct","recall_pct"]:close(r[k],avg(float(q[k]) for q in rr))
    ec=load("ap_effect_class.csv")
    for r in ec:
        a,b=r["contrast"].split("-")
        close(r["delta_pp"],100*(float(points[r["category"],a]["AP"])-float(points[r["category"],b]["AP"])))
    effects=load("ap_effect_macro.csv")
    s=json.loads(git(E3+"summary.json"))
    for r in effects:
        rr=[q for q in ec if q["contrast"]==r["contrast"]]
        vals=[float(q["delta_pp"]) for q in rr]
        close(r["delta_pp"],avg(vals))
        ck(int(r["positive"])==sum(v>0 for v in vals),"positive classes")
        a,b=r["contrast"].split("-")
        if a=="C20":
            close(r["ordinary_lo_pp"],s["comparisons"][b][1]);close(r["ordinary_hi_pp"],s["comparisons"][b][2])
            if b in ["B","B40","P"]:
                close(r["adjusted_lo_pp"],s["main"]["C"+b]["adjusted"][1]);close(r["adjusted_hi_pp"],s["main"]["C"+b]["adjusted"][2]);ck("99.1667%" in r["adjusted_interval"],"interval level")
        ck(r["new_023_interval"]=="NA_NOT_RESAMPLED","no new interval")
    for r in load("ap_leave_one.csv"):close(r["delta_pp"],avg(float(q["delta_pp"]) for q in ec if q["contrast"]==r["contrast"] and q["category"]!=r["omitted_class"]))
    cohorts=load("cohort.csv");risks=load("risk_class.csv");near=load("near_class.csv")
    for c in CLASSES:
        objects=src(E3+c+"-objects.csv");v=src(E3+c+"-views.csv")
        a=[r for r in objects if r["method"]=="A"]
        co=next(r for r in cohorts if r["category"]==c)
        ck(int(co["objects"])==len(a),"cohort")
        ck(int(co["views"])==sum(r["method"]=="A" for r in v),"views")
        ck(int(co["normal"])==sum(r["label"]=="0" for r in a),"normal")
        ck(int(co["abnormal"])==sum(r["label"]=="1" for r in a),"abnormal")
        for k in ("positive","regions","tiny"):ck(int(co[k])==sum(int(r[k]) for r in a),k)
        for r in [r for r in risks if r["category"]==c]:
            m=r["method"]
            rr=[q for q in objects if q["method"]==m]
            for k in ("tp","fp"):close(r[k],sum(int(q[k]) for q in rr));close(r[k],fixed[c,r["fixed_source"]][k])
            for stratum,lab in [("normal","0"),("abnormal","1")]:
                qq=[q for q in rr if q["label"]==lab]
                nf=sum(int(q["fp"]) for q in qq)
                denom=len(qq)*12*224**2-sum(int(q["positive"]) for q in qq)
                close(r[stratum+"_fp"],nf);close(r[stratum+"_negative"],denom);close(r[stratum+"_FPR_pct"],100*nf/denom)
        raw={(q["method"],q["target"],q["radius"]):q for q in src(E3+c+"-near.csv")}
        for r in [r for r in near if r["category"]==c]:
            q=raw[r["method"],r["target"],r["radius"]]
            close(r["near_fp"],q["near"]);close(r["near_negative"],q["denominator"]);close(r["actual_recall"],q["recall"]);close(r["near_FPR_pct"],100*float(q["near_fpr"]))
    ck(tuple(sum(int(r[k]) for r in cohorts) for k in ["objects","normal","abnormal","views","positive","regions","tiny"])==(699,200,499,8388,88383,5681,5645),"cohort totals")
    for r in load("risk_macro.csv"):
        rr=[q for q in risks if q["method"]==r["method"]]
        for k in ("tp","fp","positive","normal_fp","normal_negative","abnormal_fp","abnormal_negative","normal_alarmed","normal_objects","normal_domains"):close(r[k],sum(int(q[k]) for q in rr))
        for k in ["normal_FPR_pct","abnormal_FPR_pct"]:close(r["macro_"+k],avg(float(q[k]) for q in rr))
    er=load("error_class.csv");em=load("error_macro.csv")
    total=defaultdict(list)
    for c in CLASSES:
        rr=src(E3+c+"-errors.csv")
        for k in ["E_C","E_R","E_H","E_V","C20","R20","pixel_C20","pixel_R20","M_C","M_B"]:total[k].append(avg(float(q[k]) for q in rr))
    ratios={"E_C/E_R":("E_C",["E_R"]),"E_C/[(E_H+E_V)/2]":("E_C",["E_H","E_V"]),"C20/R20":("C20",["R20"]),"pixel_C20/pixel_R20":("pixel_C20",["pixel_R20"]),"M_C/M_B":("M_C",["M_B"])}
    for r in em:
        k=r["metric"]
        if k in ratios:
            a,b=ratios[k]
            close(r["value"],avg(total[a])/avg(avg(total[x]) for x in b))
        else:close(r["value"],avg(float(q["value"]) for q in er if q["metric"]==k))
    for file,items in [("backbone-effects.svg",[(r["contrast"],float(r["delta_pp"])) for r in effects]),("backbone-errors.svg",[(r["metric"],float(r["value"])) for r in em if r["metric"] in ratios])]:
        root=ET.parse(archive/file).getroot()
        labels=[e.text for e in root.findall("{http://www.w3.org/2000/svg}text")]
        ck(any("ViT-S/14 reg4 NA" in t for t in labels),"figure NA")
        for k,v in items:
            i=labels.index(k)
            ck(labels[i+1]==f"{v:.5f}",(file,k))
    return dict(status="PASS",sources=len(manifest["source_sha256"]),outputs=len(manifest["output_sha256"]),coverage=len(coverage),near_rows=len(near),new_test_attempts=0)
if __name__=="__main__":print(json.dumps(verify(),sort_keys=True))
