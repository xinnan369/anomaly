"""TASK-023 archive-only historical recalculation, no raw data or old entrypoints."""
import csv, hashlib, io, json, math, subprocess
from pathlib import Path
from statistics import mean
PARENT="b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/backbones_baselines/archive"
E3="results/complementary_phases/e3-v1/"
T="results/pairing_attribution/run-v1/"
C="Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split()
M="A B P C20 R20 B40".split()
N=dict(zip(M,[10,20,20,20,20,40]))
sources={}
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p):
    b=subprocess.check_output(["git","show",PARENT+":"+p],cwd=ROOT)
    sources[p]=sha(b)
    return b.decode("utf-8-sig")
def rows(p): return list(csv.DictReader(io.StringIO(read(p))))
def j(p): return json.loads(read(p))
def idx(rs,*ks):
    result={tuple(r[k] for k in ks):r for r in rs}
    assert len(result)==len(rs),ks
    return result
def eq(a,b): assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def pct(r,k): return float(r[k])*100
def out(p,rs):
    with (OUT/p).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator="\n");w.writeheader();w.writerows(rs)
def dump(p,v): (OUT/p).write_text(json.dumps(v,indent=2,sort_keys=True)+"\n")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources.clear()
    points=idx(rows(E3+"points.csv"),"category","method")
    fixed=idx(rows(E3+"fixed.csv"),"category","method")
    s=j(E3+"summary.json")
    core=idx(rows("results/core_validation/ap-percent.csv"),"category")
    pop=idx(rows("results/core_validation/objects.csv"),"category")
    ce=idx(rows("results/core_validation/ap-effects.csv"),"contrast")
    p2=idx(rows("results/real_defect_evaluation/historical.csv"),"category","reference")
    d=idx(rows("results/ap_diagnosis/crosscheck.csv"),"category","method")
    ap20=idx(rows(T+"ap_points.csv"),"category")
    tr=idx(rows(T+"transfer_classes.csv"),"stage","subset","metric","category")
    ts=idx(rows(T+"transfer_summary.csv"),"stage","subset","metric")
    fp=idx([r for r in rows(T+"fp_fixed_points.csv") if r["aggregation"]=="category"],"category","method")
    fpn=idx([r for r in rows(T+"fp_near.csv") if r["aggregation"]=="category"],"category","method","target","radius")
    mse=idx(rows(E3+"mse.csv"),"category","method")
    groups={}
    for r in rows("results/multi_illumination_residual/assignments.csv"):
        if r["method"]=="M234": groups.setdefault((r["category"],r["view_index"]),[]).extend(r["lamps"].split())
    assert len(groups)==120 and all(len(v)==len(set(v))==10 for v in groups.values())
    vit=[];cohort=[];risk=[];near=[];err=[];reg=0; raw_errors={}
    for c in C:
        rs=rows(E3+c+"-objects.csv"); nr=idx(rows(E3+c+"-near.csv"),"method","target","radius")
        a=[r for r in rs if r["method"]=="A"]
        n=sum(r["label"]=="0" for r in a)
        count=dict(category=c,objects=len(a),normal=n,abnormal=len(a)-n,views=sum(r["method"]=="A" for r in rows(E3+c+"-views.csv")),**{k:sum(int(r[k]) for r in a) for k in ["positive","regions","tiny"]})
        for k in ["objects","views","positive","regions","tiny"]:eq(count[k],pop[c,][k])
        cohort.append(count)
        for v in j(E3+c+"-regression.json").values():
            if isinstance(v,list) and len(v)==2 and all(isinstance(t,(int,float)) for t in v):eq(*v);reg+=1
        for m in M:
            p=points[c,m]
            if m in ["A","B","P","B40"]:eq(pct(p,"AP"),core[c,][m])
            eq(pct(p,"AP"),ap20[c,][m+"_AP_pct"])
            vit.append(dict(category=c,method=m,encodings=N[m],pixel_AP_pct=pct(p,"AP"),AUPRO_030_pct=pct(p,"pro30"),AUPRO_005_pct=pct(p,"pro05"),tiny_pct=pct(p,"tiny"),recall_pct=pct(p,"recall")))
            fm="Bcal" if m=="B" else m
            f=fixed[c,fm]; f2=fp[c,fm]; rr=[r for r in rs if r["method"]==m]
            assert len(rr)==len(a) and sum(int(r["positive"]) for r in rr)==count["positive"]
            for k in ["tp","fp"]:eq(sum(int(r[k]) for r in rr),f[k]);eq(f[k],f2[k])
            normal_bg=n*12*224**2; abnormal_bg=(len(a)-n)*12*224**2-count["positive"]
            nf=sum(int(r["fp"]) for r in rr if r["label"]=="0");af=sum(int(r["fp"]) for r in rr if r["label"]=="1")
            eq(nf,f["normal_area"]);eq(100*nf/normal_bg,pct(p,"normal_pixels"))
            risk.append(dict(category=c,method=m,fixed_source=fm,strict_threshold=f2["fixed_strict_cut"],tp=int(f["tp"]),fp=int(f["fp"]),positive=count["positive"],normal_fp=nf,normal_negative=normal_bg,normal_FPR_pct=100*nf/normal_bg,abnormal_fp=af,abnormal_negative=abnormal_bg,abnormal_FPR_pct=100*af/abnormal_bg,normal_alarmed=int(f["normal_alarmed"]),normal_objects=n,normal_domains=int(f["normal_domains"])))
            for t in ["0.5","0.75","0.9"]:
                for rad in ["7","14"]:
                    q=fpn[c,m,t,rad]; old=nr[m,t,rad];eq(q["near_fp"],old["near"]);eq(q["near_negative"],old["denominator"]);eq(q["recall"],old["recall"])
                    near.append(dict(category=c,method=m,target=t,radius=rad,threshold=q["cut"],actual_recall=q["recall"],recall_tp=q["recall_tp"],recall_positive=q["recall_positive"],near_fp=q["near_fp"],near_negative=q["near_negative"],near_FPR_pct=pct(q,"near_fpr")))
            for k in ["pixel","node","background","edge","positive","tail"]:
                v=mse[c,m][k]
                if v or (m=="B40" and k in ("pixel","node")):err.append(dict(category=c,metric=f"{m}_to_B40_{k}_MSE",kind="realized",value=float(v or 0)))
        er=rows(E3+c+"-errors.csv")
        assert len(er)==count["views"]
        raw_errors[c]={k:mean(float(r[k]) for r in er) for k in ["E_C","E_R","E_H","E_V","C20","R20","pixel_C20","pixel_R20","M_C","M_B"]}
        for metric in ["E_C/E_R","E_C/[(E_H+E_V)/2]","C20/R20","pixel_C20/pixel_R20","M_C/M_B"]:
            err.append(dict(category=c,metric=metric,kind="expected" if metric.startswith("E_") else "realized",value=float(tr["e3","all",metric,c]["point"])))
    totals={k:sum(r[k] for r in cohort) for k in cohort[0] if k!="category"}
    assert tuple(totals[k] for k in ["objects","normal","abnormal","views","positive","regions","tiny"])==(699,200,499,8388,88383,5681,5645)
    out("cohort.csv",cohort);out("vitb_class.csv",vit);out("risk_class.csv",risk);out("near_class.csv",near);out("error_class.csv",err)
    metrics=["pixel_AP_pct","AUPRO_030_pct","AUPRO_005_pct","tiny_pct","recall_pct"]
    macro=[];rm=[]
    for m in M:
        rr=[r for r in vit if r["method"]==m]
        macro.append(dict(backbone="ViT-B/14 reg4",method=m,classes=10,encodings=N[m],**{k:mean(r[k] for r in rr) for k in metrics},status="HISTORICAL"))
        macro.append(dict(backbone="ViT-S/14 reg4",method=m,classes=0,encodings=N[m],**dict.fromkeys(metrics,""),status="NA_NOT_ARCHIVED"))
        rr=[r for r in risk if r["method"]==m]
        rm.append(dict(method=m,**{k:sum(r[k] for r in rr) for k in ["tp","fp","positive","normal_fp","normal_negative","abnormal_fp","abnormal_negative","normal_alarmed","normal_objects","normal_domains"]},macro_normal_FPR_pct=mean(r["normal_FPR_pct"] for r in rr),macro_abnormal_FPR_pct=mean(r["abnormal_FPR_pct"] for r in rr)))
    out("backbone_macro.csv",macro);out("risk_macro.csv",rm)
    effects=[];ec=[];loo=[]
    for m,b in [("C20","B"),("C20","B40"),("C20","R20"),("C20","P"),("P","A")]:
        label=m+"-"+b; vals={c:pct(points[c,m],"AP")-pct(points[c,b],"AP") for c in C}
        for c,v in vals.items():
            ec.append(dict(category=c,contrast=label,delta_pp=v))
            loo.append(dict(contrast=label,omitted_class=c,delta_pp=mean(x for k,x in vals.items() if k!=c)))
        val=mean(vals.values());lo=hi=al=ah="";ordinary=adjusted="NA"
        if m=="C20":
            archived=s["comparisons"][b];eq(archived[0],val);lo,hi=archived[1:];ordinary="019 paired 95%, seed 420123"
            if b in ["B","B40","P"]:al,ah=s["main"]["C"+b]["adjusted"][1:];adjusted="019 six-way Bonferroni 99.1667%, NOT 023 97.5%"
        else:
            q=ce[label,];eq(q["delta_pp"],val);al=q["archived_lo_pp"];ah=q["archived_hi_pp"];adjusted="018 core archive 97.5%, different weights"
        effects.append(dict(contrast=label,delta_pp=val,positive=sum(v>0 for v in vals.values()),negative=sum(v<0 for v in vals.values()),ordinary_lo_pp=lo,ordinary_hi_pp=hi,ordinary_interval=ordinary,adjusted_lo_pp=al,adjusted_hi_pp=ah,adjusted_interval=adjusted,new_023_interval="NA_NOT_RESAMPLED"))
    out("ap_effect_class.csv",ec);out("ap_effect_macro.csv",effects);out("ap_leave_one.csv",loo)
    em=[]
    for k in sorted({r["metric"] for r in err}):
        rr=[r for r in err if r["metric"]==k];assert len(rr)==10
        v=mean(r["value"] for r in rr);ci=ts.get(("e3","all",k))
        if ci:
            total={k:mean(raw_errors[c][k] for c in C) for k in raw_errors[C[0]]}
            definitions={"E_C/E_R":("E_C",["E_R"]),"E_C/[(E_H+E_V)/2]":("E_C",["E_H","E_V"]),"C20/R20":("C20",["R20"]),"pixel_C20/pixel_R20":("pixel_C20",["pixel_R20"]),"M_C/M_B":("M_C",["M_B"])}
            num,den=definitions[k]
            v=total[num]/mean(total[d] for d in den)
            eq(v,ci["point"])
        em.append(dict(metric=k,kind=rr[0]["kind"],value=v,ordinary_lo95=ci["lo95"] if ci else "",ordinary_hi95=ci["hi95"] if ci else "",interval_source="020 archived paired" if ci else "NA"))
    out("error_macro.csv",em)
    officials=rows("results/comprehensive_evaluation/tables/official-progress.csv")
    costs=idx(rows("results/comprehensive_evaluation/tables/official-costs.csv"),"category","method")
    official002=rows("results/baselines/metrics/baseline-summary.csv")
    coverage=[];hist=[];au=[];cost=[]
    for c in C:
        for m in M:
            p=points[c,m]
            hist.append(dict(category=c,method=m,provenance="019 historical ViT-B",pixel_AP_pct=pct(p,"AP"),AUPRO_030_pct=pct(p,"pro30"),AUPRO_005_pct=pct(p,"pro05")))
            coverage.append(dict(category=c,method=m,status="HISTORICAL",pixel_AP="AVAILABLE",AUPRO_030="AVAILABLE",AUPRO_005="AVAILABLE"))
        for ref in ["INP-Former","Dinomaly","Dinomaly-stabilized"]:
            h=p2[c,ref];ok=bool(h["Pixel_AP"]);available="AVAILABLE" if ok else "NA"
            coverage.append(dict(category=c,method=ref,status=h["identity"],pixel_AP=available,AUPRO_030=available,AUPRO_005=available))
            if not ok:continue
            assert h["common_mask"]=="True"
            hist.append(dict(category=c,method=ref,provenance="P2 common-mask replay "+h["identity"],pixel_AP_pct=pct(h,"Pixel_AP"),AUPRO_030_pct=pct(h,"AUPRO_030"),AUPRO_005_pct=pct(h,"AUPRO_005")))
            au.append(dict(category=c,method=ref,identity=h["identity"],**{k+"_pct":pct(h,k) for k in ["I_AUROC_archived_score","O_AUROC_archived_score","I_AUROC_adapted_score","O_AUROC_adapted_score"]},status="DO_NOT_MIX_SCORE_DEFINITIONS"))
            if ref=="INP-Former":eq(h["Pixel_AP"],d[c,ref]["sklearn"])
            if ref!="Dinomaly-stabilized":
                rr=[r for r in officials if r["category"]==c and r["method"]==ref and r["status"]=="PASS" and r["identity"]=="OFFICIAL_CLEAN"]
                if rr:
                    assert len(rr)==1
                    q=rr[0];eq(q["AUPRO"],pct(h,"AUPRO_030"));eq(q["I-AUROC"],pct(h,"I_AUROC_archived_score"));eq(q["O-AUROC"],pct(h,"O_AUROC_archived_score"))
                    z=costs[c,ref]
                    cc=dict(source=q["source"],epochs=q["epochs"],iterations=q["iterations"],**{k:z[k] for k in ["train_seconds","raw_image_inference_seconds","weight_file_bytes","optimizer_registered_parameters"]})
                else:
                    model="inpformer" if ref=="INP-Former" else "dinomaly"
                    rr=[r for r in official002 if r["class"]==c and r["model"]==model and r["status"]=="PASS" and r["experiment_identity"]=="OFFICIAL_CLEAN"]
                    assert len(rr)==1,(c,ref,rr)
                    q=rr[0];eq(q["AUPRO_pct"],pct(h,"AUPRO_030"));eq(q["I-AUROC_pct"],pct(h,"I_AUROC_archived_score"));eq(q["O-AUROC_pct"],pct(h,"O_AUROC_archived_score"))
                    cc=dict(source="TASK-002 local",epochs=q["epochs"],iterations=q["iterations"],train_seconds=q["train_seconds"],raw_image_inference_seconds=q["inference_seconds"],weight_file_bytes=q["weight_bytes"],optimizer_registered_parameters=q["parameters"])
                cost.append(dict(category=c,method=ref,**cc,status="HISTORICAL_DIFFERENT_PROTOCOL_NOT_021"))
        for ref in ["ViT-S "+m for m in M]+["PatchCore","AnomalyDINO","M2AD original comparison absent"]:
            coverage.append(dict(category=c,method=ref,status="NA_NOT_IN_ARCHIVE",pixel_AP="NA",AUPRO_030="NA",AUPRO_005="NA"))
    assert [sum(r["method"]==k for r in hist) for k in ["INP-Former","Dinomaly","Dinomaly-stabilized"]]==[10,9,1]
    out("coverage.csv",coverage);out("comparable_class.csv",hist);out("historical_auroc_separate.csv",au);out("historical_cost_separate.csv",cost)
    common=[]
    for scope,cs,ms in [("all10_original",C,M+["INP-Former"]),("common9_original",[c for c in C if c!="Doll"],M+["INP-Former","Dinomaly"]),("Doll_stabilized_only",["Doll"],["Dinomaly-stabilized"]),("all10_mixed_stabilized_alternative",C,["Dinomaly mixed original+stabilized"])]:
        for m in ms:
            rr=[r for r in hist if r["category"] in cs and (r["method"]==m or (m.startswith("Dinomaly mixed") and r["method"] in ["Dinomaly","Dinomaly-stabilized"]))]
            assert len(rr)==len(cs) and {r["category"] for r in rr}==set(cs)
            common.append(dict(scope=scope,method=m,classes=len(cs),categories=";".join(cs),**{k:mean(r[k] for r in rr) for k in metrics[:3]}))
    out("common_support.csv",common)
    dump("checks.json",dict(status="ARCHIVE_ONLY_PASS",parent=PARENT,cohort=totals,regression_pairs=reg,M234_groups=len(groups),INP_009A_parity_classes=10,original_Dinomaly_classes=9,original_INP_classes=10,stabilized_Doll_classes=1,archive_new_test_attempts=0,ViT_S_archive="NA",note="Historical scores only. B fixed point Bcal. No new bootstrap or cross-backbone interaction."))
    figure("backbone-effects.svg","Pixel AP difference (percentage points)",[(r["contrast"],r["delta_pp"]) for r in effects],2.5)
    select=["E_C/E_R","E_C/[(E_H+E_V)/2]","M_C/M_B","C20/R20","pixel_C20/pixel_R20"]
    figure("backbone-errors.svg","Expected and realized error ratios (lower is better)",[(k,next(r["value"] for r in em if r["metric"]==k)) for k in select],1)
    dump("manifest.json",dict(parent=PARENT,source_sha256=sources,output_sha256={p.name:sha(p.read_bytes()) for p in sorted(OUT.iterdir()) if p.name!="manifest.json"},note="Immutable public Git blobs, timestamps omitted"))
def figure(name,title,rs,scale):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="360" viewBox="0 0 860 360">','<rect width="860" height="360" fill="white"/>',f'<text x="20" y="35" font-family="sans-serif" font-size="21">{title}</text>','<text x="20" y="61" font-family="sans-serif" font-size="13">ViT-B/14 reg4 historical archive | ViT-S/14 reg4 NA</text>']
    for i,(label,v) in enumerate(rs):
        y=100+43*i
        svg.extend([f'<text x="20" y="{y}" font-family="sans-serif" font-size="14">{label}</text>',f'<rect x="295" y="{y-15}" width="{abs(v)/scale*470:.3f}" height="19" fill="#326e91"/>',f'<text x="780" y="{y}" font-family="sans-serif" font-size="13">{v:.5f}</text>'])
    (OUT/name).write_text("\n".join(svg+["</svg>"])+"\n")
if __name__=="__main__":main()
