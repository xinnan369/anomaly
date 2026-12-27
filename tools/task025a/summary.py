"""Aggregate-only publisher. Rows with unavailable arms are never averaged as a complete macro."""
from pathlib import Path
import csv, json, math, platform
import numpy as np
from core import tied_curve, at95_draw, paired_weights, rates, interval, require, RULES
from run import CFG, CLS, METHODS, HERE, read, write, sha, utc
import scipy

HDR=json.loads((HERE/"expected_headers.json").read_text(encoding="utf-8"))


def clean(x):
    if x is None or (isinstance(x,(float,np.floating)) and np.isnan(x)):return "NA"
    if isinstance(x,(float,np.floating)) and np.isinf(x):return "+INF"
    return x


def emit(path, name, rows):
    with (path/(name+".csv")).open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=HDR[name],lineterminator="\n");w.writeheader()
        for row in rows:
            require(set(row)==set(HDR[name]),"table schema "+name)
            w.writerow({k:clean(v) for k,v in row.items()})


def ratio(x,y):return x/y if y else float("nan")


def avg(rows,key):
    return float(np.mean([r[key] for r in rows])) if len(rows)==len(CLS) else float("nan")


def summarize(args):
    folder,op=Path(args.private),Path(args.output);op.mkdir(parents=True,exist_ok=True)
    rec=read(args.calibration); require(rec["protocol_sha256"]==sha(HERE/"protocol.json"),"calibration freeze mismatch")
    draws,seed=CFG["parameters"]["bootstrap"],CFG["parameters"]["seed"]
    trees=np.random.SeedSequence(seed).spawn(len(CLS))
    tab={k:[] for k in HDR}; contrasts={};consts={};allbytes=0
    for ci,c in enumerate(CLS):
        data=read(folder/(c+".json"));require(data["calibration_receipt_sha256"]==sha(args.calibration),"calibration chronology")
        y=np.asarray(data["labels"],int); n0,n1=int((y==0).sum()),int(y.sum())
        w=paired_weights(y,np.random.default_rng(trees[ci]),draws)
        for m in METHODS:
            status=data["status"][m]; tab["availability"].append(dict(category=c,method=m,status=status,N=data["mask_status"]["N"],H=data["mask_status"]["H"]))
            if status!="PASS":continue
            r=data["methods"][m];S=np.asarray(r["scores"],float);allbytes+=r["bytes"]
            nn,al,fp,npx=r["original"]
            tab["baseline"].append(dict(category=c,method=m,normal_objects=nn,normal_alerts=al,normal_alert_rate=al/nn,normal_pixels=npx,alarm_pixels=fp,normal_pixel_fpr=fp/npx,historical_match=True))
            samples={}; estimates={}
            for ri,rule in enumerate(RULES):
                x=S[:,ri];area,ap,points=tied_curve(x,y)
                opts={mode:(t,x>=t,"curve_ge",b) for mode,(t,*_,b) in points.items()}
                if ri==0:opts["D0_original"]=(1.,x>1,"fixed_gt",False)
                if rec["methods"][m]["status"]=="FIXED":
                    tv=rec["methods"][m]["thresholds"][ri];opts["A3"]=(tv,x>tv,"fixed_gt",False)
                for mode,(th,pick,comp,deg) in opts.items():
                    TP=int(np.sum(pick*y)); FP=int(np.sum(pick*(1-y)))
                    tab["operating_points"].append(dict(category=c,method=m,rule=rule,mode=mode,comparison=comp,threshold=float(th),
                        auroc=area,ap=ap,normal=n0,abnormal=n1,tp=TP,fp=FP,fn=n1-TP,tn=n0-FP,recall=TP/n1,fpr=FP/n0,fpr_resolution=1/n0,all_selected_zero_tie=deg))
                    if mode=="R95":bp=at95_draw(x,y,w)
                    elif comp=="fixed_gt":bp=pick[None,:]
                    else:bp=None
                    if bp is not None:
                        v=rates(y,bp,w)
                        for mk,obs in [("fpr",FP/n0),("recall",TP/n1)]:
                            if mode=="R95":
                                samples[rule,"-",mk]=v[mk];estimates[rule,"-",mk]=obs
                            else: consts.setdefault((m,rule,mode,"-",mk),[]).append((c,obs,v[mk]))
                    if mode not in ("R95","A3","D0_original"):continue
                    for mask,vals in data["masks"].items():
                        a=np.asarray(vals,int);gt,tiny=a.T
                        only=((gt>0)&(gt==tiny)&(y==1));hit=np.asarray(r["hits"][mask],int)
                        require(np.all(hit<=tiny),"wrong localized denominator")
                        ot=int(only.sum()); oa=int(np.sum(only*pick));tr=int(tiny.sum());ht=int(np.sum(hit*pick))
                        tab["tiny"].append(dict(category=c,mask=mask,method=m,rule=rule,mode=mode,abnormal=n1,empty_abnormal=int(((gt==0)&(y==1)).sum()),
                          only_tiny=ot,only_tiny_alerts=oa,only_tiny_recall=ratio(oa,ot),tiny_regions=tr,joint_hits=ht,joint_hit_rate=ratio(ht,tr)))
                        v=rates(y,bp,w,only,tiny,hit)
                        for mk,obs in [("tiny_only",ratio(oa,ot)),("tiny_joint",ratio(ht,tr))]:
                            if mode=="R95":
                                samples[rule,mask,mk]=v[mk];estimates[rule,mask,mk]=obs
                            else: consts.setdefault((m,rule,mode,mask,mk),[]).append((c,obs,v[mk]))
            for mask,mk in [(v,k) for rr,v,k in estimates if rr=="D3" and k!="recall"]:
                val=estimates["D3",mask,mk]-estimates["D0",mask,mk]
                vec=samples["D3",mask,mk]-samples["D0",mask,mk]
                tab["class_deltas"].append(dict(category=c,method=m,mask=mask,metric=mk,D3_minus_D0=val))
                contrasts.setdefault((m,mask,mk),[]).append((c,val,vec))
    def group(rows,keys):
        d={}
        for r in rows:d.setdefault(tuple(r[k] for k in keys),[]).append(r)
        return d
    for (m,rule,mode),rows in group(tab["operating_points"],["method","rule","mode"]).items():
        tab["macro"].append(dict(method=m,rule=rule,mode=mode,classes=len(rows),macro_auroc=avg(rows,"auroc"),macro_ap=avg(rows,"ap"),
          macro_recall=avg(rows,"recall"),macro_fpr=avg(rows,"fpr"),zero_tie_classes=sum(r["all_selected_zero_tie"] for r in rows),
          **{k:sum(r[k] for r in rows) for k in ("tp","fp","fn","tn")}))
    for (v,m,rule,mode),rows in group(tab["tiny"],["mask","method","rule","mode"]).items():
        s={k:sum(r[k] for r in rows) for k in ("abnormal","empty_abnormal","only_tiny","only_tiny_alerts","tiny_regions","joint_hits")}
        tab["tiny_macro"].append(dict(mask=v,method=m,rule=rule,mode=mode,classes=len(rows),**s,
           macro_only_tiny_recall=avg(rows,"only_tiny_recall"),pooled_only_tiny_recall=ratio(s["only_tiny_alerts"],s["only_tiny"]),
           macro_joint_hit_rate=avg(rows,"joint_hit_rate"),pooled_joint_hit_rate=ratio(s["joint_hits"],s["tiny_regions"])))
    def cifn(vals):
        if len(vals)!=len(CLS):return None,(None,None,draws)
        return float(np.mean([a[1] for a in vals])),interval(np.mean(np.stack([a[2] for a in vals]),axis=0))
    for (m,v,k),vals in contrasts.items():
        point,(lo,hi,bad)=cifn(vals);pts=np.array([a[1] for a in vals])
        dec="DESCRIPTIVE"
        if m=="C20" and k=="fpr":
            dec=("NOT_EVALUABLE" if hi is None else ("LOWER_FPR_EVIDENCE" if hi<0 else "LOWER_FPR_NOT_ESTABLISHED"))
        tab["paired_ci"].append(dict(method=m,mask=v,metric=k,contrast="D3-D0 at own class R95",classes=len(vals),point=point,
           lower95=lo,upper95=hi,undefined=bad,negative_classes=int(np.sum(pts<0)),equal_classes=int(np.sum(pts==0)),positive_classes=int(np.sum(pts>0)),decision=dec))
    for (m,rule,mode,v,k),vals in consts.items():
        point,(lo,hi,bad)=cifn(vals)
        tab["fixed_ci"].append(dict(method=m,rule=rule,mode=mode,mask=v,metric=k,classes=len(vals),point=point,lower95=lo,upper95=hi,undefined=bad))
    for name,rows in tab.items():emit(op,name,rows)
    write(op/"run_receipt.json",{"schema":"025a-aggregate-v1","finished_utc":utc(),"python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"processor":"CPU","rows":{k:len(v) for k,v in tab.items()},"data_file_bytes":allbytes,
        "seed":seed,"replicates":draws,"code_sha256":{n:sha(HERE/n) for n in ["run.py","core.py","summary.py","protocol.json","expected_headers.json"]},
        "calibration_receipt_sha256":sha(args.calibration),"new_model_calls":0,"historical_entrypoint_calls":0,
        "interpretation":"Seen-cohort post-hoc. No independent domain or production claim."})
    chart(op/"paired-differences.svg",tab["paired_ci"])


def chart(dest,rows):
    import html
    rows=[r for r in rows if r["method"]=="C20" and r["lower95"] is not None]
    b=max([5.]+[abs(100*r[k]) for r in rows for k in ["lower95","upper95","point"] if np.isfinite(r[k])])*1.18
    left,right=240,620
    xx=lambda v:(left+right)/2+v/b*(right-left)/2
    h=120+36*len(rows)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 {h}"><title>ViT-S C20, D3 minus D0: paired percentage-point differences at 95% recall</title><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="13" fill="#17283a">',
         '<text x="14" y="24" font-size="17">C20: D3 minus D0 on the seen cohort</text><text x="14" y="45">Equal-class differences (percentage points), paired 95% percentile intervals</text>',
         f'<path d="M{xx(0)} 56 V{h-32}" stroke="#999" stroke-dasharray="4 3"/>']
    for i,r in enumerate(rows):
        y=72+36*i;l,p,u=[100*r[k] for k in ["lower95","point","upper95"]]
        nm={"fpr":"Normal-object FPR (primary)","tiny_only":"Tiny-only object recall","tiny_joint":"Joint tiny-region hit"}[r["metric"]]
        nm+=(" / "+r["mask"] if r["mask"]!="-" else "")
        svg.append(f'<text x="14" y="{y+5}">{html.escape(nm)}</text><path d="M{xx(l):.2f} {y}H{xx(u):.2f} M{xx(l):.2f} {y-4}v8 M{xx(u):.2f} {y-4}v8" stroke="#29688a" stroke-width="2"/><circle cx="{xx(p):.2f}" cy="{y}" r="4" fill="#d15b32"/><text x="633" y="{y+5}">{p:+.2f} [{l:+.2f}, {u:+.2f}]</text>')
    svg.extend([f'<text x="{xx(0)-3:.0f}" y="{h-15}">0</text></g></svg>'])
    with dest.open("x",encoding="utf-8") as f:f.write("\n".join(svg)+"\n")
