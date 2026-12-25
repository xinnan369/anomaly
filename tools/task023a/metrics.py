"""TASK-023A: post-hoc paired summaries, independent of data access."""
import numpy as np

PRIMARY=("B","B40")
METHODS=("A","B","P","C20","R20","B40")
CONTRAST=(("C20","B"),("C20","B40"),("C20","R20"),("C20","P"),("P","A"))

def has(x,msg):
    if not x: raise ValueError(msg)

def integer_labels(x):
    return isinstance(x,list) and all(type(i) is int and i in (0,1) for i in x)

def finite(x):
    return float(x) if np.isfinite(x) else None

def delta_row(d,classes,adjust=False):
    """d: class x [observed, 10000 shared draw rows], in percentage points."""
    d=np.asarray(d,dtype=np.float64)
    has(d.ndim==2 and len(d)==len(classes) and len(d)>0 and d.shape[1]>=2,"paired shape")
    z=d.mean(0)
    interval=lambda cuts: np.quantile(z[1:],cuts,method="linear").tolist() if np.isfinite(z[1:]).all() else None
    return dict(point_pp=finite(z[0]),ordinary95=interval([.025,.975]),adjusted97_5=interval([.0125,.9875]) if adjust else None,
                positive_classes=int(np.sum(d[:,0]>0)) if np.isfinite(d[:,0]).all() else None,
                per_class_pp={c:finite(v) for c,v in zip(classes,d[:,0])},
                leave_one_pp={c:finite(np.delete(d[:,0],i).mean()) if len(d)>1 else None for i,c in enumerate(classes)})

def paired_summary(draws):
    """Every mask/method uses exactly the same class-specific specimen-weight array."""
    avail=list(draws);has(bool(avail) and all(z in ("H","N") for z in avail),"available scope")
    classes=sorted(draws[avail[0]])
    has(all(sorted(draws[z])==classes for z in avail),"class alignment")
    out={"masks":{},"difference_in_differences":{}}
    for z in avail:
        dm=draws[z]; mo={}
        for m in METHODS:
            a=np.stack([dm[c][m] for c in classes]).mean(0)
            mo[m]=dict(AP=finite(a[0]),ordinary95=np.quantile(a[1:],[.025,.975],method="linear").tolist() if np.isfinite(a[1:]).all() else None)
        rows={}
        for l,r in CONTRAST:
            d=np.stack([(dm[c][l]-dm[c][r])*100 for c in classes])
            t=delta_row(d,classes,r in PRIMARY and l=="C20"); ci=t["adjusted97_5"]
            if (l,r) in CONTRAST[:2] and ci is not None and t["point_pp"] is not None and t["positive_classes"] is not None:
                if r=="B":
                    t["criteria"]={"point_at_least_0.20":t["point_pp"]>=.2,"adjusted_lower_positive":ci[0]>0,"seven_positive_classes":t["positive_classes"]>=7}
                else:
                    t["criteria"]={"adjusted_lower_above_minus_0.20":ci[0]>-.2}
                t["verdict"]="PASS" if all(t["criteria"].values()) else "NOT_MET"
            else:
                t["verdict"]="DESCRIPTIVE" if (l,r) not in CONTRAST[:2] else "INCONCLUSIVE_UNDEFINED"
            rows[l+"-"+r]=t
        out["masks"][z]={"macro_methods":mo,"paired_contrasts":rows}
    if set(avail)=={"H","N"}:
        for r in PRIMARY:
            d=np.stack([((draws["N"][c]["C20"]-draws["N"][c][r])-(draws["H"][c]["C20"]-draws["H"][c][r]))*100 for c in classes])
            out["difference_in_differences"][f"(C20-{r})N-(C20-{r})H"]=delta_row(d,classes,True)
    else:out["difference_in_differences"]={"status":"NA_ONLY_ONE_TEN_CLASS_MASK_VERIFIED"}
    return out

def area_identity(a,p,cuta,cutp):
    has(a.shape==p.shape,"P/A shape")
    counts=[(int((x>cuta).sum()),int((y>cutp).sum())) for x,y in zip(a,p,strict=True)]
    diffs=[y-x for x,y in counts]
    return {"objects":len(counts),"matches":sum(k==0 for k in diffs),"max_abs_pixel_delta":max(map(abs,diffs),default=0),
            "A_alarm_pixels":sum(x for x,_ in counts),"P_alarm_pixels":sum(y for _,y in counts)}

def mask_differences(a,b):
    has(a.shape==b.shape and a.dtype==b.dtype==np.bool_,"H/N shape")
    x={"intersection":0,"union":0,"H_only":0,"N_only":0,"different_views":0,"empty_H_nonempty_N":0,"empty_N_nonempty_H":0}
    for ha,nb in zip(a,b,strict=True):
        x["intersection"]+=int((ha&nb).sum());x["union"]+=int((ha|nb).sum())
        x["H_only"]+=int((ha&~nb).sum());x["N_only"]+=int((~ha&nb).sum())
        x["different_views"]+=int(np.any(ha!=nb,axis=(1,2)).sum())
        hh=np.any(ha,axis=(1,2));nn=np.any(nb,axis=(1,2))
        x["empty_H_nonempty_N"]+=int((~hh&nn).sum());x["empty_N_nonempty_H"]+=int((hh&~nn).sum())
    x["symmetric_difference"]=x["H_only"]+x["N_only"]
    return x
