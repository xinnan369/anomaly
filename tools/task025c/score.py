"""TASK-025C exact CPU metrics; consumes only a verified, sealed scoring cohort.

No dataset, weights, model or network access occurs here. Caller owns label
custody, manifest checks and sealing. All arrays remain private; return aggregate
tables only.  AP uses complete tied groups with unit physical-item weights.
"""
import math
import numpy as np
from scipy import ndimage as ndi

CLASSES = ("gear", "screw")
METHODS = ("A", "B", "R", "C", "Full", "P")
GROUPS = {4: 3, 6: 2, 8: 3, 12: 1}
RULES = ("D0", "D1", "D2", "D3")
SEED = 420253
DRAWS = 10000
S8 = np.ones((3, 3), dtype=bool)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def ratio(a, b):
    return float(a / b) if b else None


def finite(value):
    return float(value) if np.isfinite(value) else None


def as_views(a):
    a = np.asarray(a)
    require(a.ndim in (3, 4), "expected item/(view)/height/width")
    return a[:, None] if a.ndim == 3 else a


def calibrate(cal_maps, *, synthetic=False):
    """Normal classes/methods only. Six per-item P99, outer P95; both higher."""
    a = as_views(cal_maps)
    require(len(a) == 6 or synthetic and len(a) > 0, "calibration population")
    require(np.isfinite(a).all(), "non-finite calibration")
    levels = np.quantile(a.reshape(len(a), -1), .99, axis=1, method="higher")
    t = float(np.quantile(levels, .95, method="higher"))
    require(np.isfinite(t) and t > 0, "nonpositive frozen threshold")
    return t


def stratified_weights(y, rng, draws):
    y = np.asarray(y)
    require(y.ndim == 1 and set(y.tolist()) == {0, 1}, "both strata required")
    w = np.empty((draws + 1, len(y)), dtype=np.int64)
    w[0] = 1
    for label in (0, 1):
        ix = np.flatnonzero(y == label)
        w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=draws)
    return w


def ap_tables(x, m):
    """Keys with positive pixels only; negative-only keys add no recall.

    At each positive key, total gives the number of ALL pixels at or above
    that key. Each positive key is an entire tied score group.
    """
    x, m = as_views(x), as_views(m)
    require(x.shape == m.shape and m.dtype == bool and np.isfinite(x).all(),
            "AP map/mask mismatch or nonfinite input")
    keys = np.unique(x[m])
    positives = np.zeros((len(x), len(keys)), dtype=np.float64)
    total = np.zeros_like(positives)
    if not len(keys):
        return positives, total
    for j, (a, b) in enumerate(zip(x, m)):
        ids = np.searchsorted(keys, a.ravel(), side="right")
        counts = np.bincount(ids, minlength=len(keys) + 1)
        total[j] = np.cumsum(counts[:0:-1])
        positives[j] = np.bincount(np.searchsorted(keys, a[b]), minlength=len(keys))[::-1]
    return positives, total


def ap_draws(pos, total, w):
    """Recompute noninterpolated AP for each paired bootstrap draw exactly."""
    require(pos.shape == total.shape and w.ndim == 2 and w.shape[1] == len(pos),
            "invalid AP weights")
    require((w >= 0).all() and np.equal(w, np.floor(w)).all(), "non-integral weights")
    if not pos.shape[1]:
        return np.full(len(w), np.nan)
    require(float(total.max(initial=0))*float(w.sum(1).max(initial=0)) < 2**53,
            "integer precision limit")
    # Bounded intermediate memory. 32x <= 128 MiB per tensor.
    block = max(1, min(32, 16_000_000 // pos.shape[1]))
    out = []
    for a in range(0, len(w), block):
        b = w[a:a+block].astype(np.float64, copy=False)
        p, t = b@pos, b@total
        c = np.cumsum(p, axis=1)
        n = (p * c / np.maximum(t, 1)).sum(1)
        out.append(np.divide(n, c[:, -1], out=np.full(len(b), np.nan), where=c[:, -1] > 0))
    return np.concatenate(out)


def ap(x, m):
    p, t = ap_tables(x, m)
    return finite(ap_draws(p, t, np.ones((1, len(p)), dtype=np.int64))[0])


def intervals(a):
    a = np.asarray(a, dtype=float)
    z = a[np.isfinite(a)]
    return dict(ordinary95=np.quantile(z, [.025, .975], method="linear").tolist() if len(z) else None,
                adjusted97_5=np.quantile(z, [.0125, .9875], method="linear").tolist() if len(z) else None,
                undefined=int(len(a) - len(z)))


def primary(cohort, *, draws=DRAWS, synthetic=False):
    require(tuple(sorted(cohort)) == CLASSES, "both frozen categories mandatory")
    require(draws == DRAWS or synthetic and draws > 0, "frozen bootstrap size")
    vectors = {}
    parents = np.random.SeedSequence(SEED).spawn(len(CLASSES))
    for c, child in zip(CLASSES, parents):
        row = cohort[c]
        y, m = checked_population(row, synthetic)
        w = stratified_weights(y, np.random.Generator(np.random.PCG64(child)), draws)
        vectors[c] = {}
        for k in ("B", "C", "Full"):
            x = row["predictions"][6][0][k]
            vectors[c][k] = ap_draws(*ap_tables(x, m), w)
    return primary_summary(vectors, draws)


def primary_summary(vectors, draws):
    rows = {}
    for right in ("B", "Full"):
        delta = np.stack([(vectors[c]["C"]-vectors[c][right])*100 for c in CLASSES])
        macro = delta.mean(0)
        point = finite(macro[0])
        row = dict(point_pp=point,
                   class_delta_pp={c:finite(delta[i,0]) for i,c in enumerate(CLASSES)},
                   positive_classes=int((delta[:,0]>0).sum()),
                   **intervals(macro[1:]))
        verdict = "INCONCLUSIVE_UNDEFINED"
        if row["undefined"] == 0 and point is not None:
            lb = row["adjusted97_5"][0]
            ok = point>=.20 and lb>0 and row["positive_classes"]==2 if right=="B" else lb>-.20
            verdict = "PASS" if ok else "NOT_ESTABLISHED"
        row["verdict"] = verdict
        rows["C-"+right] = row
    return dict(seed=SEED, draws=draws, primary_group=0, lamps=6,
                class_ap={c:{k:finite(v[0]) for k,v in vectors[c].items()} for c in CLASSES},
                contrasts=rows)


def checked_population(row, synthetic):
    y = np.asarray(row["labels"])
    m = as_views(row["masks"])
    require(y.ndim == 1 and len(y) == len(m) and set(y.tolist()) == {0,1},
            "mask/label population")
    require(m.dtype == bool and not m[y==0].any(), "normal with positive mask")
    require(synthetic or (m.shape==(38,1,224,224) and (y==0).sum()==19 and (y==1).sum()==19),
            "actual CSEM-MISD cohort must contain exactly 19+19 and one view per class")
    return y.astype(np.int64), m


def region_index(m):
    regions, tiny, masks = [], [], []
    for item in m:
        own=[]
        for b in item:
            labels, n = ndi.label(b, structure=S8)
            areas = np.bincount(labels.ravel(), minlength=n+1)[1:]
            own.append((labels, areas))
        regions.append(sum(len(a) for _, a in own))
        tiny.append(sum(int((a<196).sum()) for _, a in own))
        masks.append(own)
    return np.array(regions), np.array(tiny), masks


def population(y, m):
    r, t, _ = region_index(m)
    return dict(n=len(y), normal=int((y==0).sum()), abnormal=int(y.sum()),
                views=int(m.shape[0]*m.shape[1]), pixels=int(m.size),
                positive=int(m.sum()), regions=int(r.sum()), tiny=int(t.sum()),
                empty_abnormal_items=int(((r==0)&(y==1)).sum()),
                tiny_only_items=int(((r>0)&(r==t)&(y==1)).sum()))


def aupro(x, m):
    """Exact tied-score PRO/FPR trapezoidal integral to fixed alpha.

    Each region contributes equal total weight, background pooled by pixel.
    Distinct from historical ADEval histogram-based approximation; no
    numerical comparability claim. Linear interpolation is used ONLY for
    AUPRO integral at cap, never for object operating points.
    """
    x, m = as_views(x), as_views(m)
    require(x.shape==m.shape and np.isfinite(x).all() and m.dtype==bool,"AUPRO input")
    weight=np.zeros(x.shape, dtype=np.float64)
    regions=0
    for i in range(len(m)):
        for j,b in enumerate(m[i]):
            lab,n=ndi.label(b, structure=S8)
            areas=np.bincount(lab.ravel(),minlength=n+1)[1:]
            if n:
                weight[i,j][b]=1.0/areas[lab[b]-1]
            regions+=n
    nbg=int((~m).sum())
    if not regions or not nbg:
        return {"AUPRO30":None,"AUPRO05":None,
                "aupro_status":"UNDEFINED_NO_DEFECT_REGION_OR_BACKGROUND"}
    s=x.ravel().astype(np.float64, copy=False)
    order=np.argsort(-s,kind="stable")
    s=s[order]
    ends=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
    F=np.r_[0,np.cumsum((~m).ravel()[order], dtype=np.int64)[ends]/nbg]
    T=np.r_[0,np.cumsum(weight.ravel()[order],dtype=np.float64)[ends]/regions]
    # numerically clamp accumulated soft area at endpoints without altering knots.
    T=np.clip(T,0.,1.)
    def capped(cap):
        idx=int(np.searchsorted(F,cap,side="right"))
        xx,yy=F[:idx],T[:idx]
        if xx[-1]<cap:
            require(idx<len(F),"AUPRO endpoint")
            y=yy[-1]+(T[idx]-yy[-1])*(cap-xx[-1])/(F[idx]-xx[-1])
            xx=np.r_[xx,cap];yy=np.r_[yy,y]
        return float(np.sum(np.diff(xx)*(yy[:-1]+yy[1:])/2)/cap)
    return {"AUPRO30":capped(.30),"AUPRO05":capped(.05),
            "aupro_status":"EXACT_TIED_8_CONNECTED_PRO_TRAPEZOID_NOT_ADEVAL_50BIN"}


def view_scores(a, t):
    """Direct port of TASK-025A D0-D3 (max/49-top/area/mass)."""
    require(a.ndim==2 and a.size>=49 and np.isfinite(a).all() and np.isfinite(t) and t>0,
            "invalid view or threshold")
    z=a.astype(np.float64)/t
    hot=z>1
    require(np.array_equal(hot,a.astype(np.float64)>t), "strict threshold predicate changed")
    f=z.ravel()
    top=np.partition(f,f.size-49)[-49:]
    area=mass=0
    if hot.any():
        labels,n=ndi.label(hot,structure=S8)
        ix=labels[hot]
        area=int(np.bincount(ix,minlength=n+1)[1:].max())
        mass=float(np.bincount(ix,weights=z[hot]-1,minlength=n+1)[1:].max())
    return np.array((f.max(),top.mean(),area,mass),dtype=np.float64),hot


def tied_curve(scores,y):
    x=np.asarray(scores,float); y=np.asarray(y,int)
    require(x.shape==y.shape and np.isfinite(x).all() and set(y.tolist())=={0,1},"object curve input")
    order=np.argsort(-x,kind="stable")
    sx,sy=x[order],y[order]
    ends=np.flatnonzero(np.r_[sx[:-1]!=sx[1:],True])
    pos,neg=int(y.sum()),int(len(y)-y.sum())
    tp=np.r_[0,np.cumsum(sy)[ends]];fp=np.r_[0,np.cumsum(1-sy)[ends]]
    th=np.r_[np.inf,sx[ends]]
    T,F=tp/pos,fp/neg
    roc=float(np.sum(np.diff(F)*(T[:-1]+T[1:])/2))
    apv=float(np.sum(np.diff(T)*tp[1:]/(tp[1:]+fp[1:])))
    points={"R95":int(np.flatnonzero(100*tp>=95*pos)[0])}
    for cap,name in ((5,"F05"),(1,"F01")):
        ok=np.flatnonzero(100*fp<=cap*neg)
        points[name]=int(ok[np.argmax(tp[ok])])
    return roc,apv, {name:dict(threshold=finite(th[i]),not_selected_endpoint=bool(i==0),
                               tp=int(tp[i]),fp=int(fp[i]),fn=int(pos-tp[i]),tn=int(neg-fp[i]),
                               recall=float(T[i]),fpr=float(F[i]),
                               all_selected_zero_tie=bool(i==len(tp)-1 and th[i]==0))
                     for name,i in points.items()}


def risks_and_objects(x,m,y,cut,*,weights=None,bootstrap_out=None):
    r,t,regs=region_index(m)
    s=np.empty((len(m),m.shape[1],4),dtype=np.float64)
    hot=np.zeros(m.shape,dtype=bool)
    for i,item in enumerate(x):
        for j,a in enumerate(item):
            s[i,j],hot[i,j]=view_scores(a,cut)
    positives=int(m.sum())
    risk={"pixel_threshold":float(cut),"foreground_tp":int((hot&m).sum()),"foreground_pixels":positives,
          "regions":int(r.sum()),"tiny_regions":int(t.sum())}
    risk["foreground_recall"]=ratio(risk["foreground_tp"],positives)
    for label,prefix in ((0,"normal"),(1,"abnormal")):
        bg=~m[y==label];count=int(bg.sum());fp=int((hot[y==label]&bg).sum())
        risk.update({prefix+"_background_pixels":count,prefix+"_background_fp":fp,prefix+"_background_fpr":ratio(fp,count)})
    region_pro=tiny_pro=0.
    region_hits=tiny_hits=0
    tiny_view=np.zeros(m.shape[:2],dtype=np.int64)
    for i,rv in enumerate(regs):
        for j,(labels,areas) in enumerate(rv):
            if not len(areas):continue
            hits=np.bincount(labels[hot[i,j]],minlength=len(areas)+1)[1:]
            tiny=areas<196
            region_hits+=int((hits>0).sum())
            tiny_hits+=int((hits[tiny]>0).sum())
            region_pro+=float((hits/areas).sum())
            tiny_pro+=float((hits[tiny]/areas[tiny]).sum())
            tiny_view[i,j]=int((hits[tiny]>0).sum())
    risk.update(region_hits=region_hits,tiny_hits=tiny_hits,
                PRO=ratio(region_pro,r.sum()),tiny_PRO=ratio(tiny_pro,t.sum()),
                region_recall=ratio(region_hits,r.sum()),tiny_region_recall=ratio(tiny_hits,t.sum()))
    result={}
    samples={}
    only=(r>0)&(r==t)&(y==1)
    nneg=int((y==0).sum())
    for ri,rule in enumerate(RULES):
        xobj=s[:,:,ri].max(1)
        roc,apv,points=tied_curve(xobj,y)
        if rule=="D0":
            pick=xobj>1
            points["fixed_D0_gt1"]=dict(threshold=1.,not_selected_endpoint=False,
                    tp=int((pick&(y==1)).sum()),fp=int((pick&(y==0)).sum()),
                    fn=int((~pick&(y==1)).sum()),tn=int((~pick&(y==0)).sum()),
                    recall=float(pick[y==1].mean()),fpr=float(pick[y==0].mean()),all_selected_zero_tie=False)
        for name,point in points.items():
            if point["not_selected_endpoint"]:
                pview=np.zeros(s.shape[:2],bool)
            elif name=="fixed_D0_gt1":
                pview=s[:,:,ri]>1
            else:
                pview=s[:,:,ri]>=point["threshold"]
            pick=pview.any(1)
            require(int((pick&(y==1)).sum())==point["tp"] and int((pick&(y==0)).sum())==point["fp"],"object curve gate inconsistent")
            ot=int(only.sum()); oh=int((only&pick).sum())
            nr=int(t.sum()); nh=int((tiny_view*pview).sum())
            point.update(tiny_only_items=ot,tiny_only_alerts=oh,tiny_only_recall=ratio(oh,ot),
                         tiny_regions=nr,joint_hits=nh,joint_hit_rate=ratio(nh,nr))
        if weights is not None and rule in ("D0","D3"):
            # Class/stratum paired resampling at each rule's own achieved R95,
            # whole ties, same-view intersections. Arrays are transient only.
            order=np.argsort(-xobj,kind="stable")
            sx=xobj[order]; sy=y[order]
            ends=np.flatnonzero(np.r_[sx[:-1]!=sx[1:],True])
            cum=np.cumsum(weights[:,order]*sy,axis=1)[:,ends]
            ii=np.argmax(cum*100>=95*y.sum(),axis=1)
            threshold=sx[ends[ii]]
            pv=s[None,:,:,ri]>=threshold[:,None,None]
            pk=pv.any(2)
            def rr(num,den):
                return np.divide(num,den,out=np.full(len(weights),np.nan),where=den!=0)
            samples[rule]=dict(
                fpr=rr((weights*pk*(y==0)).sum(1),(weights*(y==0)).sum(1)),
                tiny_only_recall=rr((weights*pk*only).sum(1),(weights*only).sum(1)),
                joint_hit_rate=rr((weights*(pv*tiny_view).sum(2)).sum(1),(weights*t).sum(1)))
        result[rule]=dict(AUROC=roc,AP=apv,points=points,
                          normal_items=nneg,abnormal_items=int(y.sum()),
                          fpr_resolution=1/nneg,
                          deployment_threshold_5pct=None,deployment_threshold_1pct=None,
                          deployment_reason="6 calibration objects cannot support finite distribution-free 5%/1% gates; test curves diagnostic only")
    if weights is not None:
        require(bootstrap_out is not None,"bootstrap output destination required")
        for k in samples["D0"]:
            bootstrap_out[k]=(samples["D3"][k]-samples["D0"][k])*100
    return risk,result


def aggregate_mse(x,ref,y):
    d=np.mean((x.astype(np.float64)-ref.astype(np.float64))**2,axis=tuple(range(1,x.ndim)))
    return {k:float(d[z].mean()) for k,z in (("all",np.ones(len(y),bool)),("normal",y==0),("abnormal",y==1))}


def evaluate(cohort,cuts,*,diagnostics=None,draws=DRAWS,synthetic=False):
    """Aggregate full evaluation. Predictions and cuts must already be sealed.

    cohort[category]={labels,masks,predictions[L][group][method], optional native_region_summary}
    cuts[category][L][group][method]. All maps retain identical item/view order.
    diagnostics, if supplied, is aggregate-only normal Q/actual node MSE from the
    separately frozen algorithm; do not pass private identifiers or per-item rows.
    """
    require(tuple(sorted(cohort))==CLASSES and set(cuts)==set(CLASSES),"mandatory categories/cuts")
    out={"status":"SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_EXTERNAL",
         "primary":primary(cohort,draws=draws,synthetic=synthetic),
         "population":{},"rows":[],"effects":[],"direction_ranges":[],
         "macro_mechanism":[]}
    boot={}
    ss=np.random.SeedSequence(SEED).spawn(len(CLASSES))
    for c,child in zip(CLASSES,ss):
        row=cohort[c];y,m=checked_population(row,synthetic)
        w=stratified_weights(y,np.random.Generator(np.random.PCG64(child)),draws)
        pop=population(y,m)
        if "native_region_summary" in row:
            pop["native_region_summary"]=row["native_region_summary"]
        else:
            pop["native_region_summary"]=None
        out["population"][c]=pop
        require(set(row["predictions"])==set(GROUPS) and set(cuts[c])==set(GROUPS),"missing lamp budget")
        for L,n in GROUPS.items():
            require(set(row["predictions"][L])==set(range(n)) and set(cuts[c][L])==set(range(n)),
                    "missing direction group")
            for g in range(n):
                pred=row["predictions"][L][g];t=cuts[c][L][g]
                require(set(pred)==set(METHODS) and set(t)==set(METHODS) and t["P"]==t["A"],"method/cut/P contract")
                f=as_views(pred["Full"])
                current={}
                for method in METHODS:
                    x=as_views(pred[method])
                    require(x.shape==m.shape and x.dtype.kind=="f" and np.isfinite(x).all(),"method shape/dtype/values")
                    if method=="P":
                        a=as_views(pred["A"]); b=as_views(pred["B"])
                        for k in range(len(m)):
                            require(np.array_equal(np.sort(x[k].ravel()),np.sort(a[k].ravel())),"P multiset mismatch")
                            perm=np.lexsort((a[k].ravel(),b[k].ravel()))
                            require(np.array_equal(x[k].ravel()[perm],np.sort(a[k].ravel())),"P B ranking/tie mismatch")
                    tmp={}
                    risk,obj=risks_and_objects(x,m,y,t[method],weights=w if L==6 and g==0 else None,bootstrap_out=tmp)
                    if tmp:boot[c,method]=tmp
                    apv=ap(x,m)
                    mse=aggregate_mse(x,f,y) if method in ("B","R","C") else None
                    current[method]=(apv,mse)
                    out["rows"].append(dict(category=c,lamps=L,group=g,method=method,
                        formal_primary=(L==6 and g==0),budget={"A":L,"P":None,"Full":4*L}.get(method,2*L),
                        ap=apv,mse_to_full=mse,**aupro(x,m),risk=risk,object=obj))
                def difference(a,b):return (a-b)*100 if a is not None and b is not None else None
                out["effects"].append(dict(category=c,lamps=L,group=g,
                    C_minus_B_pp=difference(current["C"][0],current["B"][0]),
                    C_minus_Full_pp=difference(current["C"][0],current["Full"][0]),
                    C_minus_R_pp=difference(current["C"][0],current["R"][0]),
                    C_to_R_mse_ratio={z:ratio(current["C"][1][z],current["R"][1][z]) for z in ("all","normal","abnormal")},
                    C_to_B_mse_ratio={z:ratio(current["C"][1][z],current["B"][1][z]) for z in ("all","normal","abnormal")}))
    for L,n in GROUPS.items():
        for g in range(n):
            selected=[r for r in out["rows"] if r["lamps"]==L and r["group"]==g]
            ms={k:{z:float(np.mean([r["mse_to_full"][z] for r in selected if r["method"]==k])) for z in ("all","normal","abnormal")} for k in ("B","R","C")}
            ma={k:[r["ap"] for r in selected if r["method"]==k] for k in METHODS}
            avg={k:float(np.mean(v)) if len(v)==2 and all(a is not None for a in v) else None for k,v in ma.items()}
            out["macro_mechanism"].append(dict(lamps=L,group=g,macro_AP=avg,equal_class_MSE=ms,
                C_minus_R_pp=(avg["C"]-avg["R"])*100 if avg["C"] is not None and avg["R"] is not None else None,
                C_to_R_mse_ratio={z:ratio(ms["C"][z],ms["R"][z]) for z in ms["C"]},
                C_to_B_mse_ratio={z:ratio(ms["C"][z],ms["B"][z]) for z in ms["C"]}))
        for method in METHODS:
            vals=[r["macro_AP"][method] for r in out["macro_mechanism"] if r["lamps"]==L]
            ok=all(v is not None for v in vals)
            out["direction_ranges"].append(dict(lamps=L,method=method,groups=len(vals),min_AP=min(vals) if ok else None,
                                                max_AP=max(vals) if ok else None,first_AP=vals[0],descriptive_only=True))
    out["normal_fit_and_node_diagnostics"]=diagnostics
    out["diagnostic_status"]="SUPPLIED_AGGREGATE" if diagnostics is not None else "UNAVAILABLE_NOT_INFERRED"
    # D3-D0 diagnostic at each rule's OWN test R95. Never selects deployment cuts.
    out["object_D3_minus_D0"]=[]
    for r in out["rows"]:
        a=r["object"]["D3"]["points"]["R95"];b=r["object"]["D0"]["points"]["R95"]
        rr={"category":r["category"],"lamps":r["lamps"],"group":r["group"],"method":r["method"]}
        for k in ("fpr","tiny_only_recall","joint_hit_rate"):
            rr[k+"_delta_pp"]=(a[k]-b[k])*100 if a[k] is not None and b[k] is not None else None
        out["object_D3_minus_D0"].append(rr)
    out["object_D3_minus_D0_primary_group_paired_descriptive"]=[]
    for method in METHODS:
        for k in ("fpr","tiny_only_recall","joint_hit_rate"):
            a,b=(boot[c,method][k] for c in CLASSES)
            macro=(a+b)/2
            interval=intervals(macro[1:])
            out["object_D3_minus_D0_primary_group_paired_descriptive"].append(dict(method=method,metric=k,point_pp=finite(macro[0]),ordinary95=interval["ordinary95"],undefined=interval["undefined"],draws=draws,descriptive_only=True))
    return out
