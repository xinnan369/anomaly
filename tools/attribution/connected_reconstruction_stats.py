"""Frozen TASK-017 decision policy, independent of GPU and archived pixel maps."""
EPS=1e-12


def dev_decision(total):
    if total["J_domains"]>0 and total["J_domains"]==total["R_domains"]:
        return "STOP_NO_COMPONENT_REMOVAL"
    if 10*total["R_domains"]>11*total["P_domains"]:
        return "STOP_DEV_FRAGMENTATION"
    return "PASS"


def decide(macro, near, loo, total):
    def v(k,m,col): return float(macro[k,m][col])
    primary=[(f"R-{k}","AP") for k in ("P","J","Q","U","M")]
    guard=[("R-P",m) for m in ("recall","tiny","pro30","pro05")]
    valid=all(int(macro[k]["undefined"])==0 for k in primary+guard)
    if not valid:
        return {"defined":False},"INCONCLUSIVE"
    select={(r["category"],r["method"]):float(r["near_fpr"]) for r in near
            if float(r["target"])==.5 and int(r["radius"])==7 and r["method"] in ("R","P")}
    cats=sorted({c for c,k in select})
    if len(cats)!=10 or len(select)!=20:
        raise ValueError("BLOCKED_INVARIANT incomplete near tables")
    ds=[select[c,"R"]-select[c,"P"] for c in cats]
    checks={
        "defined":True,
        "ap_P_lower":v("R-P","AP","adjusted_low")>0,
        "ap_P_point":v("R-P","AP","point")>=.005-EPS,
        "ap_P_classes":int(macro["R-P","AP"]["wins"])>=7,
        "ap_J_lower":v("R-J","AP","adjusted_low")>0,
        "ap_Q_lower":v("R-Q","AP","adjusted_low")>0,
        "ap_U_lower":v("R-U","AP","adjusted_low")>0,
        "ap_M_point":v("R-M","AP","point")>0,
        "tp_M":total["R_TP"]>total["M_TP"],
        "tp_P":total["R_TP"]>=total["P_TP"],
        "far":total["far_delta"]<=40041,
        "normal_domains":10*total["R_norm_domains"]<=11*total["P_norm_domains"],
        "domains":total["R_domains"]<total["J_domains"],
        **{m:v("R-P",m,"low")>=-.01-EPS for _,m in guard},
        "near":sum(ds)<0 and sum(d<0 for d in ds)>=6,
        "distributed":min(float(z["difference"]) for z in loo)>=v("R-P","AP","point")/2-EPS,
    }
    order=[
        (("ap_P_lower","ap_P_point","ap_P_classes","ap_J_lower"),"STOP_CONNECTED_AP"),
        (("ap_Q_lower",),"INCONCLUSIVE_AREA_MATCH"),
        (("ap_U_lower",),"INCONCLUSIVE_PAIRING"),
        (("ap_M_point","tp_M"),"INCONCLUSIVE_CONNECTED_VALUE"),
        (("tp_P","far","normal_domains","domains"),"STOP_SPATIAL_COST"),
        (("recall","tiny","pro30","pro05","near"),"STOP_CONNECTED_GUARDRAIL"),
        (("distributed",),"LIMITED_SINGLE_CATEGORY"),
    ]
    return checks,next((s for keys,s in order if not all(checks[k] for k in keys)),"GO_CONNECTED_EXPLORATORY")
