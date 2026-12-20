"""Frozen TASK-019 decisions and paired whole-object small-table statistics.

NumPy is only needed to generate or operate on bootstrap weights. Decision
and interval logic (including linear interpolation) is standard-library only.
"""
from math import floor, isfinite

MAIN = ("CB", "CB40", "CP", "ER", "EHV", "MB")
NONINFERIOR = ("CB40", "CP")
MECHANISM = (("ER", "INCONCLUSIVE_LAMP_PAIRING"),
             ("EHV", "INCONCLUSIVE_PHASE_GEOMETRY"),
             ("MB", "INCONCLUSIVE_REALIZED_ERROR"))


def finite(v):
    return v is not None and isfinite(v)


def development(domains_c, domains_p, pixel_hi, object_hi):
    """Domain counts are integers; risk upper endpoints are percentage points."""
    if not all(map(finite, (domains_c, domains_p))) or min(domains_c, domains_p) < 0:
        return "INCONCLUSIVE"
    if 10 * int(domains_c) > 11 * int(domains_p):
        return "STOP_DEV_FRAGMENTATION"
    if not all(map(finite, (pixel_hi, object_hi))):
        return "INCONCLUSIVE"
    if pixel_hi > 0.10 or object_hi > 5.00:
        return "STOP_DEV_RISK"
    return "PASS"


def decision_details(main, positive_classes, leave_one, guardrails, p_positive_classes=None):
    """Report each registered gate and independent baseline promotion eligibility."""
    clean = {}
    for key in MAIN:
        row = main.get(key)
        clean[key] = tuple(map(float,row)) if row is not None and len(row) == 3 and all(map(finite, row)) else None
    cb, cp = clean["CB"], clean["CP"]
    counts_ok = finite(positive_classes) and int(positive_classes)==positive_classes and 0<=positive_classes<=10
    loo_ok = leave_one is not None and len(leave_one) == 10 and all(map(finite, leave_one))
    keys = ("domains_c", "domains_p", "pixel_hi", "object_hi", "recall_lo",
            "tiny_lo", "aupro30_lo", "aupro05_lo", "near_fpr_delta")
    g = {k: guardrails.get(k) for k in keys}
    valid_g = all(map(finite, g.values())) and all(
        g[k] == int(g[k]) and g[k] >= 0 for k in keys[:2])
    parts = {
        "cb_point": None if cb is None else cb[0] >= .20,
        "cb_lower": None if cb is None else cb[1] > 0,
        "cb_categories": None if not counts_ok else int(positive_classes) >= 7,
        "leave_nine": None if cb is None or not loo_ok else min(leave_one) >= cb[0]/2,
    }
    parts.update({k: None if clean[k] is None else clean[k][1] > -.20 for k in NONINFERIOR})
    parts.update({k: None if clean[k] is None else clean[k][2] < 1 for k, _ in MECHANISM})
    def check(k, limit, lower=False):
        v = g[k]
        return None if not finite(v) else bool(v >= limit) if lower else bool(v <= limit)
    parts["domains"] = (None if not all(finite(g[k]) and g[k] == int(g[k]) and g[k] >= 0 for k in keys[:2])
                        else 10 * int(g["domains_c"]) <= 11 * int(g["domains_p"]))
    parts.update(pixel_hi=check("pixel_hi", .10), object_hi=check("object_hi", 5.0))
    parts.update({k: check(k, -1, lower=True) for k in keys[4:8]})
    parts["near_fpr_delta"] = check("near_fpr_delta", 0)
    practical = [parts[k] for k in ("domains", *keys[2:])]
    promotion = dict(point=None if cp is None else cp[0] >= .50,
                     lower=None if cp is None else cp[1] > 0,
                     categories=None if not finite(p_positive_classes) else int(p_positive_classes) >= 7,
                     guardrails=None if None in practical else all(practical))
    eligible = None if None in promotion.values() else all(promotion.values())
    if None in clean.values() or not (counts_ok and loo_ok and valid_g):
        verdict = "INCONCLUSIVE"
    elif not all(parts[k] for k in ("cb_point", "cb_lower", "cb_categories")):
        verdict = "STOP_PHASE_AP"
    elif not parts["leave_nine"]:
        verdict = "LIMITED_SINGLE_CATEGORY"
    elif not all(parts[k] for k in NONINFERIOR):
        verdict = "INCONCLUSIVE_PHASE_NONINFERIORITY"
    else:
        verdict = next((reason for k, reason in MECHANISM if not parts[k]), None)
        if verdict is None:
            verdict = "GO_PHASE_EFFICIENCY_EXPLORATORY" if all(practical) else "STOP_PHASE_GUARDRAIL"
    return dict(verdict=verdict, parts=parts, promotion=promotion,
                promotion_eligible=eligible, baseline_replaced=False)


def decide(main, positive_classes, leave_one, guardrails):
    """Return the first registered verdict after validating all required data."""
    return decision_details(main, positive_classes, leave_one, guardrails)["verdict"]


def retained_gain(c20, b40, b):
    """Return the fraction of B40-over-B AP gain retained by C20."""
    if not all(map(finite, (c20, b40, b))) or b40 <= b:
        return None
    return (c20 - b) / (b40 - b)


def interval(draws, adjusted=False):
    """Return (point,lo,hi); first element is identity, excluded from intervals."""
    x = list(draws)
    if len(x) < 2:
        raise ValueError("need the identity and at least one draw")
    point, *sample = x
    if not finite(point) or not all(map(finite, sample)):
        return float(point) if finite(point) else None, None, None
    sample.sort()
    def quantile(p):
        i = (len(sample) - 1) * p
        j = floor(i)
        return sample[j] + (sample[min(j + 1, len(sample) - 1)] - sample[j]) * (i - j)
    a, b = (1/240, 239/240) if adjusted else (0.025, 0.975)
    return float(point), float(quantile(a)), float(quantile(b))


def bootstrap_views(rows, labels=None, seed=None, draws=10000):
    """Historical multinomial weights; rows are label/category-ordered counts.

    labels=None for normal dev; otherwise sequence of binary vectors per class,
    in frozen per-class object order. Output includes identity row first.
    """
    import numpy as np
    if len(rows) != 10 or any(n < 1 for n in rows) or draws < 1:
        raise ValueError("expected ten nonempty classes and positive draws")
    if labels is not None and len(labels) != 10:
        raise ValueError("expected ten sets of labels")
    seed = (420122 if labels is None else 420123) if seed is None else seed
    out = []
    for ci, (n, child) in enumerate(zip(rows, np.random.SeedSequence(seed).spawn(10))):
        rng = np.random.default_rng(child)
        if labels is None:
            w = rng.multinomial(n, np.full(n, 1/n), draws)
        else:
            y = np.asarray(labels[ci])
            if y.shape != (n,) or set(y) != {0, 1}:
                raise ValueError("each test class needs binary normal and abnormal strata")
            w = np.empty((draws, n), dtype=np.int64)
            for v in (0, 1):
                idx = np.flatnonzero(y == v)
                w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), draws)
        out.append(np.vstack((np.ones(n, dtype=np.int64), w)))
    return out


def _mean_weighted(rows, weights):
    import numpy as np
    if len(rows) != 10 or len(weights) != 10:
        raise ValueError("expected ten classes")
    out = []
    for values, w in zip(rows, weights):
        x = np.asarray(values, dtype=np.float64)
        if x.shape[0] != w.shape[1]:
            raise ValueError("mismatched weight and object count")
        total = w.sum(axis=1)
        top = w @ x
        if top.ndim > 1:
            total = total[:, None]
        out.append(np.divide(top, total, out=np.full_like(top, np.nan), where=total > 0))
    return np.mean(out, axis=0)


def paired_risk(c, p, weights):
    """Macro paired risks; supply normal objects only (slice test weights)."""
    import numpy as np
    if len(c) != 10 or len(p) != 10:
        raise ValueError("expected ten classes")
    z = [np.asarray(a) - np.asarray(b) for a, b in zip(c, p)]
    return _mean_weighted(z, weights)


def macro_ratio(num, den, weights):
    """Ratio of macro object means (not a macro mean of paired ratios)."""
    import numpy as np
    u, v = _mean_weighted(num, weights), _mean_weighted(den, weights)
    return np.divide(u, v, out=np.full_like(u, np.nan), where=v != 0)


def category_flag(cb_point, leave_one):
    """Registered concentration flag, not permission to exclude a class."""
    if (finite(cb_point) and len(leave_one) == 10
            and all(map(finite, leave_one)) and min(leave_one) < cb_point / 2):
        return "LIMITED_SINGLE_CATEGORY"
    return None


def main_intervals(ap, *, ec, er, ehv, mc, mb):
    """AP arrays are macro percentage values; ratios use class-equal means.

    All arrays include the identity row followed by the same paired draws.
    ehv is the mean of the two adjacent-assignment design errors per draw.
    """
    import numpy as np
    ap = {k: np.asarray(ap[k], dtype=float) for k in ("C20", "B", "B40", "P")}
    def ratio(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape:
            raise ValueError("mismatched paired draws")
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)
    if len({v.shape for v in ap.values()}) != 1:
        raise ValueError("mismatched AP draws")
    raw = dict(CB=ap["C20"]-ap["B"], CB40=ap["C20"]-ap["B40"], CP=ap["C20"]-ap["P"],
               ER=ratio(ec, er), EHV=ratio(ec, ehv), MB=ratio(mc, mb))
    if len({v.shape for v in raw.values()}) != 1:
        raise ValueError("mismatched paired draws")
    return {k: {"ordinary": interval(v), "adjusted": interval(v, adjusted=True)}
            for k, v in raw.items()}

def audit_small_tables(rows, weights, labels=None):
    """Pure Python; rows are ten class sequences of view-averaged object dicts.

    Required fields: c_pixels,p_pixels,total_pixels,c_domains,p_domains,
    ec,er,eh,ev,mc,mb. labels are ten sequences in frozen object order
    (0 normal, 1 abnormal); weights include identity then common paired draws.
    """
    from math import fsum
    if len(rows) != 10 or len(weights) != 10 or (labels is not None and len(labels) != 10):
        raise ValueError("expected ten classes")
    labs = [[0] * len(c) for c in rows] if labels is None else labels
    samples = len(weights[0])
    if samples < 2 or any(len(w) != samples for w in weights):
        raise ValueError("invalid draw count")
    keys = ("pixel", "object", "ER", "EHV", "MB")
    draws = {k: [] for k in keys}
    fields = ("ec", "er", "eh", "ev", "mc", "mb")
    parsed = []
    domains_c = domains_p = 0
    for group, y, w in zip(rows, labs, weights):
        if not group or len(group) != len(y) or any(v not in (0,1) for v in y):
            raise ValueError("invalid object roles")
        normal = [i for i,v in enumerate(y) if not v]
        if not normal:
            raise ValueError("no normal objects in class")
        pairs = []
        e = []
        for i,r in enumerate(group):
            c,p,n,dc,dp = (r[k] for k in
                           ("c_pixels","p_pixels","total_pixels","c_domains","p_domains"))
            if not all(finite(v) and v == int(v) and v >= 0 for v in (c,p,n,dc,dp)) or not (
                    n > 0 and 0 <= dc <= c <= n and 0 <= dp <= p <= n):
                raise ValueError("invalid object counts")
            if i in normal:
                domains_c += dc
                domains_p += dp
            pairs.append((100*(c-p)/n,100*(int(c>0)-int(p>0))))
            e.append(tuple(r[k] for k in fields))
        if any(not finite(v) or v < 0 for rr in e for v in rr):
            raise ValueError("invalid MSE table")
        parsed.append((pairs, e, w, normal, [i for i,v in enumerate(y) if v]))
    for t in range(samples):
        cc = []
        for pairs,e,w,norm,abn in parsed:
            z = [int(n) if finite(n) and n == int(n) else -1 for n in w[t]]
            if len(z) != len(e) or min(z) < 0 or (not t and any(n != 1 for n in z)):
                raise ValueError("invalid weight row")
            if sum(z[i] for i in norm) != len(norm) or sum(z[i] for i in abn) != len(abn):
                raise ValueError("invalid stratum weight sum")
            risks = [fsum(z[i]*pairs[i][k] for i in norm)/len(norm) for k in range(2)]
            mse = [fsum(z[i]*e[i][k] for i in range(len(e)))/len(e) for k in range(6)]
            cc.append(risks+mse)
        pixel,obj,ec,er,eh,ev,mc,mb = [fsum(c[k] for c in cc)/10 for k in range(8)]
        den = .5*(eh+ev)
        for k,v in zip(keys,(pixel,obj,ec/er if er else None,ec/den if den else None,mc/mb if mb else None)):
            draws[k].append(v)
    result = {k: {"ordinary": interval(draws[k])} for k in keys}
    for k in ("ER", "EHV", "MB"):
        result[k]["adjusted"] = interval(draws[k], adjusted=True)
    result["domains_c"],result["domains_p"] = domains_c,domains_p
    result["development"] = development(domains_c,domains_p,result["pixel"]["ordinary"][2],
                                        result["object"]["ordinary"][2])
    return result


def verify_small_table_claims(rows, weights, claimed, labels=None, atol=1e-10):
    """Reject inconsistent archived values; does not certify pixel AP/AUPRO."""
    actual = audit_small_tables(rows, weights, labels)
    def compare(a,b,key):
        if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
            for k in a:
                compare(a[k],b[k],f"{key}.{k}")
        elif isinstance(a,tuple) and isinstance(b,(tuple,list)) and len(a)==len(b):
            for i,(u,v) in enumerate(zip(a,b)):
                compare(u,v,f"{key}[{i}]")
        elif a != b and (not isinstance(a,(int,float)) or not isinstance(b,(int,float))
                         or not finite(b) or abs(a-b)>atol):
            raise ValueError(f"small-table mismatch: {key}")
    compare(actual,claimed,"audit")
    return actual
