"""TASK-025A: CPU-only statistics. No training, image/identity sources or old entrypoints."""
import math
import numpy as np
from scipy import ndimage as ndi

S8 = np.ones((3, 3), dtype=np.uint8)
RULES = ("D0", "D1", "D2", "D3")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def view_scores(a, t):
    a = np.asarray(a)
    require(a.ndim == 2 and a.size >= 49 and np.isfinite(a).all() and np.isfinite(t) and t > 0, "invalid map or threshold")
    z = a.astype(np.float64) / t
    hot = z > 1
    # TASK-023 thresholds were selected from actual float32 pixel order statistics.
    require(np.array_equal(hot, a > t), "normalized predicate changed historical strict cut")
    flat = z.ravel()
    top = np.partition(flat, flat.size-49)[-49:]
    area = mass = 0
    if np.any(hot):
        lab, n = ndi.label(hot, structure=S8)
        ids = lab[hot]
        area = int(np.bincount(ids, minlength=n+1)[1:].max())
        mass = float(np.bincount(ids, weights=z[hot]-1, minlength=n+1)[1:].max())
    return np.array([flat.max(), top.mean(), area, mass], dtype=np.float64), hot


def regions(mask):
    """Return non-background connected components' count, tiny regions and their pixel indices."""
    if not mask.any():
        return 0, ()
    yy, n = ndi.label(mask, structure=S8)
    pos = np.flatnonzero(mask)
    ids = yy.ravel()[pos]
    areas = np.bincount(ids, minlength=n+1)
    return n, tuple(pos[ids == j] for j in np.flatnonzero((areas < 196) & (areas > 0)) if j)


def object_scores(views, t, maskregions):
    ss = np.full(4, -np.inf)
    hits = dict.fromkeys(maskregions, 0)
    hot_count = 0
    for j, a in enumerate(views):
        s, hot = view_scores(a, t)
        ss = np.maximum(ss, s)
        hot_count += np.count_nonzero(hot)
        for variant, tables in maskregions.items():
            hits[variant] += sum(bool(np.any(hot.ravel()[idx])) for idx in tables[j][1])
    return ss, int(hot_count), hits


def tied_curve(scores, y):
    """Non-interpolated operating points. Tied objects always travel together."""
    x, y = np.asarray(scores, float), np.asarray(y, int)
    require(np.isfinite(x).all() and set(np.unique(y)) == {0, 1}, "undefined curve")
    order = np.argsort(-x, kind="stable")
    x, yy = x[order], y[order]
    ends = np.where(np.r_[x[:-1] != x[1:], True])[0]
    pos, neg = int(yy.sum()), int((1-yy).sum())
    tp = np.r_[0, np.cumsum(yy)[ends]]
    fp = np.r_[0, np.cumsum(1-yy)[ends]]
    thresholds = np.r_[np.inf, x[ends]]
    T, F = tp/pos, fp/neg
    auroc = float(np.sum(np.diff(F)*(T[:-1]+T[1:])/2))
    precision = np.divide(tp[1:], tp[1:]+fp[1:])
    ap = float(np.sum(np.diff(T)*precision))
    loc = {"R95": int(np.flatnonzero(100*tp >= 95*pos)[0])}
    for cap, lab in [(5, "F05"), (1, "F01")]:
        # Earliest group attaining maximum recall under cap minimizes FP at equal recall.
        allowed = np.where(100*fp <= cap*neg)[0]
        loc[lab] = int(allowed[np.argmax(tp[allowed])])
    pts = {}
    for key, i in loc.items():
        pts[key] = (thresholds[i], int(tp[i]), int(fp[i]), int(pos-tp[i]), int(neg-fp[i]), bool(i == len(tp)-1 and thresholds[i] == 0))
    return auroc, ap, pts


def paired_weights(y, rng, draws):
    y = np.asarray(y)
    w = np.zeros((draws,len(y)), np.int16)
    for label in (0,1):
        idx = np.flatnonzero(y == label)
        require(len(idx)>0, "missing stratum")
        w[:,idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), size=draws)
    return w


def at95_draw(scores, y, w):
    # Any rows below a group with zero draw multiplicity cannot become the first point reaching 95%.
    x = np.asarray(scores,float)
    order = np.argsort(-x,kind="stable")
    sx, sy = x[order], np.asarray(y)[order]
    ends = np.where(np.r_[sx[:-1] != sx[1:],True])[0]
    cum = np.cumsum(w[:,order]*sy[None,:], axis=1, dtype=np.int32)[:,ends]
    pos = int(sy.sum())
    idx = np.argmax(100*cum >= 95*pos, axis=1)
    t = sx[ends[idx]]
    return x[None,:] >= t[:,None]


def rates(y, pick, w, only=None, tiny=None, hit=None):
    dic = {}
    y = np.asarray(y)
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
    dic["fpr"] = ratio((w*pick*(1-y)).sum(axis=1),(w*(1-y)).sum(axis=1))
    dic["recall"] = ratio((w*pick*y).sum(axis=1),(w*y).sum(axis=1))
    if only is not None:
        dic["tiny_only"] = ratio((w*pick*only).sum(axis=1),(w*only).sum(axis=1))
        dic["tiny_joint"] = ratio((w*pick*hit).sum(axis=1),(w*tiny).sum(axis=1))
    return dic


def calibrate(x, ids, test_ids):
    x = np.asarray(x, dtype=float)
    require(len(ids)==60 and len(set(ids))==60 and set(ids).isdisjoint(test_ids), "invalid/disjoint 60 normal IDs")
    require(x.shape==(60,4) and np.isfinite(x).all(),"invalid calibration scores")
    return np.sort(x,axis=0)[57]


def interval(vec):
    a=np.asarray(vec,dtype=float); good=a[np.isfinite(a)]
    if len(good)==0:
        return None,None,int(a.size)
    lo,hi=np.quantile(good,[.025,.975],method="linear")
    return float(lo),float(hi),int(a.size-len(good))
