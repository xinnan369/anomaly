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


def decide(main, positive_classes, leave_one, guardrails):
    """Return first registered verdict. All main rows are (point,lo,hi).

    Guardrails mapping: domains_c/domains_p, pixel_hi/object_hi, and
    recall_lo/tiny_lo/aupro30_lo/aupro05_lo (all pp), near_fpr_delta
    (C20 minus P, pp, at first 50% recall in each class).
    """
    for k in MAIN:
        row = main.get(k)
        if row is None or len(row) != 3 or not all(map(finite, row)):
            return "INCONCLUSIVE"
    if not finite(positive_classes) or len(leave_one) != 10 or not all(map(finite, leave_one)):
        return "INCONCLUSIVE"
    pt, lo, _ = main["CB"]
    if pt < 0.20 or lo <= 0 or positive_classes < 7:
        return "STOP_PHASE_AP"
    if any(main[key][1] <= -0.20 for key in NONINFERIOR):
        return "INCONCLUSIVE_PHASE_NONINFERIORITY"
    for key, reason in MECHANISM:
        if main[key][2] >= 1:
            return reason
    dev = development(*(guardrails.get(k) for k in
                        ("domains_c", "domains_p", "pixel_hi", "object_hi")))
    lows = [guardrails.get(k) for k in ("recall_lo", "tiny_lo", "aupro30_lo", "aupro05_lo")]
    near = guardrails.get("near_fpr_delta")
    if dev == "INCONCLUSIVE" or not all(map(finite, [*lows, near])):
        return "INCONCLUSIVE"
    if dev != "PASS" or min(lows) < -1 or near > 0:
        return "STOP_PHASE_GUARDRAIL"
    return "GO_PHASE_EFFICIENCY_EXPLORATORY"


def interval(draws, adjusted=False):
    """Return (point,lo,hi); first element is identity, excluded from intervals."""
    x = list(draws)
    if len(x) < 2:
        raise ValueError("need the identity and at least one draw")
    point, *sample = x
    if not finite(point) or not all(map(finite, sample)):
        return point if finite(point) else None, None, None
    sample.sort()
    def quantile(p):
        i = (len(sample) - 1) * p
        j = floor(i)
        return sample[j] + (sample[min(j + 1, len(sample) - 1)] - sample[j]) * (i - j)
    a, b = (1/240, 239/240) if adjusted else (0.025, 0.975)
    return point, quantile(a), quantile(b)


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
    """Diagnostic, not a gate or permission to exclude a class."""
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
