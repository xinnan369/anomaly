"""Exact non-periodic 8-neighbour reconstruction; NumPy/SciPy only."""
import numpy as np
from scipy.ndimage import label, maximum_filter

N8 = np.ones((3, 3), bool)


def validate(p, j):
    if (p.ndim != 2 or p.shape != j.shape or not p.size or p.dtype != j.dtype
            or p.dtype.kind not in "fiu" or not (np.isfinite(p).all() and np.isfinite(j).all())):
        raise ValueError("BLOCKED_INVARIANT invalid score maps")


def reconstruct(p, j):
    validate(p, j)
    marker = np.minimum(p, j)
    current = marker.copy()
    upper_limit = int(j.size)  # every reachable vertex has a simple path of length <= N-1
    for step in range(upper_limit):
        nxt = np.minimum(j, maximum_filter(current, footprint=N8, mode="nearest"))
        if np.array_equal(nxt, current):
            if not (np.all(marker <= nxt) and np.all(nxt <= j)):
                raise ValueError("BLOCKED_INVARIANT grayscale bound")
            return nxt, step
        current = nxt
    raise ValueError("BLOCKED_INVARIANT reconstruction failed finite path bound")


def retained(p, j, t, strict=True):
    validate(p, j)
    a = p > t if strict else p >= t
    b = j > t if strict else j >= t
    labels, n = label(b, structure=N8)
    touch = np.bincount(labels[a & b], minlength=n+1) > 0
    touch[0] = False
    return touch[labels], labels, touch


def matched(r, j, key, b, a):
    validate(r, j)
    if any(x.shape != j.shape or not np.isfinite(x).all() for x in (key, b, a)):
        raise ValueError("BLOCKED_INVARIANT invalid tie keys")
    if not np.all(r <= j):
        raise ValueError("BLOCKED_INVARIANT R exceeds J")
    ids = np.lexsort((a.ravel(), b.ravel(), key.ravel(), j.ravel()))
    values = np.sort(r, axis=None)
    out = np.empty_like(values)
    out[ids] = values
    q = out.reshape(j.shape)
    if not np.array_equal(np.sort(q, axis=None), values) or not np.all(q <= j):
        raise ValueError("BLOCKED_INVARIANT area-matched Q")
    return q


def geometry_bound(k, added, domains, max_domain, added_tp):
    if not (0 <= added_tp <= added <= k and 0 <= domains <= k and
            ((k == 0 and max_domain == 0) or (1 <= domains and 1 <= max_domain <= k))):
        raise ValueError("BLOCKED_INVARIANT invalid component counts")
    if not k:
        return 0, 0, 0
    o = k-added
    lower = max(0, domains-o)
    upper = min(added, domains-(o+max_domain-1)//max_domain)
    if upper < lower:
        raise ValueError("BLOCKED_INVARIANT impossible geometry bound")
    return lower, upper, min(added_tp, max_domain*upper)
