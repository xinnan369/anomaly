"""Single-object transformations. No labels, thresholds or population state."""

import numpy as np
from . import miispr_math as mm


def require(ok, message="BLOCKED_INVARIANT"):
    if not ok:
        raise ValueError(message)


def transfer(x, y):
    require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all())
    # Stable lexsort breaks ties in both keys by the original flat index.
    perm = np.lexsort((x.ravel(), y.ravel()))
    values = np.sort(x, axis=None)
    out = np.empty_like(values)
    out[perm] = values
    require(np.array_equal(np.sort(out), values))
    return out.reshape(x.shape)


def maps(a, b, s):
    require(a.ndim == 3 and a.shape == b.shape == s.shape)
    return dict(
        P=transfer(a, b),
        Q=transfer(b, a),
        V=np.stack([transfer(x, y) for x, y in zip(a, b)]),
        U=transfer(a, s),
    )


def budget(x, k):
    a = x.ravel()
    require(0 <= k <= a.size and np.isfinite(a).all())
    i = a.size - k - 1
    t = (
        np.partition(a, i)[i]
        if i >= 0
        else np.nextafter(a.min(), a.dtype.type(-np.inf))
    )
    require(np.isfinite(t) and (a > t).sum() <= k)
    return t


def average(avg, ys, groups=None):
    # Use the same order, sum reduction and rounding as miispr_math.reconstruct.
    scale = 40 if groups is None else 20
    z = mm.lift(avg).astype(float) * (10 / scale)
    for phase, y in enumerate(ys, 1):
        dx, dy = mm.PHASES[phase]
        values = y if groups is None else y[:, groups[phase - 1]]
        z += (
            mm.interpolate(
                values.astype(float).sum(1),
                (np.arange(63) - dx) / 2,
                (np.arange(63) - dy) / 2,
            )
            / scale
        )
    return z.astype(np.float32)


def replay(base, avg, ys, design):
    random, balanced, _ = mm.validate(design)
    pseudo = mm.lift(base)
    return (
        average(avg, ys, random),
        average(avg, [pseudo[..., *mm.slot(s)] for s in (1, 2, 3)], random),
        average(avg, ys, balanced),
        average(avg, ys),
    )


def equation(a, p, mask):
    # Count common denominators directly on the union of positive keys.
    u, v = a[mask], p[mask]
    keys = np.union1d(u, v)[::-1]
    k = a.size - np.searchsorted(np.sort(a, axis=None), keys)

    def terms(x):
        t = x.size - np.searchsorted(np.sort(x), keys)
        return np.diff(t, prepend=0).astype(float) * t

    return ((terms(v) - terms(u)) / (u.size * k)).sum()


def ties(b, p, t):
    key, n = np.unique(b, return_counts=True)
    crossed = np.intersect1d(b[p > t], b[p <= t])
    return dict(
        tied_blocks=int((n > 1).sum()),
        tied_pixels=int(n[n > 1].sum()),
        max_block=int(n.max()),
        crossing=len(crossed),
        crossing_pixels=int(n[np.searchsorted(key, crossed)].sum()),
    )
