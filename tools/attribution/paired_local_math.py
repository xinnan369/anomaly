"""Label-free TASK-016 grid readout, rewards, and fixed-area rank transfer."""
import numpy as np
from . import miispr_math as mm
from .fixed_area_math import transfer, require

OFFSETS = [(dy, dx) for dy in (-7, 0, 7) for dx in (-7, 0, 7) if (dy, dx) != (0, 0)]


def contrast(z):
    z = np.asarray(z, dtype=np.float64)
    require(z.ndim >= 2 and min(z.shape[-2:]) > 0 and np.isfinite(z).all())
    yd, xd = map(np.arange, z.shape[-2:])
    avg = np.zeros_like(z)
    for dy, dx in OFFSETS:
        avg += z[..., (yd + dy).clip(0, len(yd)-1)[:, None], (xd + dx).clip(0, len(xd)-1)]
    return np.maximum(z - avg / 8, 0)


def reward(e, f, groups):
    require(e.shape == f.shape and e.ndim >= 1 and e.shape[0] == 10)
    require(np.isfinite(e).all() and np.isfinite(f).all() and min(e.min(), f.min()) >= 0)
    require([len(k) for k in groups] == [3, 3, 4] and sorted(np.concatenate(groups)) == list(range(10)))
    same = np.minimum(e, f).sum(axis=0, dtype=np.float64) / 10
    mix = np.zeros_like(same)
    for ix in groups:
        for l in ix:
            for k in ix:
                mix += np.minimum(e[l], f[k]) / (10 * len(ix))
    separate = (e + f).sum(axis=0, dtype=np.float64) / 20
    require(np.allclose(separate - same, abs(e-f).sum(axis=0)/20, rtol=0, atol=2e-12))
    return same, mix, separate


def paired_readout(base, shifted, groups):
    require(base.shape == (10, 32, 32) and len(shifted)==3)
    require([len(k) for k in groups] == [3,3,4] and sorted(np.concatenate(groups)) == list(range(10)))
    require(np.isfinite(base).all())
    raw = mm.lift(base.astype(np.float64))
    X = mm.pixels(raw.astype(np.float32).reshape(10, -1))
    Y = np.empty_like(X)
    for s, (g, arr) in enumerate(zip(groups, shifted), 1):
        dx, dy = mm.PHASES[s]
        require(arr.shape==(10, 32-dy, 32-dx) and np.isfinite(arr).all())
        u = (np.arange(63)-dx)/2
        v = (np.arange(63)-dy)/2
        grid = mm.interpolate(arr[g].astype(np.float64), u, v)
        Y[g] = mm.pixels(grid.astype(np.float32).reshape(len(g), -1))
    return X, Y


def view_rank(p, b, a, extra):
    require(p.shape == b.shape == a.shape == extra.shape and p.ndim == 2)
    require(np.isfinite(extra).all() and np.isfinite(b).all() and np.isfinite(a).all() and np.isfinite(p).all())
    perm = np.lexsort((a.ravel(), b.ravel(), (b.astype(np.float64) + extra).ravel()))
    values = np.sort(p, axis=None)
    out = np.empty_like(values)
    out[perm] = values
    require(np.array_equal(np.sort(out), values))
    return out.reshape(p.shape)


def base_rank(a, b):
    require(a.shape == b.shape and a.ndim == 3)
    p = transfer(a, b)
    for i in range(len(p)):
        require(np.array_equal(p[i],view_rank(p[i], b[i], a[i], np.zeros_like(p[i]))))
    return p


def high_count(base, high):
    require(base.shape==(10,32,32) and np.isfinite(high))
    return (base > high).sum(axis=0, dtype=np.uint8).repeat(7, 0).repeat(7, 1)
