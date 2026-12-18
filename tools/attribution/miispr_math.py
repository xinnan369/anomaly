"""MI-ISPR geometry and finite-population estimators. No asset reads."""

import numpy as np
import torch
from torch.nn import functional as F

PHASES = ((0, 0), (1, 0), (0, 1), (1, 1))
KEYS = ["M0", "M1", "M2", "M3", "M4", "M5", "G"]
NS = [3, 3, 4]
SEED = 420130


def shift(x, s):
    dx, dy = PHASES[s]
    if s == 0:
        return x
    return F.pad(x, (0, 7 * dx, 0, 7 * dy), mode="reflect")[..., 7 * dy :, 7 * dx :]


def slot(s):
    dx, dy = PHASES[s]
    return slice(dy, None, 2), slice(dx, None, 2)


def lift(a):
    # Insert arithmetic midpoints along each axis.
    b = np.empty((*a.shape[:-2], 63, 63), dtype=a.dtype)
    b[..., ::2, ::2] = a
    b[..., ::2, 1::2] = (a[..., 1:] + a[..., :-1]) * 0.5
    b[..., 1::2, :] = (b[..., :-1:2, :] + b[..., 2::2, :]) * 0.5
    return b


def interpolate(a, x, y):
    def blend(b, u, axis):
        u = u.clip(0, b.shape[axis] - 1)
        i = np.floor(u).astype(int)
        t = (u - i).astype(b.dtype)
        if axis == -2:
            t = t[:, None]
        return (
            b.take(i, axis) * (1 - t)
            + b.take(np.minimum(i + 1, b.shape[axis] - 1), axis) * t
        )

    return blend(blend(a, x, -1), y, -2)


def pixels(a):
    side = round(a.shape[-1] ** 0.5)
    v = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).reshape(
        -1, 1, side, side
    )
    if side != 63:
        return (
            F.interpolate(v, size=224, mode="bilinear", align_corners=False)
            .numpy()
            .reshape(*a.shape[:-1], 224, 224)
        )
    # Evaluate the base with the exact R2 kernel. Interpolate the difference
    # from its linear subdivision, avoiding a second rounding of the base.
    u = (np.arange(224) + 0.5 - 3.5) / 3.5
    pieces = []
    for t in v[:, 0].split(24):
        b = t[:, ::2, ::2].contiguous()
        anchor = F.interpolate(
            b[:, None], size=224, mode="bilinear", align_corners=False
        )[:, 0].numpy()
        pieces.append(anchor + interpolate(t.numpy() - lift(b.numpy()), u, u))
    return np.concatenate(pieces).reshape(*a.shape[:-1], 224, 224)


def partitions(p):
    a = np.asarray(p)
    return a[..., (np.arange(10)[:, None] + np.arange(10)) % 10]


def groups(p):
    return np.split(p, [3, 6], axis=-1)


def design(base, ci, j):
    aux = base.astype(float).mean(0).reshape(10, -1)
    seeds = np.random.SeedSequence([SEED, ci, j]).spawn(3)
    rnd, cand, draw = [np.random.default_rng(x) for x in seeds]
    order = np.stack([cand.permutation(10) for _ in range(64)])
    scores = np.zeros(64)
    for i, p in enumerate(order):
        scores[i] = sum(
            ((aux[g].mean(1) - aux.mean(0)) ** 2).mean(1).sum()
            for g in groups(partitions(p))
        )
    best = int(scores.argmin())
    rot = int(draw.integers(10))
    return dict(
        random=rnd.permutation(10).tolist(),
        candidates=order.tolist(),
        loss=scores.tolist(),
        winner=best,
        rotation=rot,
    )


def validate(d):
    p = np.asarray(d["candidates"])[d["winner"]]
    cyc = partitions(p)
    rnd = np.array(d["random"])
    if sorted(rnd) != list(range(10)) or not all(
        np.all(np.bincount(a.ravel(), minlength=10) == n)
        for a, n in zip(groups(cyc), NS)
    ):
        raise ValueError("BLOCKED_BALANCED_DESIGN")
    return groups(rnd), groups(cyc[d["rotation"]]), groups(cyc)


def reconstruct(base, avg, ys, d):
    rand, bal, _ = validate(d)
    anchor = lift(avg)
    b = lift(base)
    full, direct, cv, balanced = [anchor.copy() for _ in range(4)]
    tta = anchor.astype(float) * 0.5
    for s, (y, r, h) in enumerate(zip(ys, rand, bal), 1):
        ix = slot(s)
        z = b[..., *ix]
        residual = y - z
        full[..., *ix] = y.mean(1)
        direct[..., *ix] = y[:, r].mean(1)
        cv[..., *ix] = anchor[..., *ix] + residual[:, r].mean(1)
        balanced[..., *ix] = anchor[..., *ix] + residual[:, h].mean(1)
        dx, dy = PHASES[s]
        tta += (
            interpolate(
                y[:, r].astype(float).sum(1),
                (np.arange(63) - dx) / 2,
                (np.arange(63) - dy) / 2,
            )
            / 20
        )
    return [avg, full, tta.astype(np.float32), direct, cv, balanced]


def stats(y, b, cyc, rand, bal):
    # Node arrays [object,light,y,x]. Uniform rotations, population variance.
    n = cyc.shape[1]
    y = y.astype(float)
    b = b.astype(float)
    res = y - b

    def variants(z):
        v = z.var(1, ddof=1)
        truth = z.mean(1)
        errors = np.stack([z[:, r].mean(1) - truth for r in cyc])
        if abs(errors.mean(0)).max() > 1e-11:
            raise ValueError("BLOCKED_BALANCED_DESIGN")
        return (
            v,
            v * ((1 - n / 10) / n),
            (errors**2).mean(0),
            (z[:, rand].mean(1) - truth) ** 2,
            (z[:, bal].mean(1) - truth) ** 2,
        )

    vy, vd, bd, md, hd = variants(y)
    vr, vc, bc, mc, hc = variants(res)
    cov = ((b - b.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).sum(1) / 9
    benefit = 2 * cov - b.var(1, ddof=1)
    np.testing.assert_allclose(benefit, vy - vr, atol=1e-12)
    return dict(
        Yvar=vy,
        resvar=vr,
        benefit=benefit,
        direct=vd,
        cv=vc,
        balanced_direct=bd,
        balanced_cv=bc,
        m3=md,
        m4=mc,
        balanced_sample_direct=hd,
        m5=hc,
    )


def sparse(y, limit, cyc, r, h):
    active = y > limit
    count = active.sum(1)
    for n in (1, 2, 3):
        keep = count == n
        miss = np.stack([~active[:, ix].any(1) for ix in cyc])
        yield dict(
            lights=n,
            n=int(keep.sum()),
            miss_random=int((keep & ~active[:, r].any(1)).sum()),
            miss_balanced=int((keep & ~active[:, h].any(1)).sum()),
            miss_over_ten=int(miss[:, keep].sum()),
        )
