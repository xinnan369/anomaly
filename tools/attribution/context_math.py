"""Exact light-conditional normal reference selection on a single phase."""

from functools import lru_cache
import numpy as np
import torch
from . import miispr_math as mm
from .fixed_area_math import require, transfer, average

OFF = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
KEYS = ("m", "X", "L", "Z", "U", "H", "g")


def bounds(n, shift):
    return slice(max(0, -shift), min(n, n - shift)), slice(
        max(shift, 0), min(n, n + shift)
    )


def neighbors(x):
    # [light, h, w, reference, dy_dx]. Invalid pairs are zero in x.
    out = torch.zeros_like(x)
    h, w = x.shape[1:3]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                y, v = bounds(h, dy)
                z, u = bounds(w, dx)
                out[:, y, z].add_(x[:, v, u])
    return out


@lru_cache(maxsize=24)
def geometry(h, w, device):
    require(min(h, w) >= 4)
    a = torch.zeros((1, h, w, 1, 25), device=device, dtype=torch.bool)
    for j, (dy, dx) in enumerate(OFF):
        a[:, bounds(h, dy)[0], bounds(w, dx)[0], :, j] = True
    n = neighbors(a.double())
    require(bool((n[a] > 0).all()))
    return a, n


def distances(q, b):
    # Keep historical paired-light matmul axes. Exclusion precedes every reduction.
    n, l, h, w, d = q.shape
    require(
        q.shape[1:] == b.shape[1:]
        and q.dtype == b.dtype == torch.float32
        and l in (3, 4, 10)
    )
    z = q.new_zeros((n, l, h, w, len(b), 25))
    for j in range(0, l, 2):
        left = q[:, j : j + 2].permute(1, 2, 3, 0, 4)
        bank = b[:, j : j + 2].permute(1, 2, 3, 4, 0)
        for a, (dy, dx) in enumerate(OFF):
            y, v = bounds(h, dy)
            x, u = bounds(w, dx)
            z[:, j : j + 2, y, x, :, a] = (
                (2 - 2 * (left[:, y, x] @ bank[:, v, u]))
                .clamp_min_(0)
                .permute(3, 0, 1, 2, 4)
            )
    return z


def costs(d, gamma):
    require(
        d.ndim == 5
        and d.size(0) in (3, 4, 10)
        and d.size(-1) == 25
        and d.size(-2) in (17, 18)
        and d.dtype == torch.float32
        and np.isfinite(gamma)
        and gamma >= 0
    )
    require(bool(torch.isfinite(d).all()) and not bool((d < 0).any()))
    valid, n = geometry(*d.shape[1:3], d.device)
    p = d.new_tensor([gamma * (dy * dy + dx * dx) / 4 for dy, dx in OFF])
    D = (d + p).masked_fill_(~valid, torch.inf)
    raw = d.double().masked_fill_(~valid, 0)
    self_cost = neighbors(raw) / n.clamp_min(1)
    cross = (self_cost.sum(0, keepdim=True) - self_cost) / (len(d) - 1)
    center = (raw.sum(0, keepdim=True) - raw) / (len(d) - 1)
    return D, cross, self_cost, center, valid, n


def lexmin(v):
    return v.flatten(-2).min(-1)


def conflict(delta, c, valid):
    # Invalid D has +inf; the context minimum is finite everywhere.
    v = c.masked_fill(~valid, torch.inf)
    best, hard = lexmin(v)
    gap, chosen = lexmin(delta + (v - best[..., None, None]))
    return gap, chosen, hard


def reduce_one(d, gamma, full=True):
    D, C, L, Z, valid, n = costs(d, gamma)
    m, orig = lexmin(D)
    delta = D.double() - m[..., None, None]
    g, choice, hard = conflict(delta, C, valid)
    h = D.flatten(-2).gather(-1, hard[..., None])[..., 0].double()
    s = m.double() + g
    require(bool(((g >= 0) & (s <= h + 1e-12) & torch.isfinite(s)).all()))
    if not full:
        return s.float()
    out = dict(m=m, X=s.float(), H=h.float(), g=g)
    perm = C.roll(-1, -2)
    require(torch.equal(perm.roll(1, -2), C))
    for k, x in zip("LZU", (L, Z, perm)):
        out[k] = (m.double() + conflict(delta, x, valid)[0]).float()
    out.update(
        identity=(choice // 25 != orig // 25),
        shift=(choice % 25 != orig % 25),
        hard_gap=h - m,
        hard_identity=(hard // 25 != orig // 25),
        hard_shift=(hard % 25 != orig % 25),
    )
    return out


def eligible(d, exclude):
    if exclude is None:
        return d
    require(d.size(-2) == 18 and 0 <= exclude < 18)
    return torch.cat([d[..., :exclude, :], d[..., exclude + 1 :, :]], -2)


def readout(parts, groups):
    require(
        [len(g) for g in groups] == [3, 3, 4]
        and sorted(np.concatenate(groups).tolist()) == list(range(10))
    )
    base = parts[0]
    require(base.shape[1:] == (10, 32, 32))
    shift = []
    for i, (v, g) in enumerate(zip(parts[1:], groups, strict=True), 1):
        dx, dy = mm.PHASES[i]
        require(v.shape == (len(base), len(g), 32 - dy, 32 - dx))
        a = np.zeros((len(base), 10, 32 - dy, 32 - dx), dtype=base.dtype)
        a[:, g] = v
        shift.append(a)
    mean = base.mean(1)
    z = average(mean, shift, groups)
    return mm.pixels(mean.reshape(len(base), -1)), mm.pixels(z.reshape(len(base), -1))


def assign(anchor, score):
    require(anchor.shape == score.shape and anchor.shape[1:] == (12, 224, 224))
    return np.stack([transfer(x, y) for x, y in zip(anchor, score, strict=True)])
