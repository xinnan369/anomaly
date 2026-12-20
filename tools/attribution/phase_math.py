"""Frozen TASK-019 selection and phase mathematics (no asset I/O)."""
from functools import lru_cache
from itertools import combinations

import numpy as np

PHASES = ("O", "H", "V", "D")
SHIFTS = dict(zip(PHASES, ((0, 0), (0, 1), (1, 0), (1, 1))))
LAMPS = tuple(range(1, 11))
EDGES = tuple(combinations(LAMPS, 2))
PLUS = {"C": ("O", "D"), "H": ("O", "H"), "V": ("O", "V")}
SEED = 420190


def align(grid, phase):
    """Bilinear native-grid readout, clamped to valid endpoints."""
    dy, dx = SHIFTS[phase]
    z = np.asarray(grid, dtype=np.float64)
    if z.shape != (32 - dy, 32 - dx) or not np.isfinite(z).all():
        raise ValueError("invalid selected native map")
    y = np.clip((np.arange(63) - dy) / 2, 0, z.shape[0] - 1)
    x = np.clip((np.arange(63) - dx) / 2, 0, z.shape[1] - 1)
    yi, xi = y.astype(int), x.astype(int)
    yj, xj = np.minimum(yi + 1, z.shape[0] - 1), np.minimum(xi + 1, z.shape[1] - 1)
    a, b = (y - yi)[:, None], (x - xi)[None, :]
    return ((1 - a) * ((1 - b) * z[yi[:, None], xi] + b * z[yi[:, None], xj])
            + a * ((1 - b) * z[yj[:, None], xi] + b * z[yj[:, None], xj]))


def _keys(keys):
    order = {p: i for i, p in enumerate(PHASES)}
    return tuple(sorted(keys, key=lambda k: (k[0], order[k[1]])))


def _cut(pos, plus):
    neg = tuple(p for p in PHASES if p not in plus)
    return _keys((l, p) for l in LAMPS for p in (plus if l in pos else neg))


def _paired_cut(pairs, signs, plus):
    return _cut({i if s == 1 else j for (i, j), s in zip(pairs, signs)}, plus)


def score(slices, selected):
    """Only request the 20 selected keys; never inspect unselected values."""
    selected = tuple(map(tuple, selected))
    if (len(selected) != 20 or len(set(selected)) != 20
            or any(l not in LAMPS or p not in PHASES for l, p in selected)
            or any(sum(k[0] == l for k in selected) != 2 for l in LAMPS)):
        raise ValueError("expected exactly two distinct phases per lamp")
    z = np.zeros((63, 63), np.float64)
    for l, p in _keys(selected):
        z += align(slices[l, p], p)
    result = (z / 20).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite selected readout")
    return result


def _array(aligned):
    a = np.asarray(aligned, dtype=np.float64)
    if a.ndim != 5 or a.shape[1:3] != (10, 4) or not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite N x 10 x 4 x Y x X aligned maps")
    return a


def _effect(a, family):
    o, h, v, d = np.moveaxis(a, 2, 0)
    if family == "C":
        return (o - h - v + d) / 4
    if family == "H":
        return (o + h - v - d) / 4
    if family == "V":
        return (o - h + v - d) / 4
    raise ValueError("unknown pair family")


@lru_cache(maxsize=None)
def matchings(lamps=LAMPS):
    """Generate lexicographically ordered perfect matchings."""
    if not lamps:
        return ((),)
    return tuple(((lamps[0], j),) + tail for j in lamps[1:]
                 for tail in matchings(tuple(i for i in lamps[1:] if i != j)))


def _rng(class_index, view, stream):
    if not (0 <= class_index < 10 and 0 <= view < 12):
        raise ValueError("invalid class/view index")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [SEED, class_index, view, stream])))


def design(aligned_fit, class_index, view, family="C"):
    """Construct a JSON-ready record from the authorized aligned fit cohort."""
    w = _effect(_array(aligned_fit), family)
    costs = [float(np.mean((w[:, i - 1] - w[:, j - 1]) ** 2)) for i, j in EDGES]
    if not np.isfinite(costs).all():
        raise ValueError("nonfinite design costs")
    c = dict(zip(EDGES, costs))
    ranked = sorted((sum(c[e] for e in p), p) for p in matchings())
    best, pairs = ranked[0]
    signs = tuple(2 * int(i) - 1 for i in _rng(class_index, view, 0).integers(
        0, 2, size=5, dtype=np.int64))
    return dict(family=family, class_index=int(class_index), view=int(view),
                costs=costs, edges=EDGES, best=best, second=ranked[1][0],
                ties=sum(cost == best for cost, _ in ranked), pairs=pairs,
                signs=signs, selected=_paired_cut(pairs, signs, PLUS[family]))


def selections(designC, designH, designV, class_index, view):
    plus = PLUS["C"]
    pos = set(map(int, _rng(class_index, view, 1).permutation(10)[:5] + 1))
    flipped = [-s for s in designC["signs"]]
    return dict(C20=_keys(map(tuple, designC["selected"])),
                H20=_keys(map(tuple, designH["selected"])),
                V20=_keys(map(tuple, designV["selected"])),
                R20=_cut(pos, plus), D20=_cut(set(LAMPS), plus),
                Cflip=_paired_cut(designC["pairs"], flipped, plus))


def errors(aligned, designs):
    """Per-object node MSE in exact-arithmetic design notation, computed in FP64."""
    a = _array(aligned)
    out = {}
    for family in PLUS:
        w = _effect(a, family)
        pairs = designs[family]["pairs"]
        out["E_" + family] = sum(
            ((w[:, i - 1] - w[:, j - 1]) ** 2).mean(axis=(1, 2))
            for i, j in pairs) / 100
        if family == "C":
            out["E_R"] = sum(
                ((w[:, i - 1] - w[:, j - 1]) ** 2).mean(axis=(1, 2))
                for i, j in EDGES) / 900
    f40 = a.mean(axis=(1, 2))
    first = designs["C"]
    for method, keys in selections(first, designs["H"], designs["V"],
                                    first["class_index"], first["view"]).items():
        sampled = sum(a[:, l - 1, PHASES.index(p)] for l, p in keys) / 20
        out[method] = ((sampled - f40) ** 2).mean(axis=(1, 2))
    return out
