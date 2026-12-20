"""Synthetic independent checks for TASK-019 phase contracts."""
from functools import lru_cache
from itertools import combinations, product

import numpy as np
from unittest import TestCase

from tools.attribution import phase_math as m


@lru_cache(maxsize=None)
def _independent_pairs(lamps):
    if len(lamps) == 2:
        return ((lamps,),)
    # Peel the largest lamp, unlike production which peels the smallest.
    tail = lamps[-1]
    return tuple(sorted(tuple(sorted(p + ((l, tail),)))
                        for l in lamps[:-1]
                        for p in _independent_pairs(tuple(x for x in lamps[:-1] if x != l))))


def test_exhaustive_300_seeded_maps():
    rng = np.random.default_rng(420190)
    perms = _independent_pairs(tuple(range(1, 11)))
    assert len(perms) == len(set(perms)) == 945
    idx = np.asarray(perms) - 1
    signs = np.asarray(list(product((-1, 1), repeat=5)))
    balanced = np.full((252, 10), -1.)
    for j, pos in enumerate(combinations(range(10), 5)):
        balanced[j, list(pos)] = 1.
    cases = [(0, 3), (0, 1), (0, 2)]
    for case in range(300):
        a = rng.normal(size=(1, 10, 4, 1 + case % 3, 1 + case % 4))
        design = {f: m.design(a, case % 10, case % 12, f) for f in "CHV"}
        observed = m.errors(a, design)
        base = np.sum(a[0], axis=(0, 1)) / 40
        for f, pos in zip("CHV", cases):
            neg = tuple(j for j in range(4) if j not in pos)
            x = a[0].reshape(10, 4, -1)
            w = (x[:, pos].mean(axis=1) - x[:, neg].mean(axis=1)) / 2
            d = w[idx[..., 0]] - w[idx[..., 1]]
            best = np.mean(d ** 2, axis=-1).sum(axis=-1).min()
            assert abs(design[f]["best"] - best) <= 1e-10
            chosen = np.asarray(design[f]["pairs"]) - 1
            delta = w[chosen[:, 0]] - w[chosen[:, 1]]
            e = signs @ delta / 10
            assert np.max(np.abs(e.mean(axis=0))) <= 1e-10
            assert abs(np.mean(e ** 2) - observed["E_" + f][0]) <= 1e-10
            if f == "C":
                assert abs(np.mean((balanced @ w / 10) ** 2) - observed["E_R"][0]) <= 1e-10
                assert observed["E_C"][0] <= observed["E_R"][0] + 1e-10
            for s in signs:
                plus = {a0 if sg == 1 else b0 for (a0, b0), sg in zip(chosen, s)}
                sampled = np.mean([a[0, l, p] for l in range(10)
                                   for p in (pos if l in plus else neg)], axis=0)
                expected = base + (s @ delta).reshape(base.shape) / 10
                np.testing.assert_allclose(sampled, expected, rtol=0, atol=1e-10)
        sl = m.selections(*(design[f] for f in "CHV"), case % 10, case % 12)
        assert not (set(sl["C20"]) & set(sl["Cflip"]))
        for method in ("C20", "Cflip", "R20", "H20", "V20"):
            assert all(sum(p == j for _, p in sl[method]) == 5 for j in m.PHASES)


def test_geometry_against_scalar_reference():
    for phase, (dy, dx) in m.SHIFTS.items():
        z = np.arange((32-dy)*(32-dx)).reshape(32-dy, 32-dx) ** 2
        result = m.align(z, phase)
        for j, i in product(range(63), repeat=2):
            y = min(z.shape[0] - 1, max(0, (j - dy) / 2))
            x = min(z.shape[1] - 1, max(0, (i - dx) / 2))
            jy, ix = int(y), int(x)
            expected = sum(z[min(jy + a, z.shape[0] - 1), min(ix + b, z.shape[1] - 1)]
                           * [(1 - y + jy), y - jy][a] * [(1 - x + ix), x - ix][b]
                           for a, b in product((0, 1), repeat=2))
            assert abs(expected - result[j, i]) <= 1e-10


def test_isolated_cuts_and_invariance():
    grids = {(l, p): np.ones((32 - dy, 32 - dx)) * (l + k)
             for l in m.LAMPS for k, (p, (dy, dx)) in enumerate(m.SHIFTS.items())}
    aligned = np.asarray([[m.align(grids[l, p], p) for p in m.PHASES] for l in m.LAMPS])
    a = aligned[None]
    d = {f: m.design(a, 0, 0, f) for f in "CHV"}
    assert d["C"]["pairs"] == ((1,2),(3,4),(5,6),(7,8),(9,10))
    assert d["C"]["ties"] == 945
    for name, selected in m.selections(d["C"], d["H"], d["V"], 0, 0).items():
        restricted = {k: grids[k] for k in selected}
        score = m.score(restricted, selected)
        np.testing.assert_array_equal(score, m.score(dict(reversed(list(restricted.items()))),
                                                   reversed(selected)))
        with_noise = {k: grids[k] if k in restricted else np.full_like(grids[k], np.nan)
                      for k in grids}
        np.testing.assert_array_equal(score, m.score(with_noise, selected))
        with TestCase().assertRaises(ValueError):
            m.score(grids, selected[:-1] + (selected[0],))
        k = selected[0]
        with_noise[k] = np.full_like(grids[k], np.inf)
        with TestCase().assertRaises(ValueError):
            m.score(with_noise, selected)


def test_constant_single_lamp_main_effects_and_ap_counterexample():
    transform = np.asarray([1., -1., -1., 1.])[None, None, :, None, None]
    all_same = np.broadcast_to(transform, (2,10,4,2,2))
    single = all_same.copy()
    single[:, 1:] = 0
    for a, e in [(all_same, 0), (single, .01)]:
        d = {f: m.design(a, 0, 0, f) for f in "CHV"}
        err = m.errors(a, d)
        np.testing.assert_allclose(err["E_C"], e, atol=1e-10, rtol=0)
        np.testing.assert_allclose(err["E_R"], e, atol=1e-10, rtol=0)
    for effect in ([1,-1,1,-1], [1,1,-1,-1]):
        a = np.broadcast_to(np.asarray(effect).reshape(1,1,4,1,1), (1,10,4,2,2))
        d = {f: m.design(a, 0, 0, f) for f in "CHV"}
        assert m.errors(a, d)["C20"][0] == 0
    # With one positive among two strictly ranked pixels, AP is 1/rank.
    # The same fixed complementary draw swaps ranks; reversing the label
    # swaps whether the fixed draw gains or loses AP.
    a = np.zeros((1,10,4,1,2))
    a[..., 0] = 1.
    a[..., 1] = 1.1
    d = m.design(a, 0, 0, "C")
    chosen = [p for l, p in d["selected"] if l == 1]
    a[:, 0, :, 0, 0] += [2. if p in chosen else -2. for p in m.PHASES]
    f = a.mean(axis=(1,2)).ravel()
    c = np.mean([a[:, l-1, m.PHASES.index(p)] for l,p in d["selected"]], axis=0).ravel()
    rank = lambda arr, pos: 1 / (1 + np.sum(arr > arr[pos]))
    assert (rank(f,0), rank(c,0), rank(f,1), rank(c,1)) == (.5,1.,1.,.5)
