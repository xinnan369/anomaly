"""Locked endpoints. Inference has no access to this module's targets."""

from pathlib import Path
import hashlib
import numpy as np
import torch
from scipy.ndimage import label
from . import (
    readout as rr,
    ap_diagnosis as ap,
    decoupled as de,
    p2_metrics as p2,
    paired_local as pl,
)
from .resolution import B, P, flags, read, rows, rng
from .fixed_area_math import require
from .context_stats import D, METHODS, FIXED, dev, decide, effects, totals
from .connected_reconstruction import EDGE, H, REG, ASSET, ERR


def fixed(c, ids, data, cut, logs, stage, m=None, y=None, regs=()):
    vals = {k: np.zeros((len(ids), 8)) for k in FIXED}
    old = {}
    if stage == "test":
        old = {
            z["identity"]: z
            for z in rows(D / f"test-area-{c}.csv")
            if z["method"] == "P"
        }
    for i, u in enumerate(ids):
        mask = np.zeros_like(data["A"][i], bool) if m is None else m[i]
        normal = y is None or not y[i]
        for k in FIXED:
            x = data[k][i]
            t = cut["B" if k == "B" else "A"]
            f = x > t
            K = int(f.sum())
            TP = int((mask & f).sum())
            L = int(mask.sum())
            tag = dict(category=c, identity=u, method=k, label=int(not normal))
            if k == "P" and old:
                require((K, TP) == (int(old[u]["K"]), int(old[u]["TP"])), REG)
            if k in ["An", "Pn"] and normal:
                require(bool(K) == bool(vals["P"][i, 1]), REG + " alert")
            if k not in ("A", "B", "P", "An"):
                ref = data["An"][i] > t
                require(
                    K == ref.sum()
                    and TP - (ref & mask).sum()
                    == (~mask & ref).sum() - (~mask & f).sum(),
                    ERR,
                )
            counts = []
            maxima = []
            for j, b in enumerate(f):
                lab, n = label(b, np.ones((3, 3)))
                peak = int(np.bincount(lab.ravel())[1:].max(initial=0))
                counts.append(n)
                maxima.append(peak)
                hit = int((b & mask[j]).sum())
                logs["views"].append(
                    dict(
                        **tag,
                        view=j,
                        K=int(b.sum()),
                        TP=hit,
                        FP=int(b.sum()) - hit,
                        domains=n,
                        maximum=peak,
                        edge=int(b[EDGE].sum()),
                        positive=int(mask[j].sum()),
                    )
                )
            cov = [(f[j].ravel()[ix].mean(), size) for a, j, ix, size in regs if a == i]
            pro = sum(z for z, _ in cov)
            tiny = [z for z, s in cov if s == "tiny"]
            vals[k][i] = [K / f.size, K > 0, TP, L, pro, len(cov), sum(tiny), len(tiny)]
            logs["area"].append(
                dict(
                    **tag,
                    K=K,
                    L=L,
                    TP=TP,
                    FP=K - TP,
                    domains=sum(counts),
                    maximum=max(maxima),
                    edge=int(f[:, EDGE].sum()),
                    views=int(f.any((1, 2)).sum()),
                    PROsum=pro,
                    regions=len(cov),
                    tinysum=sum(tiny),
                    tiny=len(tiny),
                    threshold=t,
                    delta_A=K - int((data["A"][i] > cut["A"]).sum()),
                )
            )
    return vals


def mechanisms(c, data, high, gp, cut, logs):
    # Evaluate all disjoint bands with a single pass through each object.
    bands = ["positive", "normal", "abnormal_empty", "far", "7-14px", "7px"]
    lamps = ["0", "1-3", "4-6", "7-10"]
    lookup = np.array([0, 1, 2, 3, 3, 4, 5])
    agg = {k: np.zeros((24, 6), np.int64) for k in FIXED}
    for i, z in enumerate(gp):
        h = high[i]
        bins = (4 * lookup[z] + np.searchsorted([0, 3, 6, 10], h)).ravel()
        pos = (z == 0) & (h <= 3)
        close = z == 6
        for j in range(12):
            a = data["g"][i, j][pos[j]]
            b = data["g"][i, j][close[j]]

            def describe(v):
                return (
                    [len(v), v.mean(), *np.quantile(v, [0.25, 0.5, 0.75])]
                    if len(v)
                    else [0, None, None, None, None]
                )

            logs["paired"].append(
                dict(
                    category=c,
                    index=i,
                    view=j,
                    paired=int(len(a) > 0 and len(b) > 0),
                    **{
                        name + "_" + key: v
                        for name, vec in [("weak", a), ("near", b)]
                        for key, v in zip(
                            ("n", "mean", "q25", "q50", "q75"), describe(vec)
                        )
                    },
                )
            )

        def count(f):
            return np.bincount(bins[f.ravel()], minlength=24)

        p = data["P"][i] > cut["A"]
        pn = data["Pn"][i] > cut["A"]
        for k in FIXED:
            f = data[k][i] > cut["B" if k == "B" else "A"]
            agg[k] += np.stack(
                [
                    np.bincount(bins, minlength=24),
                    count(f),
                    count(f & ~p),
                    count(p & ~f),
                    count(f & ~pn),
                    count(pn & ~f),
                ],
                1,
            )
        for key in ("g", "m", "hard_gap", "zero", "nearzero", "identity", "shift"):
            values = data[key][i]
            if i == 0:
                agg[key] = np.zeros(24)
            agg[key] += np.bincount(bins, weights=values.ravel(), minlength=24)
    for k in FIXED:
        for index, (n, total, a, b, d, e) in enumerate(agg[k]):
            logs["bands"].append(
                dict(
                    category=c,
                    method=k,
                    band=bands[index // 4],
                    lamps=lamps[index % 4],
                    n=n,
                    K=total,
                    added_P=a,
                    cleared_P=b,
                    added_Pn=d,
                    cleared_Pn=e,
                )
            )
    for index, n in enumerate(agg["P"][:, 0]):
        logs["signal"].append(
            dict(
                category=c,
                band=bands[index // 4],
                lamps=lamps[index % 4],
                n=n,
                **{
                    k: v[index] / n if n else None
                    for k, v in agg.items()
                    if k not in FIXED
                },
            )
        )


def score(c, i, ids, data, high, target, cut, sealed, logs, g):
    # This function exclusively loads labels/masks, after all candidate scores are fixed.
    with np.load(target) as f:
        require(f["objects"].tolist() == ids, ASSET)
        m, y, meta = f["masks"], f["labels"], f["metadata"]
    n = len(ids)
    require(
        m.shape == (n, 12, 224, 224)
        and m.dtype == bool
        and y.shape == (n,)
        and meta.shape == (n, 12)
        and not m[y == 0].any(),
        ASSET,
    )
    h = next(
        z["mask_sha256"]
        for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"]
        if z["category"] == c
    )
    require(hashlib.sha256(m.tobytes()).hexdigest() == h, ASSET)
    earlier = [v for v in rows(P / "objects.csv") if v["category"] == c]
    native = [v for v in rows(H / f"test-objects-{c}.csv") if v["method"] == "M0"]
    require(
        [v["identity"] for v in native] == ids
        and [v["identity"] for v in earlier] == ids,
        REG,
    )
    obj = np.array([float(v["raw_score"]) for v in native])
    t = read(B / "thresholds.json")[c][0]["object"]
    fire = flags(obj, t)
    require(
        all(
            float(v["score"]) == obj[j]
            and float(v["threshold"]) == t
            and int(v["trigger"]) == fire[j]
            and int(v["label"]) == y[j]
            for j, v in enumerate(earlier)
        ),
        REG,
    )
    regs = rr.st.surfaces(m)
    totals = de.totals(m, y, fire, regs)
    require(
        all(
            int(v[k]) == totals[k][j, 1]
            for j, v in enumerate(earlier)
            for k in ("pixels", "nonempty", "all", "tiny", "small", "large")
        ),
        REG,
    )
    pop = dict(
        category=c,
        n=n,
        normal=int((y == 0).sum()),
        abnormal=int((y == 1).sum()),
        views=meta.size,
        pixels=m.size,
        positive=int(m.sum()),
        regions=len(regs),
        tiny=sum(k == "tiny" for _, _, _, k in regs),
        fp=int(fire[y == 0].sum()),
        fn=int((~fire[y == 1]).sum()),
        normal_alert=int((data["P"][y == 0] > cut["A"]).any((1, 2, 3)).sum()),
    )
    logs["population"].append(pop)
    w = p2.bootstrap_weights(y, rng(420123, i), 10000)
    require(np.array_equal(w, sealed), ASSET)
    w = np.vstack([np.ones(n, np.int16), w])
    vals = fixed(c, ids, data, cut, logs, "test", m, y, regs)
    out = pl.ba.stats_draws(vals, w, y)
    gp, _ = ap.groups(m, y)
    mechanisms(c, data, high, gp, cut, logs)
    g.check()
    group = torch.as_tensor(gp, device=g.device)
    totals = np.bincount(gp.ravel(), minlength=7)
    historical = {
        (z["method"], z["metric"]): float(z["point"])
        for z in rows(D / f"test-effects-{c}.csv")
        if z["point"]
    }
    oldnear = {
        (float(z["target"]), int(z["radius"])): z
        for z in rows(D / "test-near.csv")
        if z["category"] == c and z["method"] == "P"
    }
    pcut = None
    for k in ("P", *(k for k in METHODS if k != "P")):
        g.check()
        x = data[k]
        v = torch.as_tensor(x, device=g.device)
        key, hh, pp, tt = rr.count_tables(v, group)
        z = de.aps(pp, tt, w, fire, g)
        for j, name in enumerate(("AP", "rejection", "conditional", "gate_coverage")):
            out[k, name] = z[:, j]
        if c in ("Bird", "Car"):
            re = [0, 1, -1]
            for j, active in enumerate((np.ones(n, bool), fire)):
                require(
                    np.max(abs(de.independent(x, m, w[re], active) - z[re, j]))
                    <= 1e-10,
                    REG + " direct AP",
                )
        loss = (hh * (np.diff(hh[0], prepend=0) / hh[0, -1] / hh.sum(0))).sum(1)
        require(
            abs(loss.sum() - 1) < 1e-10 and abs(loss[0] - z[0, 0]) < 1e-10,
            REG + " AP decomposition",
        )
        for rad in (7, 14, 28):
            logs["AP-loss"].append(
                dict(
                    category=c,
                    method=k,
                    radius=rad,
                    AP=loss[0],
                    **dict(zip("ABCD", ap.project(loss, rad)[1:])),
                )
            )
        for level in (0.5, 0.75, 0.9):
            at = np.searchsorted(hh[0], level * hh[0, -1])
            if k == "P" and level == 0.5:
                pcut = float(key[at])
            for rad in (7, 14):
                a = ap.project(hh[:, at], rad)
                d = ap.project(totals, rad)
                row = dict(
                    category=c,
                    method=k,
                    target=level,
                    radius=rad,
                    cut=float(key[at]),
                    recall=a[0] / d[0],
                    near=int(a[4]),
                    denominator=int(d[4]),
                    near_fpr=a[4] / d[4],
                    background=int(a[1:].sum()),
                    normal=int(a[1]),
                    empty=int(a[2]),
                )
                if k == "P":
                    old = oldnear[level, rad]
                    require(
                        row["near"] == int(old["near"])
                        and abs(row["near_fpr"] - float(old["near_fpr"])) < 1e-12,
                        REG + " near replay",
                    )
                logs["near"].append(row)
        if pcut is not None:
            require(pcut is not None, REG)
            at = x >= pcut
            for rad in (7, 14):
                a = ap.project(np.bincount(gp[at], minlength=7), rad)
                d = ap.project(totals, rad)
                logs["fixed-P50"].append(
                    dict(
                        category=c,
                        method=k,
                        radius=rad,
                        cut=pcut,
                        recall=a[0] / d[0],
                        near=int(a[4]),
                        denominator=int(d[4]),
                        near_fpr=a[4] / d[4],
                        background=int(a[1:].sum()),
                        normal=int(a[1]),
                        empty=int(a[2]),
                    )
                )
        del pp, tt, v
        pos, neg, official = p2.region_histograms(x, m, str(g.device))
        for lim, name in ((0.30, "pro30"), (0.05, "pro05")):
            parts = []
            for j in range(0, len(w), 128):
                g.check()
                b = w[j : j + 128].astype(float)
                parts.append(p2.integrate_histograms(b @ pos, b @ neg, lim))
            out[k, name] = np.concatenate(parts)
        require(abs(official - out[k, "pro30"][0]) < 1e-10, REG)
        if k in ("A", "B", "P"):
            for met in ("AP", "pro30", "pro05"):
                require(
                    abs(out[k, met][0] - historical[k, met]) <= 1e-7,
                    REG + " " + c + " " + k + " " + met,
                )
        if k in ("An", "Bn", "Pn"):
            require(
                abs(out[k, "AP"][0] - out[k[0], "AP"][0]) <= 0.0001 + 1e-12,
                REG + " encoding drift",
            )
        logs["operating"].extend(
            dict(category=c, method=k, **v0)
            for v0 in de.operating(x, m, y, np.ones(n, bool), regs)
        )
    return out


def summarize(stage, blocks, logs, peak):
    total = totals(logs["area"], logs["bands"])
    require(
        abs(total["An_K"] - total["A_K"]) * 1000 <= total["A_K"]
        and total["Pn_K"] == total["An_K"],
        REG + " K drift",
    )
    if stage == "calibration":
        require(total["P_K"] == total["A_K"] == 103456, REG)
        return "PASS", total
    logs["effects"] = effects(blocks)
    if stage == "development":
        require(total["P_K"] == 117830 and total["P_domains"] == 1269, REG)
        return dev(total, peak), total
    for k, n in dict(
        n=699,
        normal=200,
        abnormal=499,
        views=8388,
        pixels=420876288,
        positive=88383,
        regions=5681,
        tiny=5645,
        fp=20,
        fn=94,
        normal_alert=181,
    ).items():
        require(sum(z[k] for z in logs["population"]) == n, REG + " " + k)
    require(
        (total["P_K"], total["P_TP"], total["P_domains"], total["P_weak"])
        == (5581054, 69136, 4433, 1092),
        REG,
    )
    return decision(blocks, logs, total), total


def decision(blocks, logs, total):
    macro = {
        (v["method"], v["metric"]): v
        for v in logs["effects"]
        if v["category"] == "macro"
    }
    loo = [
        dict(
            excluded=c,
            difference=np.mean(
                [b["X-P", "AP"][0] for d, b in blocks.items() if c != d]
            ),
        )
        for c in blocks
    ]
    logs["loo"] = loo
    checks, state = decide(macro, logs["near"], loo, total)
    logs["decision"] = [dict(check=k, pass_=int(v)) for k, v in checks.items()]
    return state
