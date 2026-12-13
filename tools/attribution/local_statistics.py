"""Prespecified seen-set falsification, gated on the sealed normal evaluation."""

from pathlib import Path
from importlib.metadata import version
import numpy as np
import torch
from tools.attribution import ap_diagnosis as ap
from tools.attribution import st_nrc_test_metrics as st
from tools.attribution import p2_metrics as p2
from tools.attribution.local_response import (
    R,
    OUT,
    BANK,
    ST,
    CFG,
    METHODS,
    CATS,
    stream,
    read,
    sha,
    records,
    require,
    table,
    save,
    interval,
)


def paired_auc(s, y, w):
    a = s[y == 1, None]
    b = s[y == 0][None, :]
    pair = (a > b).astype(float) + 0.5 * (a == b)
    wp = w[:, y == 1].astype(float)
    wn = w[:, y == 0].astype(float)
    return ((wp @ pair) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def direct(x, m, w):
    # Independent pixel-to-key accumulation vs per-object sorted background tables.
    p, t = p2.ap_tables(x, m)
    delta = w.astype(float) @ p
    total = w.astype(float) @ t
    return (delta * delta.cumsum(1) / np.maximum(total, 1)).sum(1) / delta.sum(1)


def histogram(x, m):
    return p2.region_histograms(x, m, "cuda")


def stats(x, m, gp, y, w, score, obj, t, guard):
    keys, h = ap.tables(x, gp)
    total = h.sum(0)
    point = ap.exact(h, np.ones((1, len(y))))[0]
    require(abs(point.sum() - 1) < 1e-9, "closure")
    p = np.diff(h[0], prepend=0, axis=1)
    den = h.sum(0)
    del h
    pos, neg, official = histogram(x, m)
    normal = y == 0
    pixel = (x > t[0]).mean((1, 2, 3))
    patch = (score > t[0]).mean((1, 2))
    over = (obj > t[1]).astype(float)
    chunks = []
    # FP64 matrix products on the exact integer counts. Thresholds never split ties.
    pt = torch.as_tensor(p, dtype=torch.float64, device="cuda")
    dt = torch.as_tensor(den, dtype=torch.float64, device="cuda")
    for j in range(0, len(w), 128):
        guard.check()
        b = w[j : j + 128].astype(float)
        wt = torch.as_tensor(b, device="cuda")
        delta = wt @ pt
        tp = delta.cumsum(1)
        value = ((delta * tp / (wt @ dt).clamp_min(1)).sum(1) / tp[:, -1]).cpu().numpy()
        base = b[:, normal] / normal.sum()
        pw, nw = b @ pos, b @ neg
        chunks.append(
            np.stack(
                [
                    value,
                    p2.integrate_histograms(pw, nw, 0.30),
                    p2.integrate_histograms(pw, nw, 0.05),
                    paired_auc(obj, y, b),
                    base @ pixel[normal],
                    base @ over[normal],
                    base @ patch[normal],
                ],
                1,
            )
        )
        guard.check()
    samples = np.vstack(chunks)
    require(
        np.isfinite(samples).all()
        and abs(samples[0, 0] - point[0]) < 1e-10
        and abs(samples[0, 1] - official) < 1e-10
        and abs(samples[0, 3] - st.binary_auc(y, obj)) < 1e-10,
        "metric regression",
    )
    return samples, keys, total, point, pixel, patch, over


METRICS = [
    "ap",
    "pro30",
    "pro05",
    "o_auc",
    "normal_pixel",
    "normal_object",
    "normal_patch",
]


def evaluate(guard):
    require(
        version("adeval") == "1.1.0" and torch.cuda.is_available(), "ADEval environment"
    )
    torch.set_num_threads(2)
    thresholds = read(R / "thresholds.json")
    prior = records(Path("results/ap_diagnosis/tables/metrics.csv"))
    hist = records(ST / "metrics.csv")
    regions = []
    ops = []
    checks = []
    loss = []
    points = []
    audit = []
    amounts = []
    examples = []
    all_draws = {}
    for c in CATS:
        guard.check(True)
        src = BANK / (c + "-targets.npz")
        require(
            sha(src) == read(ST / "external-hashes.json")[src.name]["sha256"], "mask"
        )
        with np.load(src) as f:
            ids = f["objects"].tolist()
            y = f["labels"].astype(int)
            m = f["masks"]
            meta = f["metadata"]
        with np.load(OUT / "score" / (c + ".npz")) as f:
            require(f["ids"].tolist() == ids, "id")
            maps = f["maps"]
            scores = f["scores"]
        require(
            m.shape == (len(ids), 12, 224, 224)
            and m.dtype == bool
            and (y == 0).sum() == 20,
            "targets",
        )
        flags = m.any((2, 3))
        reg = st.surfaces(m)
        gp, _ = ap.groups(m, y)
        sizes = np.bincount(gp.ravel(), minlength=7)
        require(sizes.sum() == m.size and sizes[0] == m.sum(), "partition")
        w = p2.bootstrap_weights(y, stream(420102, c), 10000)
        np.save(guard.folder / (c + "-weights.npy"), w)
        guard.check(True)
        w = np.vstack([np.ones(len(y), np.int16), w])
        audit.append(
            dict(
                category=c,
                objects=len(y),
                normal=int((y == 0).sum()),
                views=flags.size,
                pixels=m.size,
                positive=int(m.sum()),
                regions=len(reg),
                disagree=int((flags != meta).sum()),
            )
        )
        objects = []
        draws = []
        cover = {}
        for k, key in enumerate(METHODS):
            guard.check()
            tag = dict(category=c, method=key)
            t = [thresholds[c][key][j] for j in ("patch", "object")]
            v = maps[k]
            obj = scores[k]
            peaks = v.max(-1)
            # Resize a view at a time; each 16x16 plane is independent.
            x = np.empty(m.shape, np.float32)
            for j in range(12):
                guard.check()
                x[:, j] = st.resize(v[:, j])
                guard.check()
            require(np.isfinite(x).all(), "finite")
            if k == 0:
                raw = x.copy()
            samples, keys, total, point, pixel, patch, over = stats(
                x, m, gp, y, w, v, obj, t, guard
            )
            draws.append(samples)
            row = dict(
                **tag,
                **dict(zip(METRICS, samples[0], strict=True)),
                i_mask=st.binary_auc(flags, peaks),
                i_meta=st.binary_auc(meta, peaks),
            )
            if k in (0, 5):
                old = (
                    float(
                        next(
                            r["ap"]
                            for r in prior
                            if r["category"] == c and r["method"] == "raw_T2"
                        )
                    )
                    if k == 0
                    else float(
                        next(
                            r["pixel_ap"]
                            for r in hist
                            if r["category"] == c and r["method"] == "T2"
                        )
                    )
                )
                require(abs(old - point[0]) <= 1e-7, "archived AP")
                row["prior"] = old
            points.append(row)
            if c in ("Bird", "Car"):
                guard.check()
                indexes = [0, 1, 10000]
                other = direct(x, m, w[indexes])
                for j, d in zip(indexes, other, strict=True):
                    err = abs(samples[j, 0] - d)
                    require(err < 1e-10, "direct")
                    checks.append(dict(**tag, draw=j - 1, ap=d, error=err))
                guard.check()
            for i, ident in enumerate(ids):
                objects.append(
                    dict(
                        **tag,
                        identity=ident,
                        label=int(y[i]),
                        score=obj[i],
                        over=int(over[i]),
                        pixel=pixel[i],
                        patch=patch[i],
                    )
                )
            for r in [7, 14, 28]:
                values = ap.project(point, r)
                loss.append(
                    dict(
                        **tag,
                        radius=r,
                        **dict(zip("PABCD", values)),
                        **{
                            "n" + j: int(a)
                            for j, a in zip("PABCD", ap.project(sizes, r))
                        },
                    )
                )
            ops.extend(dict(**tag, **z) for z in ap.operating_rows(keys, total, sizes))
            if k == 4:
                for label, groups in zip(
                    "PABCD", [[0], [1], [2], [3, 4], [5, 6]], strict=True
                ):
                    mask = np.isin(gp, groups)
                    ref = raw[mask]
                    diff = ref - x[mask]
                    frac = np.divide(diff, ref, out=np.zeros_like(ref), where=ref > 0)
                    amounts.append(
                        dict(
                            category=c,
                            group=label,
                            n=len(ref),
                            mean=float(frac.mean(dtype=float)),
                            p95=float(np.quantile(frac, 0.95)),
                            maximum=float(frac.max()),
                            zero=float((diff == 0).mean()),
                            absolute=float(diff.mean(dtype=float)),
                        )
                    )
                    del mask, ref, diff, frac
            for cap in [0.001, 0.01]:
                fp = total[1:].sum(0)
                ok = np.flatnonzero(fp <= cap * (m.size - sizes[0]))
                tt = keys[ok[-1]] if len(ok) else np.inf
                cov = ap.region_stats(x, reg, tt)
                if k == 0:
                    cover[cap] = cov
                base = cover[cap]
                for size in ["all", "tiny", "small", "large"]:
                    ix = np.array([size == "all" or z[3] == size for z in reg])
                    rec = dict(
                        **tag,
                        limit=cap,
                        size=size,
                        n=int(ix.sum()),
                        threshold=float(tt) if len(ok) else None,
                    )
                    if ix.any():
                        a = cov[ix]
                        b = base[ix]
                        rec.update(
                            coverage=a.mean(),
                            hit=(a >= 0.5).mean(),
                            recovered=int(((a >= 0.5) & (b < 0.5)).sum()),
                            lost=int(((a < 0.5) & (b >= 0.5)).sum()),
                        )
                    regions.append(rec)
                if k == 4:
                    misses = np.flatnonzero((cov < 0.5) & (base >= 0.5))
                    if len(misses):
                        idx = min(misses, key=lambda q: (ids[reg[q][0]], reg[q][1], q))
                        i, j, indices, size = reg[idx]
                        examples.append(
                            dict(
                                category=c,
                                identity=ids[i],
                                angle=j * 30,
                                limit=cap,
                                size=size,
                                pixels=len(indices),
                                raw_coverage=base[idx],
                                corrected_coverage=cov[idx],
                                raw_mean=raw[i, j].ravel()[indices].mean(),
                                corrected_mean=x[i, j].ravel()[indices].mean(),
                            )
                        )
            del x
            guard.check()
        table("objects-" + c, objects)
        all_draws[c] = np.stack(draws, 1)
        np.save(guard.folder / (c + "-draws.npy"), all_draws[c])
        guard.check(True)
        print(c, "PASS", guard.report(), flush=True)
    require(
        [
            sum(a[k] for a in audit)
            for k in (
                "objects",
                "normal",
                "views",
                "pixels",
                "positive",
                "regions",
                "disagree",
            )
        ]
        == [699, 200, 8388, 420876288, 88383, 5681, 1820],
        "cohort",
    )
    for name, data in dict(
        cohort=audit,
        regions=regions,
        operating=ops,
        direct=checks,
        loss=loss,
        metrics=points,
        deductions=amounts,
        examples=examples,
    ).items():
        table(name, data)
    summarize(all_draws, loss, ops, points, guard)


def summarize(all_draws, loss, ops, points, guard):
    contrasts = []
    macro = []
    effects = []
    primary = []
    safety = {}
    for name, cats in [("all", CATS), ("noDoll", [c for c in CATS if c != "Doll"])]:
        guard.check(True)
        avg = np.mean([all_draws[c] for c in cats], axis=0)
        for k, key in enumerate(METHODS):
            row = dict(
                scope=name, method=key, **dict(zip(METRICS, avg[0, k], strict=True))
            )
            for field in ("i_mask", "i_meta"):
                row[field] = np.mean(
                    [
                        p[field]
                        for p in points
                        if p["method"] == key and p["category"] in cats
                    ]
                )
            macro.append(row)
        for r in [7, 14, 28]:
            for c in cats + ["macro"]:

                def mean(k, t):
                    return np.mean(
                        [
                            v[t]
                            for v in loss
                            if v["category"] in cats
                            and (c == "macro" or v["category"] == c)
                            and v["radius"] == r
                            and v["method"] == k
                        ]
                    )

                delta = {t: mean("L0", t) - mean("L4", t) for t in "ABCD"}
                gap = mean("L4", "P") - mean("L0", "P")
                require(abs(sum(delta.values()) - gap) < 1e-9, "delta")
                effects.append(dict(scope=name, category=c, radius=r, gap=gap, **delta))
        for c in cats + ["macro"]:
            sample = avg if c == "macro" else all_draws[c]
            for k in range(4):
                for j in range(7) if k == 0 else [0]:
                    v = sample[:, 4, j] - sample[:, k, j]
                    ci = interval(v)
                    rec = dict(
                        scope=name,
                        category=c,
                        control=METHODS[k],
                        metric=METRICS[j],
                        **ci,
                    )
                    if j == 0:
                        lo, hi = np.quantile(v[1:], [0.00625, 0.99375])
                        rec.update(low9875=lo, high9875=hi)
                        if c == "macro":
                            pos = sum(
                                int(all_draws[z][0, 4, j] > all_draws[z][0, k, j])
                                for z in cats
                            )
                            rec["positive"] = pos
                            if name == "all":
                                primary.append(
                                    bool(
                                        pos >= 7
                                        and v[0] >= CFG["ap_gate"][k]
                                        and lo > 0
                                    )
                                )
                    elif name == "all" and c == "macro" and j <= 5:
                        safety[METRICS[j]] = bool(
                            ci["low"] >= -0.01
                            if j <= 3
                            else ci["high"] <= (0.01 if j == 4 else 0.05)
                        )
                    contrasts.append(rec)
        guard.check(True)
    e = next(
        v
        for v in effects
        if v["scope"] == "all" and v["radius"] == 14 and v["category"] == "macro"
    )

    def fp(k, t, b):
        return np.mean(
            [v["fpr_" + b] for v in ops if v["target"] == t and v["method"] == k]
        )

    support = all(
        e[b] > 0
        and all(fp("L4", t, b) < fp("L0", t, b) for t in (0.1, 0.25, 0.5, 0.75, 0.9))
        for b in "BC"
    )
    status = (
        "GO_LOCAL_RESPONSE_EXPLORATORY" if all(primary) else "STOP_LIGHT_SPECIFIC_CLAIM"
    )
    if not primary[0] or not all(safety.values()):
        status = "STOP_LOCAL_RESPONSE"
    table("contrasts", contrasts)
    table("macro", macro)
    table("effects", effects)
    save(
        R / "decision.json",
        dict(
            status=status,
            primary=primary,
            guards=safety,
            mechanism="EXPLORATORY_SUPPORT" if support else "REVISE_MECHANISM_CLAIM",
            adeval=version("adeval"),
            torch=torch.__version__,
            cuda_allocated_peak=torch.cuda.max_memory_allocated(),
        ),
    )
