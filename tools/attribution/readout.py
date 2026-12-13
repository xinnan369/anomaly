"""TASK-010B: fixed resampling and exact paired statistics; no feature access."""

import csv
import hashlib

import json
import resource
import shutil
import sys
import time
from pathlib import Path
from importlib.metadata import version
import numpy as np
from scipy.stats import rankdata
import torch
from tools.attribution import ap_diagnosis as ap
from tools.attribution import p2_metrics as p2
from tools.attribution import st_nrc_test_metrics as st
from tools.comprehensive.offline import enable_offline

R = Path("results/readout_diagnosis")
CFG = ap.read(R / "frozen.json")
CATS = ap.CATS
ORACLE = "ORACLE_NOT_MODEL"
LAMPS = [f"lamp{i:02d}" for i in range(10)]
MODELS = CFG["models"]
OUT = Path("/mnt/e/date/task-010b")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, default=lambda v: v.item(), allow_nan=False, indent=2)
        f.write("\n")


def table(p, data):
    if not data:
        return
    with p.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in data for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(data)


def mean(xs):
    xs = [v for v in xs if v is not None]
    return float(np.mean(xs)) if xs else None


class Guard:
    def __init__(self, root):
        self.root = root
        self.start = time.monotonic()
        self.calls = 0
        self.peak = 0
        self.free = 2**60

    def check(self, refresh=False):
        # All writes are bracketed by full recounts. No files change within draw loops.
        if refresh or not self.calls:
            self.used = sum(
                p.stat().st_size for d in (OUT, R) for p in d.rglob("*") if p.is_file()
            )
        self.calls += 1
        self.free = min(self.free, shutil.disk_usage(OUT).free)
        self.peak = max(
            self.peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
        self.seconds = time.monotonic() - self.start
        check(
            self.free >= 10 * 2**30
            and self.peak < 8 * 2**30
            and self.used < 20 * 2**30
            and self.seconds < 14400,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        return dict(
            seconds=self.seconds,
            peak_bytes=self.peak,
            free_min=self.free,
            written=self.used,
            checks=self.calls,
            torch_peak=torch.cuda.max_memory_allocated(),
            system_peak=None,
        )


def blocks(x):
    return x.reshape(*x.shape[:-2], 16, 14, 16, 14)


def pool(x, maximum=False):
    b = blocks(x)
    return b.max((-3, -1)) if maximum else b.mean((-3, -1), dtype=np.float64)


def up(x, nearest=False):
    if nearest:
        return x.repeat(14, -2).repeat(14, -1)
    return st.resize(x.reshape(*x.shape[:-2], 256))


def geometry_operator():
    p = (np.arange(224) + 0.5) / 14 - 0.5
    a = np.maximum(0, 1 - abs(p.clip(0, 15)[:, None] - np.arange(16)))
    check(np.allclose(a.sum(1), 1) and np.all(a >= 0), "bilinear boundaries")
    return a


def oracle_nodes(m):
    check(m.dtype == bool, "only masks allowed")
    a = geometry_operator()
    o1 = pool(m)
    o2 = (a.T @ m @ a) / (a.T @ np.ones((224, 224)) @ a)
    check(o2.min() >= 0 and o2.max() <= 1 + 1e-12, "oracle domain")
    return o1, o2


def model(h, x, raw):
    check(h in MODELS, "separate oracle")
    if h == "H0":
        return x
    if h in ("H1", "H2", "H3"):
        return up(pool(x, h == "H2"), h == "H3")
    return up(raw, h == "H4")


def fetch(c):
    receipt = {}
    prior = ap.read(ap.R / "ap_diagnosis/tables/assets.json")[c]["assets"]

    def bound(p, r):
        digest = ap.sha(p)
        check(
            digest == r["sha256"] == prior[str(p)]
            and p.stat().st_size == r.get("size", r.get("bytes")),
            str(p),
        )
        receipt[str(p)] = dict(sha256=digest, bytes=p.stat().st_size)
        return p

    index = ap.read(ap.S / "external-hashes.json")

    def load(k):
        return bound(ap.BANK / k, index[k])

    with np.load(load(c + "-targets.npz")) as a:
        ids = a["objects"].tolist()
        m, y, meta = a["masks"], a["labels"], a["metadata"]
    check(
        hashlib.sha256(m.tobytes()).hexdigest()
        == next(
            r["mask_sha256"]
            for r in ap.read(ap.S / "assets.json")["masks"]
            if r["category"] == c
        ),
        "mask SHA",
    )
    order = f"test/{c}/ordering.json"
    frozen = ap.read(
        bound(
            ap.P2 / order, ap.read(ap.H / "external-hashes.json")["attempt-2/" + order]
        )
    )
    n = len(ids)
    check(
        n == len(set(ids))
        and ids == frozen["objects"]
        and list(ap.VIEWS) == frozen["views"]
        and m.shape == (n, 12, 224, 224)
        and m.dtype == bool,
        "order",
    )
    manifest = ap.D / "task-002-stage2/dataset/jsons/meta_unsupervised.json"
    check(ap.sha(manifest) == ap.MANIFEST_SHA == prior[str(manifest)], "manifest")
    receipt[str(manifest)] = dict(sha256=ap.MANIFEST_SHA, bytes=manifest.stat().st_size)
    _, test, _ = ap.registered(ap.read(manifest), ap.read(ap.P0 / "frozen.json"))[c]
    lookup = {(r.identity, r.view): r.records for r in test}
    rows = [lookup[i, v] for i in ids for v in ap.VIEWS]
    names = [
        q[0]["object_name"] + "_" + v
        for q, v in zip(rows, list(ap.VIEWS) * n, strict=True)
    ]
    check(
        np.array_equal(meta.ravel(), [max(r["image_anomaly"] for r in q) for q in rows])
        and np.array_equal(np.repeat(y, 12), [q[0]["object_anomaly"] for q in rows]),
        "labels",
    )
    raw = np.empty((n, 12, 16, 16))
    lamp = np.empty((n, 12, 16, 16, 10))
    err = 0.0
    for j in range(12):
        key = f"scores/{c}/view-{j:02d}"
        r = ap.read(load(key + ".json"))
        check(
            r["objects"] == ids
            and r["view"] == j
            and r["category"] == c
            and r["sha256"] == index[key + ".npz"]["sha256"],
            "view",
        )
        with np.load(load(key + ".npz")) as f:
            for name, dims in [
                ("raw", (n, 15, 256)),
                ("calibrated", (n, 13, 256)),
                ("diagnostics", (n, 256, 38)),
            ]:
                v = f[name]
                check(v.shape == dims and v.dtype == np.float64, "header")
                if name == "raw":
                    raw[:, j] = v[:, 2].reshape(n, 16, 16)
                elif name == "calibrated":
                    check(np.isfinite(v[:, 2]).all(), "z")
                else:
                    lamp[:, j] = v[..., 28:38].reshape(n, 16, 16, 10)
    err = float(abs(lamp.mean(-1) - raw).max())
    check(
        np.isfinite(lamp).all() and lamp.min() >= 0 and raw.min() >= 0 and err <= 2e-6,
        "distance bank",
    )
    folder, files, proof, identity = ap.ref.binding(c, "INP-Former", ap.ARGS)
    record = next(
        r
        for r in ap.rows(ap.H / "historical.csv")
        if r["category"] == c and r["reference"] == "INP-Former"
    )
    check(
        identity == record["identity"]
        and ap.sha(proof) == record["receipt_sha256"] == prior[str(proof)],
        "INP receipt",
    )
    receipt[str(proof)] = dict(sha256=ap.sha(proof), bytes=proof.stat().st_size)

    def get(k):
        return np.load(
            bound(folder / (k + ".npy"), files[k + ".npy"]), allow_pickle=False
        )

    shown = get("view_instance_names")
    idx = {v: i for i, v in enumerate(shown)}
    check(
        len(idx) == len(shown) == len(names) == len(set(names))
        and np.all(get("view_instance_cls_names") == c),
        "view names",
    )
    ix = [idx[k] for k in names]
    check(np.array_equal(get("view_instance_masks")[ix].reshape(m.shape), m), "mask")
    obj = {v: i for i, v in enumerate(get("object_instance_names"))}
    check(
        len(obj) == n
        and np.all(get("object_instance_cls_names") == c)
        and np.array_equal(
            get("object_instance_anomalys")[
                [obj[k.rsplit("_", 1)[0]] for k in names[::12]]
            ],
            y,
        ),
        "object",
    )
    x = get("view_instance_anomaly_maps")[ix].reshape(m.shape)
    check(x.dtype == np.float64 and np.isfinite(x).all(), "INP precision")
    return ids, m, y, meta, x, raw, lamp, receipt, err


def count_tables(x, g):
    # Positive thresholds only. Count integer pixels, never approximate scores.
    keys = torch.unique(x[g == 0], sorted=True)
    n = len(x)
    k = len(keys)
    check(k > 0, "empty category")
    bins = torch.searchsorted(keys, x.contiguous(), right=True)
    group = torch.bincount(
        (bins + g.long() * (k + 1)).flatten(), minlength=7 * (k + 1)
    ).view(7, k + 1)
    obj = torch.arange(n, device=x.device).view(n, 1, 1, 1) * (k + 1)
    t = torch.bincount((bins + obj).flatten(), minlength=n * (k + 1)).view(n, k + 1)
    p = torch.bincount((bins + obj)[g == 0], minlength=n * (k + 1)).view(n, k + 1)
    pos = p[:, 1:].flip(1).double()
    total = t[:, 1:].flip(1).cumsum(1).double()
    counts = group[:, 1:].flip(1).cumsum(1).double().cpu().numpy()
    return keys.flip(0).cpu().numpy(), counts, pos, total


def weighted(p, t, w, guard):
    out = []
    for j in range(0, len(w), 128):
        guard.check()
        b = torch.as_tensor(w[j : j + 128], dtype=torch.float64, device=p.device)
        a = b @ p
        tp = a.cumsum(1)
        out.append(((a * tp / (b @ t).clamp_min(1)).sum(1) / tp[:, -1]).cpu().numpy())
        guard.check()
    values = np.concatenate(out)
    check(np.isfinite(values).all(), "INCONCLUSIVE draws")
    return values


def direct(x, m, w):
    k = np.unique(x[m])
    a = []
    b = []
    for v, z in zip(x, m, strict=True):
        a.append(np.bincount(k.searchsorted(v[z]), minlength=len(k)))
        b.append(v.size - np.sort(v.ravel()).searchsorted(k))
    add = w.astype(float) @ np.array(a)
    tp = add[:, ::-1].cumsum(1)[:, ::-1]
    total = w.astype(float) @ np.array(b)
    return np.sum(add * tp / np.maximum(total, 1), 1) / add.sum(1)


def row_ap(x, m):
    # Each row gets its own positive scores, including repeated scores.
    idx = m.nonzero()
    sizes = m.sum(1)
    valid = sizes > 0
    if not valid.any():
        return np.full(len(x), np.nan)
    start = sizes.cumsum(0) - sizes
    q = torch.full(
        (len(x), int(sizes.max())), float("inf"), device=x.device, dtype=x.dtype
    )
    i = idx[:, 0]
    q[i, torch.arange(len(i), device=x.device) - start[i]] = x[m]
    q = q.sort(1).values
    data = x.sort(1).values
    pos = sizes[:, None] - torch.searchsorted(q, q)
    den = x.shape[1] - torch.searchsorted(data, q)
    precision = pos.double() / den.clamp_min(1)
    precision[~q.isfinite()] = 0
    return (precision.sum(1) / sizes).cpu().numpy()


def scales(x, m, dist):
    n = len(x)
    score = x.view(n * 12, -1)
    mask = m.view(n * 12, -1)
    per = row_ap(score, mask)
    angle = row_ap(x.transpose(0, 1).reshape(12, -1), m.transpose(0, 1).reshape(12, -1))
    maxima, where = score.max(1)
    ties = (score == maxima[:, None]).sum(1).cpu().numpy()
    peaks = where.cpu().numpy()
    d = np.full(n * 12, np.nan)
    for (i, j), v in dist.items():
        d[i * 12 + j] = v.ravel()[peaks[i * 12 + j]]
    ok = np.isfinite(d)
    return (
        dict(
            within=np.nanmean(per),
            angle=np.nanmean(angle),
            peak_distance=np.nanmean(d),
            hit14=np.mean(d[ok] <= 14),
            ties=np.mean(ties[ok] > 1),
        ),
        per.reshape(n, 12),
        d.reshape(n, 12),
        maxima.cpu().numpy().reshape(n, 12),
        peaks.reshape(n, 12),
    )


def native(c, m, g, lamp, raw, regions, folder):
    occ, adj = oracle_nodes(m)
    near = blocks(g >= 5).any((-3, -1))
    cells = []
    corr = []
    reg = []
    for i, j, z, s in regions:
        count = len(np.unique(z // 224 // 14 * 16 + z % 224 // 14))
        reg.append(
            dict(
                category=c,
                obj=i,
                view=j,
                size=s,
                area=len(z),
                cells=count,
                single=int(count == 1),
            )
        )
    for i, j in zip(*np.where(occ.any((-2, -1)))):
        p = occ[i, j].ravel() > 0
        b = near[i, j].ravel() & ~p
        a = np.column_stack([lamp[i, j].reshape(256, 10), raw[i, j].ravel()])
        r = rankdata(a[:, :10], axis=0)
        r -= r.mean(0)
        norm = np.linalg.norm(r, axis=0)
        z = np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)
        co = z.T @ z
        corr.append(
            [
                co[u, v] if norm[u] * norm[v] else np.nan
                for u in range(10)
                for v in range(u)
            ]
        )
        stats = {}
        for k, mask in zip(["near", "far", "all"], [b, ~(p | b), ~p]):
            if not mask.any():
                continue
            delta = a[p, None, :] - a[None, mask, :]
            ranks = ((delta > 0) + 0.5 * (delta == 0)).mean(1)
            for column, name in enumerate(LAMPS + ["raw"]):
                stats[k + "_" + name] = ranks[:, column]
            if k == "all":
                hit = a[p] > np.quantile(a[mask], 0.95, axis=0)
                stats["n95"] = hit[:, :10].sum(1)
                stats["raw95"] = hit[:, 10].astype(int)
                stats["lost"] = (hit[:, :10].any(1) & ~hit[:, 10]).astype(int)
        for t, u in enumerate(np.flatnonzero(p)):
            cells.append(
                dict(
                    category=c,
                    obj=i,
                    view=j,
                    cell=u,
                    occupancy=occ[i, j].flat[u],
                    **{k: v[t] for k, v in stats.items()},
                )
            )
    table(folder / "cells.csv", cells)
    table(folder / (ORACLE + "_regions.csv"), reg)

    def compact(i, rows):
        return dict(
            category=c,
            obj=i,
            n=len(rows),
            **{
                k: mean([q.get(k) for q in rows])
                for k in sorted(
                    set().union(*(q.keys() for q in cells))
                    - {"category", "obj", "view", "cell"}
                )
            },
        )

    objects = [compact(i, [q for q in cells if q["obj"] == i]) for i in range(len(m))]
    short = compact("all", cells)
    for k, (u, v) in enumerate((u, v) for u in range(10) for v in range(u)):
        pair = [r[k] for r in corr if np.isfinite(r[k])]
        short[f"rho{u}{v}"] = mean(pair)
        short[f"valid{u}{v}"] = len(pair)
    return occ, adj, reg, objects, short


def analyze(c, folder, guard):
    guard.check(True)
    ids, m, y, meta, x, raw, lamp, receipt, err = fetch(c)
    n = len(ids)
    g, dist = ap.groups(m, y)
    regions = st.surfaces(m)
    limits = ap.read(ap.R / "raw_t2_baseline/thresholds.json")[c][:2]
    old = ap.read(ap.R / "st_nrc_mechanism/calibration.json")["classes"][c]
    check(
        old["methods"][2] == "T2"
        and all(old[k][2] == limits[1][k] for k in ("patch", "object")),
        "z threshold",
    )
    audit = dict(
        objects=n,
        normal=int(sum(y == 0)),
        abnormal=int(sum(y == 1)),
        views=n * 12,
        pixels=m.size,
        positive=int(m.sum()),
        regions=len(regions),
        nonempty=len(dist),
        disagreement=int((meta.ravel() != m.any((-2, -1)).ravel()).sum()),
    )
    guard.check(True)
    save(
        folder / "assets.json",
        dict(counts=audit, assets=receipt, thresholds=limits, error=err),
    )
    sizes = np.bincount(g.ravel(), minlength=7)
    rng = np.random.default_rng(
        np.random.SeedSequence(CFG["seed"]).spawn(10)[CATS.index(c)]
    )
    w = p2.bootstrap_weights(y, rng, CFG["draws"])
    np.save(folder / "weights.npy", w)
    w = np.vstack([np.ones(n, np.int16), w])
    tg = torch.as_tensor(g, device="cuda")
    tm = tg == 0
    prior = {
        r["method"]: float(r["ap"])
        for r in ap.rows(ap.R / "ap_diagnosis/tables/metrics.csv")
        if r["category"] == c
    }
    rows = []
    ops = []
    objects = []
    geo = []
    strata = []
    empty = []

    def evaluate(h, a, oracle=False):
        guard.check(True)
        check(
            oracle == h.startswith(ORACLE)
            and np.isfinite(a).all()
            and a.shape == m.shape,
            h,
        )
        v = torch.as_tensor(a, device="cuda")
        k, counts, p, t = count_tables(v, tg)
        rel = np.diff(counts[0], prepend=0) / sizes[0]
        loss = (counts * (rel / counts.sum(0))).sum(1)
        check(abs(loss.sum() - 1) < 1e-10 and counts[0, -1] == sizes[0], "closure")
        key = dict(category=c, method=h)
        info, per, d, peak, where = scales(v, tm, dist)
        rec = dict(**key, ap=loss[0], **info)
        if h in ("H0", "H5"):
            rec["error"] = abs(loss[0] - prior[{"H0": "INP-Former", "H5": "raw_T2"}[h]])
            check(rec["error"] <= 1e-7, "BLOCKED historical AP")
        if h in MODELS[:3]:
            values = weighted(p, t, w, guard)
            check(abs(values[0] - loss[0]) < 1e-10, "weighted")
            if c in ("Bird", "Car"):
                rec["direct"] = float(
                    abs(values[[0, 1, -1]] - direct(a, m, w[[0, 1, -1]])).max()
                )
                check(rec["direct"] < 1e-10, "direct")
            np.save(folder / (h + ".npy"), values)
        if h not in LAMPS:
            pos, neg, rec["pro30"] = p2.region_histograms(a, m, "cuda")
            rec["pro05"] = float(p2.integrate_histograms(pos.sum(0), neg.sum(0), 0.05))
        if oracle:
            check(not peak[~np.isfinite(d)].any(), "empty mask oracle")
            area = (a > 0).sum((-2, -1))
            outside = (a * (~m)).sum((-2, -1)) / np.maximum(a.sum((-2, -1)), 1e-20)
            details = [
                dict(
                    **r,
                    peak=int(where[r["obj"], r["view"]]),
                    support=int(area[r["obj"], r["view"]]),
                    outside=float(outside[r["obj"], r["view"]]),
                    within=float(per[r["obj"], r["view"]]),
                )
                for r in reg
            ]
            table(folder / (h + ".csv"), details)
            for s in ["tiny", "small", "large", "all"]:
                sub = [r for r in details if s == "all" or r["size"] == s]
                strata.append(
                    dict(
                        **key,
                        size=s,
                        n=len(sub),
                        **{
                            k: mean([r[k] for r in sub])
                            for k in (
                                "area",
                                "cells",
                                "single",
                                "support",
                                "outside",
                                "within",
                            )
                        },
                    )
                )
            geo.append(rec)
        else:
            for radius in CFG["radii"]:
                rec.update(
                    {
                        k + str(radius): q
                        for k, q in zip("ABCD", ap.project(loss, radius)[1:])
                    }
                )
            rows.append(rec)
            ops.extend(dict(**key, **r) for r in ap.operating_rows(k, counts, sizes))
            if h in LAMPS + ["H5"]:
                mu = a.mean((-2, -1))
                for group in (1, 2):
                    ix = g[:, :, 0, 0] == group
                    empty.append(
                        dict(
                            **key,
                            group="AB"[group - 1],
                            n=int(ix.sum()),
                            **{
                                name + str(q): float(np.percentile(arr[ix], q))
                                if ix.any()
                                else None
                                for name, arr in [("peak", peak), ("mean", mu)]
                                for q in [50, 95, 99]
                            },
                        )
                    )
            if h in MODELS:
                add = p.cpu().numpy()
                den = t.cpu().numpy()
                for i in range(n):
                    obj_ap = (
                        (add[i] * add[i].cumsum() / den[i].clip(1)).sum() / add[i].sum()
                        if add[i].sum()
                        else None
                    )
                    objects.append(
                        dict(
                            **key,
                            obj=i,
                            ap=obj_ap,
                            within=mean(per[i, np.isfinite(per[i])]),
                            distance=mean(d[i, np.isfinite(d[i])]),
                            peak=peak[i].max(),
                        )
                    )
        guard.check(True)

    for h in ["H0", "H5", "H1", "H2", "H3", "H4"]:
        evaluate(h, model(h, x, raw))
    del x
    occ, adj, reg, obj, short = native(c, m, g, lamp, raw, regions, folder)
    for h, node, nn in [
        ("O1nearest", occ, True),
        ("O1bilinear", occ, False),
        ("O2bilinear", adj, False),
    ]:
        evaluate(ORACLE + "_" + h, up(node, nn), True)
    for j, h in enumerate(LAMPS):
        evaluate(h, up(lamp[..., j]))
    for name, data in {
        "metrics": rows,
        "operating": ops,
        "objects": objects,
        "empty": empty,
        ORACLE: geo,
        ORACLE + "_sizes": strata,
        "native": [short],
        "cell_objects": obj,
    }.items():
        table(folder / (name + ".csv"), data)
    guard.check(True)
    print(c, audit, guard.report(), flush=True)
    return audit


def summarize(root):
    assets = {c: ap.read(root / c / "assets.json") for c in CATS}
    counts = {
        k: sum(r["counts"][k] for r in assets.values())
        for k in assets[CATS[0]]["counts"]
    }
    check(
        list(counts.values())
        == [699, 200, 499, 8388, 420876288, 88383, 5681, 3260, 1820],
        "BLOCKED population",
    )
    save(R / "assets.json", assets)

    def merge(name):
        data = [r for c in CATS for r in ap.rows(root / c / (name + ".csv"))]
        table(R / (name + ".csv"), data)
        return data

    for name in (
        "operating",
        "objects",
        "empty",
        ORACLE + "_sizes",
        "native",
        "cell_objects",
    ):
        merge(name)

    def index(rows):
        return {(r["category"], r["method"]): r for r in rows}

    real = index(merge("metrics"))
    geo = index(merge(ORACLE))
    macro = []
    for source, out in [(real, macro), (geo, [])]:
        for h in sorted({h for c, h in source}):
            out.append(
                dict(
                    method=h,
                    **{
                        k: mean([float(source[c, h][k]) for c in CATS])
                        for k, v in source[CATS[0], h].items()
                        if v and k not in ("category", "method", "direct", "error")
                    },
                )
            )
        table(R / ("macro.csv" if source is real else ORACLE + "_macro.csv"), out)

    def val(c, h, k="ap"):
        return float(real[c, h][k])

    gap = abs(mean([val(c, "H0") - val(c, "H5") for c in CATS]))
    check(abs(gap - 0.028464033) < 1e-8, "G")
    contrasts = []
    flags = []
    background = False
    flip = False
    for h in CFG["primary"]:
        a = np.stack(
            [
                np.load(root / c / "H0.npy") - np.load(root / c / (h + ".npy"))
                for c in CATS
            ]
        )
        for name in CATS + ["macro", "withoutDoll"]:
            ids = [
                i
                for i, c in enumerate(CATS)
                if name == c
                or name == "macro"
                or (name == "withoutDoll" and c != "Doll")
            ]
            d = a[ids].mean(0)
            lo, column, r, hi = np.quantile(d[1:], CFG["percentiles"])
            wins = int(sum(a[ids, 0] > 0))
            change = {
                k + str(radius): mean(
                    [
                        val(CATS[i], h, k + str(radius))
                        - val(CATS[i], "H0", k + str(radius))
                        for i in ids
                    ]
                )
                for k in "ABCD"
                for radius in CFG["radii"]
            }
            contrasts.append(
                dict(
                    category=name,
                    compare="H0-" + h,
                    delta=d[0],
                    wins=wins,
                    draws=len(d) - 1,
                    lower975=lo,
                    upper975=hi,
                    lower95=column,
                    upper95=r,
                    **change,
                )
            )
            if name == "macro":
                flags.append((d[0] >= gap / 2 and wins >= 7 and lo > 0, hi < gap / 2))
                background |= change["B14"] + change["C14"] > max(0, change["D14"])
            if name == "withoutDoll":
                flip |= np.sign(d[0]) != np.sign(a[:, 0].mean())
    table(R / "paired.csv", contrasts)
    oracle_pass = any(r["ap"] >= mean([val(c, "H0") for c in CATS]) for r in out)
    result = "MIXED"
    if not (flip or background):
        if all(u for u, v in flags):
            result = "READOUT_SENSITIVE"
        elif oracle_pass and all(v for u, v in flags):
            result = "PRIORITIZE_SCORE_DISCRIMINATION"
    save(
        R / "decision.json",
        dict(
            counts=counts,
            gap=gap,
            background=background,
            flip=flip,
            oracle_pass=oracle_pass,
            result=result,
        ),
    )


def hashes(root):
    return {
        str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=ap.sha(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def main():
    enable_offline()
    head, attempt = sys.argv[1:]
    check(attempt.isalnum() and len(head) == 40, "attempt")
    root = OUT / attempt
    root.mkdir(parents=True)
    guard = Guard(root)
    guard.check(True)
    save(
        root / "start.json",
        dict(
            head=head,
            time=time.time(),
            config=ap.sha(R / "frozen.json"),
            script=ap.sha(Path(__file__)),
            python=sys.version,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            numpy=np.__version__,
            adeval=version("adeval"),
        ),
    )
    try:
        for c in CATS:
            folder = root / c
            folder.mkdir()
            analyze(c, folder, guard)
            guard.check(True)
            save(folder / "seal.json", hashes(folder))
        summarize(root)
        save(R / "external.json", dict(root=str(root), files=hashes(root)))
        guard.check(True)
        save(
            R / "run.json",
            dict(start=ap.read(root / "start.json"), resources=guard.report()),
        )
        guard.check(True)
        print(guard.report(), ap.read(R / "decision.json"))
    except Exception as e:
        save(root / "failure.json", dict(error=repr(e), resources=guard.report()))
        raise


if __name__ == "__main__":
    main()
