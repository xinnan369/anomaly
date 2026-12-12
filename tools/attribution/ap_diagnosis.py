"""TASK-009A. Exact, read-only diagnostics for archived maps."""

import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score
from tools.attribution import p2_reference as ref, st_nrc_test_metrics as st
from tools.attribution.p2_run import registered, P0
from tools.attribution.p2_metrics import bootstrap_weights, ap_tables
from tools.attribution.vicr_inventory import MANIFEST_SHA
from tools.comprehensive.offline import enable_offline
from vicad_syn.data.manifest import VIEWS


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


R = Path("results")
S = R / "st_nrc_real_defect"
H = R / "real_defect_evaluation"
F = read(R / "ap_diagnosis/frozen.json")
E = Path("/mnt/e/date")
D = Path("/mnt/d/vicad-syn")
BANK = E / "task-008c3-st-nrc"
P2 = E / "task-007a3-p2/attempt-2"
ARGS = SimpleNamespace(
    task002=D / "task-002-stage2/evaluations",
    task005=E / "task-005/official-attempts/restart-20261125-071848/evaluation",
    ablation=E / "task-005/ablation",
    frozen=D / "task-004/run-v2",
)
CATS = sorted({r["category"] for r in rows(S / "metrics.csv")})


def groups(mask, y):
    # 0 TP, 1 normal, 2 empty abnormal, 3 far, 4..6 successive inner shells
    g = np.empty(mask.shape, np.uint8)
    dist = {}
    for i, j in np.ndindex(mask.shape[:2]):
        m = mask[i, j]
        if m.any():
            assert y[i]
            d = distance_transform_edt(~m)
            dist[i, j] = d
            g[i, j] = np.select([m, d <= 7, d <= 14, d <= 28], [0, 6, 5, 4], default=3)
        else:
            g[i, j] = 1 if not y[i] else 2
    assert np.array_equal(g == 0, mask)
    return g, dist


def tables(x, g):
    keys = np.unique(x[g == 0])[::-1]
    h = np.empty((7, len(x), len(keys)), np.float64)
    for i, (a, b) in enumerate(zip(x, g, strict=True)):
        for k in range(7):
            v = np.sort(a[b == k])
            h[k, i] = len(v) - v.searchsorted(keys)
    return keys, h


def project(a, r):
    k = {7: 6, 14: 5, 28: 4}[r]
    return np.stack(
        [a[..., 0], a[..., 1], a[..., 2], a[..., 3:k].sum(-1), a[..., k:].sum(-1)], -1
    )


def exact(h, w):
    out = []
    for i in range(0, len(w), 128):
        counts = w[i : i + 128].astype(float) @ h
        tp = counts[0]
        inc = np.diff(tp, axis=1, prepend=0)
        den = counts.sum(0)
        z = inc / np.maximum(den, 1)
        result = (counts * z).sum(-1).T / np.maximum(tp[:, -1:], 1)
        result[tp[:, -1] == 0] = np.nan
        out.append(result)
    return np.concatenate(out)


def direct(x, g, w):
    # Independent pixel-to-threshold search, unlike per-object sorted tables.
    mask = g == 0
    p, total = ap_tables(x, mask)
    add = w.astype(float) @ p
    den = w.astype(float) @ total
    scale = add / np.maximum(den, 1) / add.sum(1, keepdims=True)
    ans = [(scale * add.cumsum(1)).sum(1)]
    keys = np.unique(x[mask])
    for k in range(1, 7):
        part = []
        for a, b in zip(x, g, strict=True):
            bins = np.searchsorted(keys, a[b == k], side="right")
            part.append(np.bincount(bins, minlength=len(keys) + 1)[:0:-1].cumsum())
        ans.append((scale * (w.astype(float) @ np.array(part))).sum(1))
    return np.array(ans).T


def operating(keys, h, sizes, threshold):
    i = np.searchsorted(-keys, -threshold, side="right") - 1
    a = h[:, i] if i >= 0 else np.zeros(7)
    return rates(a, sizes, threshold)


def rates(a, sizes, t):
    b = project(a, 14)
    n = project(sizes, 14)
    row = dict(
        threshold=float(t), fraction=float(b.sum() / n.sum()), recall=float(b[0] / n[0])
    )
    for k, v, m in zip("PABCD", b, n, strict=True):
        row[k] = int(v)
        if k != "P":
            row["fpr_" + k] = float(v / m) if m else None
    return row


def operating_rows(keys, h, sizes):
    return [
        dict(
            target=r,
            **operating(keys, h, sizes, keys[np.searchsorted(h[0], r * sizes[0])]),
        )
        for r in F["recall"]
    ]


def top(x, g):
    n = int(np.ceil(0.01 * x.size))
    v = np.partition(x.ravel(), -n)[-n]
    return rates(
        np.bincount(g[x >= v], minlength=7), np.bincount(g.ravel(), minlength=7), v
    )


def region_stats(x, reg, t):
    return np.array(
        [(x[i, j].ravel()[indices] >= t).mean() for i, j, indices, _ in reg]
    )


def scales(x, m, dist):
    ap = []
    peaks = []
    ties = []
    same = 0
    for (i, j), d in dist.items():
        a = x[i, j].ravel()
        z = m[i, j].ravel()
        s = np.sort(a)
        k, n = np.unique(a[z], return_counts=True)
        same += int((n - 1).sum())
        ap.append(
            (n * n[::-1].cumsum()[::-1] / (len(s) - s.searchsorted(k))).sum() / n.sum()
        )
        peaks.append(d.ravel()[a.argmax()])
        ties.append(s[-1] == s[-2])
    angles = []
    for j in range(12):
        a = x[:, j]
        z = m[:, j]
        if z.any():
            s = np.sort(a.ravel())
            k, n = np.unique(a[z], return_counts=True)
            angles.append(
                (n * n[::-1].cumsum()[::-1] / (len(s) - s.searchsorted(k))).sum()
                / n.sum()
            )
    return dict(
        nonempty=len(ap),
        within_ap=np.mean(ap),
        angle_ap=np.mean(angles),
        within_positive_ties=same,
        peak_mean=np.mean(peaks),
        peak_median=np.median(peaks),
        hit14=np.mean(np.array(peaks) <= 14),
        peak_ties=np.mean(ties),
    )


def inputs(cat, receipt):
    def bound(p, index, key):
        r = index[key]
        assert (
            p.stat().st_size == r.get("size", r.get("bytes")) and sha(p) == r["sha256"]
        ), p
        receipt[str(p)] = r["sha256"]
        return p

    bank = read(S / "external-hashes.json")

    def load(name):
        return bound(BANK / name, bank, name)

    with np.load(load(cat + "-targets.npz")) as a:
        ids = a["objects"].tolist()
        m, y, meta = a["masks"], a["labels"], a["metadata"]
    order = read(
        bound(
            P2 / f"test/{cat}/ordering.json",
            read(H / "external-hashes.json"),
            f"attempt-2/test/{cat}/ordering.json",
        )
    )
    assert order["objects"] == ids and list(VIEWS) == order["views"]
    manifest = D / "task-002-stage2/dataset/jsons/meta_unsupervised.json"
    assert sha(manifest) == MANIFEST_SHA
    receipt[str(manifest)] = MANIFEST_SHA
    train, test, _ = registered(read(manifest), read(P0 / "frozen.json"))[cat]
    lookup = {(q.identity, q.view): q.records for q in test}
    records = [lookup[i, v] for i in ids for v in VIEWS]
    assert np.array_equal(
        meta.ravel(), [max(r["image_anomaly"] for r in rec) for rec in records]
    )
    assert np.array_equal(
        np.repeat(y, 12), [rec[0]["object_anomaly"] for rec in records]
    )
    names = [
        rec[0]["object_name"] + "_" + v
        for rec, v in zip(records, list(VIEWS) * len(ids), strict=True)
    ]
    planes = []
    raw = []
    errs = []
    for j in range(12):
        key = f"scores/{cat}/view-{j:02d}"
        assert read(load(key + ".json"))["objects"] == ids
        with np.load(load(key + ".npz")) as a:
            lamp = a["diagnostics"][:, :, 28:38]
            assert lamp.shape == (len(ids), 256, 10) and np.isfinite(lamp).all()
            errs.append(float(abs(lamp.mean(-1) - a["raw"][:, 2]).max()))
            planes.append(a["calibrated"])
            raw.append(a["raw"])
    return (
        ids,
        m,
        y,
        meta,
        names,
        np.stack(planes, 1),
        np.stack(raw, 1),
        len({q.identity for q in train}),
        max(errs),
    )


def historical(cat, method, names, m, y, receipt, proof):
    folder, files, path, _ = ref.binding(cat, method, ARGS)
    assert sha(path) == proof["receipt_sha256"]
    receipt[str(path)] = proof["receipt_sha256"]

    def get(k):
        a = ref.verified_array(folder, k, files)
        receipt[str(folder / (k + ".npy"))] = files[k + ".npy"]["sha256"]
        return a

    lookup = {v: i for i, v in enumerate(get("view_instance_names"))}
    assert len(lookup) == len(names) == len(set(names)) and np.all(
        get("view_instance_cls_names") == cat
    )
    idx = [lookup[k] for k in names]
    assert np.array_equal(get("view_instance_masks")[idx].reshape(m.shape), m)
    obj = {v: i for i, v in enumerate(get("object_instance_names"))}
    assert len(obj) == len(y) and np.all(get("object_instance_cls_names") == cat)
    assert np.array_equal(
        get("object_instance_anomalys")[
            [obj[k.rsplit("_", 1)[0]] for k in names[::12]]
        ],
        y,
    )
    return get("view_instance_anomaly_maps")[idx].reshape(m.shape)


def run(cat, out):
    start = time.monotonic()
    folder = out / cat
    folder.mkdir()
    receipt = {}
    ids, m, y, meta, names, cal, raw, train, err = inputs(cat, receipt)
    assert m.shape == (len(y), 12, 224, 224) and m.dtype == bool
    assert hashlib.sha256(m.tobytes()).hexdigest() == next(
        a["mask_sha256"]
        for a in read(S / "assets.json")["masks"]
        if a["category"] == cat
    )
    g, dist = groups(m, y)
    sizes = np.bincount(g.ravel(), minlength=7)
    w = bootstrap_weights(
        y,
        np.random.default_rng(
            np.random.SeedSequence(F["seed"]).spawn(10)[CATS.index(cat)]
        ),
        F["draws"],
    )
    w = np.vstack([np.ones(len(y), np.int16), w])
    np.save(folder / "weights.npy", w[1:])
    reg = st.surfaces(m)
    data = dict(
        train=train,
        objects=len(y),
        normal=int((y == 0).sum()),
        views=meta.size,
        pixels=m.size,
        positive=int(m.sum()),
        regions=len(reg),
        lamp_mean_error=err,
        disagreements=[
            [ids[i], VIEWS[j], int(meta[i, j]), int(m[i, j].any())]
            for i, j in zip(*np.where(meta != m.any((-2, -1))), strict=True)
        ],
        assets=receipt,
        sizes=sizes.tolist(),
    )
    metrics = {}
    covers = {}
    prior = {r["method"]: r for r in rows(S / "metrics.csv") if r["category"] == cat}
    hist = {
        r["reference"]: r for r in rows(H / "historical.csv") if r["category"] == cat
    }
    for method in (
        F["primary"] + F["controls"] + ["T3", "T4"] + ["raw_" + k for k in F["raw"]]
    ):
        print(cat, method, round(time.monotonic() - start, 2), flush=True)
        main = method in F["primary"]
        core = main or method in F["controls"]
        key = method.removeprefix("raw_")
        if key in hist:
            x = historical(cat, key, names, m, y, receipt, hist[key])
            prev = float(hist[key]["Pixel_AP"])
        else:
            patches = (
                raw[:, :, st.score.RAW.index(key)]
                if method.startswith("raw_")
                else cal[:, :, st.score.ALIASES.index(key)]
            )
            x = st.resize(patches)
            prev = (
                None
                if method in ("raw_T2", "raw_T3", "raw_T4")
                else float(prior[key]["pixel_ap"])
            )
        assert np.isfinite(x).all()
        keys, h = tables(x, g)
        a = exact(h, w if main else w[:1])
        assert np.isfinite(a).all() and np.max(abs(a.sum(1) - 1)) < 1e-9
        if prev is not None:
            assert abs(a[0, 0] - prev) <= 1e-7, (cat, method, a[0, 0], prev)
        row = dict(
            ap=a[0, 0],
            prior=prev,
            dtype=str(x.dtype),
            positive_ties=int(m.sum() - len(keys)),
            max_closure=float(np.max(abs(a.sum(1) - 1))),
            **scales(x, m, dist),
        )
        if main:
            np.save(folder / (method + ".npy"), a)
            if cat in ("Bird", "Car"):
                check = direct(x, g, w[[0, 1, -1]])
                row["direct"] = np.max(abs(check - a[[0, 1, -1]]), axis=1).tolist()
                assert max(row["direct"]) < 1e-9
                row["sklearn"] = float(average_precision_score(m.ravel(), x.ravel()))
                assert abs(row["sklearn"] - a[0, 0]) < 1e-9
        row["loss"] = a[0].tolist()
        counts = h.sum(1)
        row["recalls"] = operating_rows(keys, counts, sizes)
        row["top"] = top(x, g)
        row["region"] = {}
        if core:
            for k in range(7):
                np.save(folder / f"{method}-{k}.npy", np.sort(x[g == k]))
        for limit in F["fpr"]:
            fp = counts[1:].sum(0)
            ok = np.flatnonzero(fp <= limit * (m.size - sizes[0]))
            t = keys[ok[-1]] if len(ok) else np.inf
            cov = region_stats(x, reg, t)
            row["region"][limit] = dict(
                fpr=float(fp[ok[-1]] / (m.size - sizes[0])) if len(ok) else 0,
                threshold=float(t) if len(ok) else None,
                recall=float(counts[0, ok[-1]] / sizes[0]) if len(ok) else 0,
                coverage=float(cov.mean()),
                hit=float((cov >= 0.5).mean()),
            )
            if main:
                covers[method, limit] = cov
        if key in st.score.ALIASES and key == method:
            t = read(st.normal.RESULTS / "calibration.json")["classes"][cat]["patch"][
                st.score.ALIASES.index(key)
            ]
            cov = region_stats(x, reg, np.nextafter(np.float32(t), np.float32(np.inf)))
            row["frozen"] = dict(
                threshold=t,
                hit=float((cov >= 0.5).mean()),
                coverage=float(cov.mean()),
                normal_pixel=float(prior[key]["normal_pixel"]),
                normal_object=float(prior[key]["normal_object"]),
            )
        metrics[method] = row
        del h, x
    paired = []
    for limit in F["fpr"]:
        for size in ("all", "tiny", "small", "large"):
            ix = np.array([size == "all" or r[-1] == size for r in reg])
            row = dict(limit=limit, size=size, n=int(ix.sum()))
            if ix.any():
                left, right = [covers[k, limit][ix] for k in F["primary"]]
                row.update(
                    t2_cover=left.mean(),
                    inp_cover=right.mean(),
                    t2_hit=(left >= 0.5).mean(),
                    inp_hit=(right >= 0.5).mean(),
                    recover=int(((left >= 0.5) & (right < 0.5)).sum()),
                    lost=int(((left < 0.5) & (right >= 0.5)).sum()),
                )
            paired.append(row)
    data.update(
        metrics=metrics,
        paired=paired,
        seconds=time.monotonic() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    data["external"] = {p.name: sha(p) for p in folder.glob("*.npy")}
    (folder / "done.json").write_text(json.dumps(data, allow_nan=False))
    print(cat, "PASS", data["seconds"])


def worker(cat):
    run(cat, Path(sys.argv[1]))


if __name__ == "__main__":
    from multiprocessing import get_context

    assert __debug__
    enable_offline()
    torch.set_num_threads(1)
    Path(sys.argv[1]).mkdir()
    with get_context("spawn").Pool(3) as pool:
        pool.map(worker, sys.argv[2:] or CATS)
