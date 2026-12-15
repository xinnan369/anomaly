"""TASK-011B. Existing R0 object decisions and archived localization scores only."""

import hashlib
import sys
import time
import resource
import shutil
from pathlib import Path
import numpy as np
import torch
from tools.attribution import readout as r
from tools.attribution import ap_diagnosis as ap
from tools.comprehensive.offline import enable_offline

R = Path("results/decoupled_endpoints")
ROOT = Path("/mnt/e/date/task-011b")
B = Path("results/raw_t2_baseline")
CATS = r.CATS
check, save, table = r.check, r.save, r.table


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Guard:
    def __init__(self):
        self.start = time.monotonic()
        self.calls = 0
        self.free = 2**60
        self.check(True)

    def check(self, refresh=False):
        self.calls += 1
        if refresh:
            self.used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        self.free = min(self.free, shutil.disk_usage(ROOT).free)
        self.peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        self.gpu = torch.cuda.max_memory_allocated()
        self.sec = time.monotonic() - self.start
        check(
            max(self.peak, self.gpu) < 8 * 2**30
            and self.free >= 10 * 2**30
            and self.used < 5 * 2**30
            and self.sec < 7200,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        self.check(True)
        return dict(
            seconds=self.sec,
            calls=self.calls,
            peak=self.peak,
            allocated=self.gpu,
            minimum_free=self.free,
            external_bytes=self.used,
        )


def native(bank):
    check(
        bank.shape[1:3] == (12, 15)
        and bank.dtype == np.float64
        and bank.flags.c_contiguous,
        "native dimensions",
    )
    return bank.max(-1).mean(1)[:, 2]


def decide(score, cut):
    return score > cut


def normal(g):
    folds = ap.read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
    seen = set()
    for c in CATS:
        ids = sum([folds[c][k] for k in ("fit", "calibration", "development")], [])
        check(
            len(set(ids)) == len(ids)
            and len(folds[c]["fit"]) == 18
            and seen.isdisjoint(ids),
            "identity",
        )
        seen.update(ids)
    check(len(seen) == 299, "ledger")
    summary = []
    for role in ("calibration", "development"):
        files = [B / (role + "-" + s + ".csv") for s in ("objects", "views")]
        seal = ap.read(B / (role + "-seal.json"))
        for p in files + [B / "thresholds.json"]:
            check(digest(p) == seal["tracked"][str(p)], "normal binding")
        obj, views = map(ap.rows, files)
        for c in CATS:
            g.check()
            cut = ap.read(B / "thresholds.json")[c][0]
            ids = folds[c][role]
            sub = [v for v in obj if v["category"] == c]
            check(
                len(ids) == (5 if c == "Dice" and role == "development" else 6)
                and [v["identity"] for v in sub] == ids
                and cut["method"] == "R0",
                "normal order",
            )
            bank = np.zeros((len(ids), 12, 15, 1))
            for i, key in enumerate(ids):
                z = [
                    v
                    for v in views
                    if v["category"] == c
                    and v["identity"] == key
                    and v["method"] == "R0"
                ]
                check(
                    [int(v["angle"]) for v in z] == list(range(0, 360, 30))
                    and sum(int(v["over"]) for v in z) == int(sub[i]["R0_count"]),
                    "views",
                )
                bank[i, :, 2, 0] = [float(v["peak"]) for v in z]
            s = native(bank)
            gate = decide(s, cut["object"])
            check(
                np.array_equal(s, [float(v["R0_score"]) for v in sub])
                and np.array_equal(gate, [int(v["R0_object"]) for v in sub]),
                "normal gate",
            )
            if role == "calibration":
                for field, source, v in [
                    ("object", "object_sources", s),
                    (
                        "patch",
                        "p99_sources",
                        np.array([float(v["R0_p99"]) for v in sub]),
                    ),
                ]:
                    check(
                        max(v) == cut[field]
                        and [ids[j] for j in np.flatnonzero(v == max(v))]
                        == cut[source],
                        "source",
                    )
            summary.append(
                dict(
                    category=c,
                    role=role,
                    n=len(ids),
                    threshold=cut["object"],
                    source="|".join(cut["object_sources"]),
                    fired=int(sum(gate)),
                    error=0,
                )
            )
            g.check()
    table(R / "normal.csv", summary)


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
    arrays = []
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
            v = f["raw"]
            check(v.shape == (n, 15, 256) and v.dtype == np.float64, "raw header")
            arrays.append(v)
    bank = np.stack(arrays, axis=1)
    check(
        bank.flags.c_contiguous
        and np.isfinite(bank[:, :, 2]).all()
        and bank[:, :, 2].min() >= 0,
        "native",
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
    check(
        receipt
        == ap.read(Path("results/readout_diagnosis") / "assets.json")[c]["assets"],
        "010B assets",
    )
    return ids, m, y, meta, x, bank, receipt


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def macro(a):
    keep = [x for x in a if np.isfinite(x[0])]
    return np.mean(keep, axis=0) if keep else np.full_like(a[0], np.nan)


def interval(x):
    v = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (None, None)
    return dict(
        point=x[0] if np.isfinite(x[0]) else None, low=lo, high=hi, valid=len(v)
    )


def aps(p, t, w, gate, g):
    # Keep full positive threshold keys. A rejected object has zero ranking weight.
    out = []
    fire = torch.as_tensor(gate, device=p.device)
    for j in range(0, len(w), 128):
        g.check()
        b = torch.as_tensor(w[j : j + 128], dtype=torch.float64, device=p.device)
        a = torch.cat([b, b * fire])
        inc = a @ p
        denom = inc.sum(1)
        num = (inc * inc.cumsum(1) / (a @ t).clamp_min(1)).sum(1)
        f, h = num.chunk(2)
        allpos, retained = denom.chunk(2)
        out.append(
            torch.stack([f / allpos, h / allpos, h / retained, retained / allpos], 1)
            .cpu()
            .numpy()
        )
        g.check()
    z = np.concatenate(out)
    check(np.all((z[:, 1] <= z[:, 3] + 1e-12) | np.isnan(z[:, 3])), "coverage bound")
    return z


def independent(x, m, w, gate):
    # Separate per-object pixel sort, positive thresholds and left binary search.
    total = w @ m.reshape(len(m), -1).sum(1)
    if not gate.any() or not m[gate].any():
        return ratio(np.zeros_like(total), total)
    k = np.unique(x[gate][m[gate]])
    a = []
    b = []
    for s, y in zip(x[gate], m[gate], strict=True):
        a.append(np.bincount(k.searchsorted(s[y]), minlength=len(k)))
        b.append(s.size - np.sort(s.ravel()).searchsorted(k))
    inc = w[:, gate].astype(float) @ np.array(a)
    den = w[:, gate].astype(float) @ np.array(b)
    return ratio((inc * inc[:, ::-1].cumsum(1)[:, ::-1] / den.clip(1)).sum(1), total)


def frontier(pool, n, budget):
    # First score that cannot be admitted. Entire tied block excluded.
    allowed = int(n * budget)
    if allowed >= pool.size:
        return None
    j = pool.size - allowed - 1
    pool.partition(j)
    return float(pool[j])


def operating(x, m, y, gate, reg):
    out = []
    npos = int(m.sum())
    nbg = m.size - npos
    nn = int((y == 0).sum()) * m[0].size
    for base, n in [("normal", nn), ("background", nbg)]:
        pool = x[gate & (y == 0)].ravel() if base == "normal" else x[gate][~m[gate]]
        for budget in [0.001, 0.01, 0.05]:
            cut = frontier(pool, n, budget)
            hit = np.broadcast_to(gate[:, None, None, None], m.shape)
            if cut is not None:
                hit = hit & (x > cut)
            tp = int(np.sum(hit & m))
            fp = int(hit.sum()) - tp
            nf = int(hit[y == 0].sum())
            check((nf if base == "normal" else fp) <= int(n * budget), "tie split")
            pro = r.mean([hit[i, j].ravel()[z].mean() for i, j, z, _ in reg])
            out.append(
                dict(
                    base=base,
                    budget=budget,
                    strict_cut=cut,
                    tp=tp,
                    fp=fp,
                    normal_fp=nf,
                    normal_pixels=nn,
                    background=nbg,
                    positives=npos,
                    pixels=m.size,
                    regions=len(reg),
                    recall=tp / npos if npos else None,
                    pro=pro,
                    normal_fpr=nf / nn if nn else None,
                    background_fpr=fp / nbg if nbg else None,
                    fraction=hit.mean(),
                )
            )
    return out


def totals(m, y, gate, reg):
    vals = dict(
        fpr=(y == 0),
        recall=(y == 1),
        nonempty=m.any((-1, -2)).sum(1),
        pixels=m.sum((1, 2, 3)),
    )
    for size in ["all", "tiny", "small", "large"]:
        vals[size] = np.bincount(
            [i for i, _, _, s in reg if size == "all" or size == s], minlength=len(m)
        )
    return {k: np.column_stack([v * gate, v]).astype(np.int64) for k, v in vals.items()}


def resample(data, w, g):
    out = {}
    for k, v in data.items():
        batches = []
        for j in range(0, len(w), 128):
            g.check()
            batches.append(w[j : j + 128].astype(np.int64) @ v)
            g.check()
        out[k] = np.vstack(batches)
    return out


def analyze(c, folder, g, logs):
    g.check(True)
    ids, m, y, meta, inp, bank, assets = fetch(c)
    check(not m[y == 0].any() and set(y) == {0, 1}, "normal masks")
    cut = ap.read(B / "thresholds.json")[c][0]["object"]
    scores = native(bank)
    gate = decide(scores, cut)
    n = len(ids)
    reg = r.st.surfaces(m)
    data = totals(m, y, gate, reg)
    for i, identity in enumerate(ids):
        check(len(identity) == 64 and int(identity, 16) >= 0, "identifier")
        logs["objects"].append(
            dict(
                category=c,
                identity=identity,
                label=int(y[i]),
                score=scores[i],
                threshold=cut,
                margin=scores[i] - cut,
                trigger=int(gate[i]),
                **{k: v[i, 1] for k, v in data.items() if k not in ("fpr", "recall")},
            )
        )
    mismatch = int((meta.ravel() != m.any((-2, -1)).ravel()).sum())
    logs["population"].append(
        dict(
            category=c,
            n=n,
            normal=int(sum(y == 0)),
            abnormal=int(sum(y == 1)),
            views=n * 12,
            pixels=m.size,
            positive=int(m.sum()),
            regions=len(reg),
            nonempty=int(m.any((-1, -2)).sum()),
            disagreement=mismatch,
            empty_abnormal=int(((y == 1) & ~m.any((1, 2, 3))).sum()),
            raw_shape=str(bank.shape),
        )
    )
    rng = np.random.default_rng(np.random.SeedSequence(420113).spawn(10)[CATS.index(c)])
    w = r.p2.bootstrap_weights(y, rng, 10000)
    np.save(folder / (c + "-weights.npy"), w)
    w = np.vstack([np.ones(n, np.int16), w])
    counts = resample(data, w, g)
    results = {}
    for h in ("H5", "H0"):
        g.check(True)
        x = r.st.resize(bank[:, :, 2]) if h == "H5" else inp
        old = next(
            v
            for v in ap.rows(r.R / "metrics.csv")
            if v["category"] == c and v["method"] == h
        )
        _, _, p, t = r.count_tables(
            torch.as_tensor(x, device="cuda"), torch.as_tensor(~m, device="cuda").byte()
        )
        z = aps(p, t, w, gate, g)
        del p, t
        check(
            np.isfinite(z[:, :2]).all()
            and np.allclose(z[:, 3], ratio(*counts["pixels"].T), atol=1e-12, rtol=0),
            "INCONCLUSIVE AP",
        )
        direct = None
        if c in ("Bird", "Car"):
            ix = [0, 1, -1]
            direct = max(
                float(abs(independent(x, m, w[ix], active) - z[ix, q]).max())
                for q, active in enumerate([np.ones(n, bool), gate])
            )
            check(direct < 1e-10, "direct check")
        pos, neg, pro = r.p2.region_histograms(x, m, "cuda")
        low = float(r.p2.integrate_histograms(pos.sum(0), neg.sum(0), 0.05))
        err = [
            abs(v - float(old[k]))
            for k, v in zip(["ap", "pro30", "pro05"], [z[0, 0], pro, low])
        ]
        check(max(err) <= 1e-7, "H5/H0 regression")
        logs["maps"].append(
            dict(
                category=c,
                method=h,
                full=z[0, 0],
                pro30=pro,
                pro05=low,
                rejection=z[0, 1],
                conditional=z[0, 2] if np.isfinite(z[0, 2]) else None,
                maximum_recall=z[0, 3],
                max_normal_fp=int((gate & (y == 0)).sum()) * m[0].size,
                delta=z[0, 1] - z[0, 0],
                direct=direct,
                max_error=max(err),
            )
        )
        for k, row in enumerate(operating(x, m, y, gate, reg)):
            logs["operating"].append(dict(category=c, method=h, **row))
        for j, k in enumerate(["full", "rejection", "conditional"]):
            results[h + "_" + k] = z[:, j]
        results[h + "_change"] = z[:, 1] - z[:, 0]
        del x
        g.check(True)
    for k in ("full", "rejection", "change"):
        results["H5-H0_" + k] = results["H5_" + k] - results["H0_" + k]
    np.savez(folder / (c + "-draws.npz"), **results, **counts)
    g.check(True)
    print(c, g.report(), flush=True)
    return counts, results, len(assets)


def summarize(allcats, logs):
    pop = logs["population"]
    total = {k: sum(v[k] for v in pop) for k in list(pop[0])[1:-1]}
    check(
        list(total.values())[:9]
        == [699, 200, 499, 8388, 420876288, 88383, 5681, 3260, 1820],
        "population",
    )
    limited = False
    sums = {k: sum(a[k] for a, b, n in allcats.values()) for k in allcats[CATS[0]][0]}
    for c in CATS + ["micro", "macro"]:
        counts = sums if c in ("macro", "micro") else allcats[c][0]
        for k, a in counts.items():
            val = (
                macro([ratio(*x[k].T) for x, y, n in allcats.values()])
                if c == "macro"
                else ratio(*a.T)
            )
            if (
                k in ("recall", "pixels", "all")
                and c != "micro"
                and val[0] < (0.9 if c == "macro" else 0.75)
            ):
                limited = True
            logs["coverage"].append(
                dict(
                    category=c,
                    metric=k,
                    triggered=a[0, 0] if c != "macro" else None,
                    total=a[0, 1] if c != "macro" else None,
                    refused=a[0, 1] - a[0, 0] if c != "macro" else None,
                    **interval(val),
                )
            )
        if c == "micro":
            continue
        for k in allcats[CATS[0]][1]:
            val = (
                macro([y[k] for x, y, n in allcats.values()])
                if c == "macro"
                else allcats[c][1][k]
            )
            logs["paired"].append(dict(category=c, metric=k, **interval(val)))
    for method in ("H5", "H0"):
        rows = [v for v in logs["maps"] if v["method"] == method]
        logs["maps"].append(
            dict(
                category="macro",
                method=method,
                **{
                    k: r.mean([v[k] for v in rows])
                    for k in (
                        "full",
                        "pro30",
                        "pro05",
                        "rejection",
                        "conditional",
                        "maximum_recall",
                        "delta",
                    )
                },
            )
        )
    for name, rows in logs.items():
        table(R / (name + ".csv"), rows)
    return dict(
        counts=total,
        inputs=sum(n for _, _, n in allcats.values()),
        decision="DECOUPLED_BASELINE_READY",
        coverage="GATE_COVERAGE_LIMITED" if limited else "GATE_COVERAGE_OBSERVED_HIGH",
    )


def main(phase, attempt, head):
    enable_offline()
    check(
        phase in ("normal", "test") and attempt.isalnum() and len(head) == 40,
        "run arguments",
    )
    folder = ROOT / attempt
    folder.mkdir(parents=True)
    g = Guard()
    try:
        before = set(R.iterdir())
        code = digest(Path(__file__))
        cfg = digest(R / "frozen.json")
        if phase == "normal":
            normal(g)
            result = dict(decision="NORMAL_PASS")
        else:
            seal = ap.read(R / "normal-seal.json")
            check(
                seal["decision"] == "NORMAL_PASS"
                and seal["code"] == code
                and seal["config"] == cfg
                and seal["outputs"]["normal.csv"] == digest(R / "normal.csv"),
                "normal regression",
            )
            logs = {
                k: []
                for k in [
                    "population",
                    "objects",
                    "maps",
                    "operating",
                    "coverage",
                    "paired",
                ]
            }
            allcats = {c: analyze(c, folder, g, logs) for c in CATS}
            result = summarize(allcats, logs)
        receipt = dict(
            **result,
            phase=phase,
            attempt=attempt,
            head=head,
            code=code,
            config=cfg,
            external=r.hashes(folder),
            outputs={p.name: digest(p) for p in set(R.iterdir()) - before},
            python=sys.version,
            numpy=np.__version__,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
            resources=g.report(),
        )
        save(R / (phase + "-seal.json"), receipt)
        print(result, g.report())
    except Exception as e:
        save(
            folder / "failure.json",
            dict(error=repr(e), seconds=g.sec, peak=g.peak, gpu=g.gpu),
        )
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
