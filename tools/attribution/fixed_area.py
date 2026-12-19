"""TASK-014 offline staged analysis. Only score files, labels and receipts."""

import sys, resource, hashlib, shutil, traceback, signal
from pathlib import Path
from collections import defaultdict
from time import perf_counter as now
import numpy as np
import torch
from scipy import ndimage
from . import miispr_math as mm, resolution as old
from .resolution import read, rows, git, sha, textsha, save, table, rng, P, B, flags
from .fixed_area_math import require, replay, budget, ties, maps, equation

R = Path("results/fixed_area_localization")
H = Path("results/multi_illumination_residual")
ROOT = old.E / "task-014"
PARENT = "8f99a52f3a8279fb3cf076529fc07b9f796e8baa"
BRANCH = "codex/task-014-fixed-area-localization"
STAGES = ["probe", "fit", "calibration", "development", "test"]
HOURS = [4, 4, 2, 2, 12]
FOLDS = Path("results/mechanism_audit/frozen-splits.json")
FILES = Path("results/conditional_tail/assets.json")
METHODS = "A B P Q V U S Bbal B40 M1 M4 M5".split()
OPER = "A B P Q V U Bcal".split()
HIST = dict(A="M0", B="M2", M1="M1", M4="M4", M5="M5")
ASSET = "BLOCKED_ASSET"
REG = "BLOCKED_BASELINE_REGRESSION"
LIMIT = "BLOCKED_RESOURCE"
MET = "AP pro30 pro05 pixel rejection recall tiny PRO conditional".split()


def binding():
    paths = [
        FOLDS,
        FILES,
        B / "thresholds.json",
        Path("results/st_nrc_real_defect/assets.json"),
        Path("instructions/TASK-014.md"),
        *Path("tools/attribution").glob("fixed_area*.py"),
        Path("tests/attribution/test_fixed_area.py"),
        H / "assignments.csv",
        H / "budget.json",
        H / "frozen.json",
        *[H / (s + "-seal.json") for s in STAGES],
    ]
    return {str(p): textsha(p) for p in paths}


def gate(stage):
    require(
        git("branch", "--show-current") == BRANCH and not git("status", "--porcelain"),
        "dirty",
    )
    head = git("rev-parse", "HEAD")
    cfg = read(R / "freeze.json")
    require(cfg["binding"] == binding() and cfg["parent"] == PARENT, ASSET)
    depth = STAGES.index(stage)
    require(git("rev-parse", f"HEAD~{depth+1}") == PARENT, ASSET)
    for j, s in enumerate(STAGES[:depth]):
        prev = read(R / (s + "-seal.json"))
        require(
            prev["head"] == git("rev-parse", f"HEAD~{depth-j}")
            and prev["status"] == "PASS"
            and prev["config"] == textsha(R / "freeze.json"),
            ASSET,
        )
        for file, d in prev["outputs"].items():
            require(textsha(R / file) == d, ASSET)
    return head


class Guard:
    def __init__(self, stage):
        self.start = now()
        self.limit = 3600 * HOURS[STAGES.index(stage)]
        if stage == "fit":
            self.limit -= read(R / "probe-seal.json")["cost"]["seconds"]
        self.low = 2**63
        self.calls = 0
        self.size = 0
        signal.signal(signal.SIGALRM, self.timeout)
        signal.alarm(max(1, int(self.limit)))
        torch.cuda.set_per_process_memory_fraction(
            min(1, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        self.check(True)

    def timeout(self, *args):
        raise RuntimeError(LIMIT)

    def check(self, refresh=False):
        self.calls += 1
        if refresh:
            self.size = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
        if refresh or self.calls % 100 == 0:
            self.low = min(self.low, shutil.disk_usage(ROOT).free)
        self.cost = dict(
            seconds=now() - self.start,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            gpu=torch.cuda.max_memory_allocated(),
            free=self.low,
            bytes=self.size,
        )
        require(
            self.cost["seconds"] < self.limit
            and max(self.cost["rss"], self.cost["gpu"]) <= 8 * 2**30
            and self.size <= 20 * 2**30
            and self.low >= 30 * 2**30,
            LIMIT,
        )


def verified(path, rec, ledger):
    require(
        path.stat().st_size == rec.get("bytes", rec.get("size"))
        and sha(path) == rec["sha256"],
        ASSET + " " + str(path),
    )
    ledger.append(dict(path=str(path), bytes=path.stat().st_size, sha256=rec["sha256"]))
    return path


def inputs(c, i, stage, seal, logs, g):
    def source(k):
        return verified(
            old.E / "task-013" / seal["attempt"] / k,
            seal["external"][k],
            logs["inputs"],
        )

    roles = read(FOLDS)["folds"][c]
    target = None
    if stage == "test":
        k = c + "-targets.npz"
        with np.load(verified(old.T / k, read(FILES)[k], logs["inputs"])) as f:
            ids = f["objects"].tolist()
            target = f["masks"], f["labels"], f["metadata"]
        require(set(ids).isdisjoint(sum(roles.values(), [])), ASSET)
    else:
        ids = roles[stage]
    n = len(ids)
    require(
        n == len(set(ids))
        and len(set(sum(roles.values(), []))) == sum(map(len, roles.values())),
        ASSET,
    )
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    refs = [r for r in rows(H / (stage + "-binding.csv")) if r["category"] == c]
    require(
        len(refs) == 12
        and all(
            r["ids"] == digest and int(r["n"]) == n and int(r["view"]) == j
            for j, r in enumerate(refs)
        ),
        ASSET,
    )
    with np.load(source(c + "-native.npz")) as f:
        require(f.files == mm.KEYS, ASSET)
        native = {}
        for k, z in zip(mm.KEYS, [32, 63, 63, 63, 63, 63, 42]):
            a = f[k]
            require(
                a.shape == (n, 12, z * z)
                and a.dtype == np.float32
                and np.isfinite(a).all(),
                ASSET,
            )
            native[k] = a
    bank = read(H / (c + "-design.json"))
    assigned = rows(H / "assignments.csv")
    extra = []
    for j in range(12):
        g.check()
        with np.load(source(f"{c}-{j}-lights.npz")) as f:
            require(f.files == list("01234"), ASSET)
            arrays = [f[k] for k in f.files]
        for x, (h, w) in zip(
            arrays, [(32, 32), (32, 31), (31, 32), (31, 31), (42, 42)]
        ):
            require(
                x.shape == (n, 10, h, w)
                and x.dtype == np.float32
                and np.isfinite(x).all(),
                ASSET,
            )
        base = arrays[0]
        avg = native["M0"][:, j].reshape(n, 32, 32)
        err = float(abs(base.mean(1) - avg).max())
        design = bank[j]["design"]
        if stage == "fit":
            actual = mm.design(base, i, j)
            require(
                all(
                    design[k] == actual[k]
                    for k in ("random", "winner", "rotation", "candidates")
                )
                and np.allclose(design["loss"], actual["loss"], atol=1e-12, rtol=0),
                ASSET,
            )
        for key, groups in zip(["M234", "M5"], mm.validate(design)[:2]):
            lines = [
                r
                for r in assigned
                if r["category"] == c
                and int(r["view_index"]) == j
                and r["method"] == key
            ]
            require(
                [r["phase"] for r in lines] == list("hvd")
                and all(
                    np.array_equal(np.array(r["lamps"].split(), int) - 1, group)
                    for r, group in zip(lines, groups)
                ),
                ASSET,
            )
        b, *other = replay(base, avg, arrays[1:4], design)
        diff = float(abs(b.reshape(n, -1) - native["M2"][:, j]).max())
        require(max(err, diff) <= 2e-6, REG)
        logs["replay"].append(dict(category=c, view=j, n=n, ids=digest, A=err, B=diff))
        if stage == "fit":
            ref = mm.reconstruct(base, avg, arrays[1:4], design)
            for key, z in zip(mm.KEYS[:6], ref):
                require(abs(z.reshape(n, -1) - native[key][:, j]).max() <= 2e-6, REG)
        extra.append(other)
    raw = {k: native[v] for k, v in HIST.items()}
    raw.update(
        {
            k: np.stack(seq, 1).reshape(n, 12, -1)
            for k, seq in zip(["S", "Bbal", "B40"], zip(*extra))
        }
    )
    weights = None
    if stage in ("development", "test"):
        weights = np.load(source(c + "-weights.npy"))
        if stage == "development":
            require(
                np.array_equal(
                    weights, rng(420122, i).multinomial(n, [1 / n] * n, 10000)
                ),
                ASSET,
            )
    return ids, raw, target, weights


def calibrate(c, raw, ids, logs):
    cuts = {}
    for k in ("A", "B"):
        hist = read(H / "thresholds.json")[c][HIST[k]]
        q = np.quantile(raw[k].reshape(6, -1), 0.99, axis=1, method="higher")
        src = [u for u, v in zip(ids, q) if v == q.max()]
        require(q.max() == hist["patch"] and src == hist["sources"], REG)
        cuts[k] = float(q.max())
        for u, v in zip(ids, q):
            logs["source"].append(
                dict(
                    category=c, method=k, identity=u, p99=float(v), source=int(u in src)
                )
            )
    count = int((mm.pixels(raw["A"]) > cuts["A"]).sum())
    b = mm.pixels(raw["B"])
    cuts["Bcal"] = float(budget(b, count))
    cuts.update(P=cuts["A"], V=cuts["A"], U=cuts["A"], Q=cuts["B"])
    logs["budget"].append(
        dict(category=c, **cuts, K=count, achieved=int((b > cuts["Bcal"]).sum()))
    )
    return cuts


def transform(raw, timing):
    t = now()
    data = {k: mm.pixels(raw[k]) for k in ["A", "B", "S"]}
    timing["readout"] = now() - t
    t = now()
    for j, (a, b, s) in enumerate(zip(data["A"], data["B"], data["S"])):
        for k, v in maps(a, b, s).items():
            if j == 0:
                data[k] = np.empty_like(data["A"])
            data[k][j] = v
    timing["sort_assign_check"] = now() - t
    return data


def observe(c, ids, data, cuts, logs, stage, mask=None, regions=None):
    metrics = {}
    historical = rows(
        H / (f"test-objects-{c}.csv" if stage == "test" else stage + "-objects.csv")
    )
    prior = {(z["identity"], z["method"]): z for z in historical if z["category"] == c}
    edge = np.ones((224, 224), bool)
    edge[7:-7, 7:-7] = False
    for k in OPER:
        x = data["B" if k == "Bcal" else k]
        t = cuts[k]
        alarm = x > t
        stats = np.zeros((len(ids), 6))
        if regions is not None:
            for u, j, ix, size in regions:
                cv = alarm[u, j].ravel()[ix].mean()
                stats[u, 0:2] += [cv, 1]
                if size == "tiny":
                    stats[u, 2:4] += [cv, 1]
        for j, ident in enumerate(ids):
            f = alarm[j]
            a = data["A"][j] > cuts["A"]
            base = data["B"][j] > cuts["B"] if k == "Q" else a
            if k in "PQVU":
                require(f.sum() == base.sum())
                if k == "V":
                    require(np.array_equal(f.sum((1, 2)), base.sum((1, 2))))
            if k in ("A", "B"):
                row = prior[ident, HIST[k]]
                count = (
                    round(float(row["pixel"]) * f.size)
                    if mask is not None
                    else int(row["pixels"])
                )
                require(count == f.sum(), REG)
            tag = dict(category=c, method=k, identity=ident)
            fr = f.any((1, 2))
            ar = a.any((1, 2))
            record = dict(
                **tag,
                K=int(f.sum()),
                added=int((f & ~a).sum()),
                cleared=int((a & ~f).sum()),
                new_views=int((fr & ~ar).sum()),
                lost_views=int((ar & ~fr).sum()),
                edge=int(f[:, edge].sum()),
            )
            if k == "P":
                logs["ties"].append(
                    dict(
                        **tag,
                        **ties(data["B"][j], x[j], t),
                        A_duplicates=f.size - np.unique(x[j]).size,
                    )
                )
            if mask is not None:
                m = mask[j]
                l = m.sum((1, 2))
                h = int((m & f).sum())
                stats[j, 4:] = [h, l.sum()]
                record.update(
                    L=int(l.sum()),
                    TP=h,
                    cap=int(min(a.sum(), l.sum())),
                    view_cap=int(np.minimum(a.sum((1, 2)), l).sum()),
                    empty=int(f[l == 0].sum()),
                    empty_change=int(f[l == 0].sum()) - int(a[l == 0].sum()),
                )
                if k in ("P", "V", "U"):
                    require(
                        int((~m & f).sum()) - int((~m & a).sum())
                        == int((m & a).sum()) - h
                    )
            logs["area"].append(record)
            counts = []
            maxima = []
            for frame in f:
                lab, num = ndimage.label(frame, np.ones((3, 3)))
                counts.append(num)
                maxima.append(int(np.bincount(lab.ravel())[1:].max(initial=0)))
            logs["components"].append(
                dict(
                    **tag,
                    counts=" ".join(map(str, counts)),
                    maxima=" ".join(map(str, maxima)),
                    areas=" ".join(map(str, f.sum((1, 2)))),
                )
            )
        metrics[k] = (alarm.mean((1, 2, 3)), stats)
    return metrics


def ratios(w, s):
    v = w.astype(float) @ s
    return np.divide(
        v[:, ::2], v[:, 1::2], out=np.full_like(v[:, ::2], np.nan), where=v[:, 1::2] > 0
    )


def develop(c, ids, data, cuts, logs, stage, weights):
    stats = observe(c, ids, data, cuts, logs, stage)
    if weights is None:
        return {}
    out = {}
    w = np.vstack([np.ones(len(ids)), weights])
    for k, (v, _) in stats.items():
        out[k] = w @ v / len(ids)
        if k in ("A", "B"):
            expected = next(
                z
                for z in rows(H / "development-risk.csv")
                if z["category"] == c
                and z["method"] == HIST[k]
                and z["metric"] == "pixel"
            )
            require(abs(out[k][0] - float(expected["point"])) < 1e-12, REG)
    require(np.array_equal(out["A"], out["P"]))
    return {(k, "pixel"): v for k, v in out.items()}


def region_grid(x, threshold, regions, tag, logs):
    for grid in (16, 32):
        groups = defaultdict(list)
        for i, j, ix, size in regions:
            coord = np.stack(np.unravel_index(ix, (224, 224))) // (224 // grid)
            single = int((coord == coord[:, :1]).all())
            groups[size, single].append((x[i, j].ravel()[ix] > threshold).mean())
        for (size, single), values in groups.items():
            logs["grid"].append(
                dict(
                    **tag,
                    grid=grid,
                    size=size,
                    single=single,
                    n=len(values),
                    coverage=np.mean(values),
                )
            )


def evaluation(c, ids, raw, data, target, cuts, folder, g, logs, i, sealed, timing):
    from tools.attribution import decoupled as de, readout as r
    from tools.attribution import ap_diagnosis as ap, p2_metrics as p2

    from sklearn.metrics import roc_auc_score

    m, y, meta = target
    n = len(y)
    require(
        m.shape == (n, 12, 224, 224)
        and m.dtype == bool
        and y.shape == (n,)
        and meta.shape == (n, 12)
        and not m[y == 0].any(),
        "mask schema",
    )
    require(
        hashlib.sha256(m.tobytes()).hexdigest()
        == next(
            z["mask_sha256"]
            for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"]
            if z["category"] == c
        ),
        "mask SHA",
    )
    original = [z for z in rows(P / "objects.csv") if z["category"] == c]
    require(len(original) == n, ASSET)
    base_rows = [z for z in rows(H / f"test-objects-{c}.csv") if z["method"] == "M0"]
    require([z["identity"] for z in base_rows] == ids, ASSET)
    obj = np.array([float(z["raw_score"]) for z in base_rows])
    gatecut = read(B / "thresholds.json")[c][0]["object"]
    fire = flags(obj, gatecut)
    require(
        all(
            v["identity"] == ids[j]
            and float(v["score"]) == obj[j]
            and float(v["threshold"]) == gatecut
            and int(v["trigger"]) == fire[j]
            and int(v["label"]) == y[j]
            for j, v in enumerate(original)
        ),
        "011B gate",
    )
    regions = r.st.surfaces(m)
    for size in ["all", "tiny", "small", "large"]:
        for grid in (16, 32):
            one = []
            for _, _, ix, s in regions:
                if size != "all" and s != size:
                    continue
                yx = np.stack(np.unravel_index(ix, (224, 224))) // (224 // grid)
                one.append(bool((yx == yx[:, 0:1]).all()))
            logs["geometry"].append(
                dict(
                    category=c,
                    size=size,
                    grid=grid,
                    n=len(one),
                    single=sum(one),
                    cross=len(one) - sum(one),
                )
            )
    totals = de.totals(m, y, fire, regions)
    require(
        all(
            int(v[k]) == totals[k][j, 1]
            for j, v in enumerate(original)
            for k in ("pixels", "nonempty", "all", "tiny", "small", "large")
        ),
        "011B regions",
    )
    nonempty = m.any((-1, -2))
    pop = dict(
        n=n,
        normal=int(sum(y == 0)),
        abnormal=int(sum(y == 1)),
        views=meta.size,
        pixels=m.size,
        positive=int(m.sum()),
        regions=len(regions),
        nonempty=int(nonempty.sum()),
        disagreement=int((meta != nonempty).sum()),
    )
    prior = next(z for z in rows(P / "population.csv") if z["category"] == c)
    require(all(int(prior[k]) == v for k, v in pop.items()), "011B population")
    logs["population"].append(
        dict(
            category=c,
            **pop,
            oauc=roc_auc_score(y, obj),
            fp=int(fire[y == 0].sum()),
            fn=int((~fire[y == 1]).sum()),
            passed_pixels=int(m[fire].sum()),
            passed_regions=int(totals["all"][:, 0].sum()),
        )
    )
    weights = p2.bootstrap_weights(y, rng(420123, i), 10000)
    require(np.array_equal(sealed, weights), ASSET)
    stats = observe(c, ids, data, cuts, logs, "test", m, regions)
    out = {}
    effects = {
        (z["method"], z["metric"]): float(z["point"])
        for z in rows(H / "test-effects.csv")
        if z["category"] == c
    }
    exact = equation(data["A"], data["P"], m)
    w = np.vstack([np.ones(n, np.int16), weights])
    gp, dist = ap.groups(m, y)
    group = torch.as_tensor(gp, device="cuda")
    mask = group == 0
    for k in METHODS:
        g.check(True)
        tag = dict(category=c, method=k)
        t0 = now()
        x = data[k] if k in data else mm.pixels(raw[k])
        timing["readout"] += now() - t0
        require(np.isfinite(x).all(), ASSET)
        v = torch.as_tensor(x, device="cuda")
        key, h, p, t = r.count_tables(v, group)
        z = de.aps(p, t, w, fire, g)
        require(np.isfinite(z[:, 0]).all(), "INCONCLUSIVE")
        direct = None
        if c in ("Bird", "Car"):
            ix = [0, 1, -1]
            direct = max(
                float(abs(de.independent(x, m, w[ix], active) - z[ix, j]).max())
                for j, active in enumerate([np.ones(n, bool), fire])
            )
            require(direct <= 1e-10, "direct AP")
        loss = (h * (np.diff(h[0], prepend=0) / h[0, -1] / h.sum(0))).sum(1)
        require(abs(loss.sum() - 1) < 1e-10 and abs(loss[0] - z[0, 0]) < 1e-10, "loss")
        detail = {
            f"{s}{rad}": value
            for rad in (7, 14, 28)
            for s, value in zip("ABCD", ap.project(loss, rad)[1:])
        }
        logs["fp"].extend(
            dict(**tag, **q)
            for q in ap.operating_rows(key, h, np.bincount(gp.ravel(), minlength=7))
        )
        for level in [0.5, 0.75, 0.9]:
            at = np.searchsorted(h[0], level * h[0, -1])
            for rad in [7, 14]:
                vals = ap.project(h[:, at], rad)
                sizes = ap.project(np.bincount(gp.ravel(), minlength=7), rad)
                logs["near"].append(
                    dict(
                        **tag,
                        target=level,
                        radius=rad,
                        cut=key[at],
                        recall=vals[0] / sizes[0],
                        near=int(vals[4]),
                        near_fpr=vals[4] / sizes[4],
                        fraction=vals[4] / vals[1:].sum(),
                        background=int(vals[1:].sum()),
                        normal=int(vals[1]),
                        empty=int(vals[2]),
                        empty_rate=vals[2] / sizes[2],
                    )
                )
        if k not in OPER:
            out[k, "AP"] = z[:, 0]
            if k in HIST:
                require(abs(effects[HIST[k], "AP"] - z[0, 0]) <= 1e-7, REG)
            logs["diagnostics"].append(
                dict(**tag, within=None, conditional=z[0, 2], direct=direct, **detail)
            )
            del p, t, v, x
            continue
        threshold = cuts[k]
        region_grid(x, threshold, regions, tag, logs)
        op = x > threshold
        edge = np.ones((224, 224), bool)
        edge[7:-7, 7:-7] = False
        for which, sel in [("edge", edge), ("interior", ~edge)]:
            logs["border"].append(
                dict(
                    **tag,
                    zone=which,
                    pixels=int(sel.sum() * n * 12),
                    normal_fpr=op[y == 0][:, :, sel].mean(),
                    positive=int(m[:, :, sel].sum()),
                    hits=int((op & m)[:, :, sel].sum()),
                )
            )
        del op
        objap = (p.double() * p.double().cumsum(1) / t.clamp_min(1)).sum(1) / p.sum(
            1
        ).clamp_min(1)
        objap = objap.cpu().numpy()
        within = r.row_ap(v.view(n * 12, -1), mask.view(n * 12, -1)).reshape(n, 12)
        del p, t, v
        pos, neg, pro = p2.region_histograms(x, m, "cuda")

        pixel = (x > threshold).mean((1, 2, 3))
        for j, ident in enumerate(ids):
            logs["objects"].append(
                dict(
                    **tag,
                    identity=ident,
                    label=y[j],
                    ap=objap[j] if m[j].any() else None,
                    trigger=int(fire[j]),
                    raw_score=obj[j],
                    pixel=pixel[j],
                    within=r.mean(within[j, np.isfinite(within[j])]),
                    peak=x[j].max(),
                )
            )
        for size in ["tiny", "small", "large"]:
            cov = [
                float((x[u, j].ravel()[ix] > threshold).mean())
                for u, j, ix, s in regions
                if s == size
            ]
            logs["regions"].append(
                dict(
                    **tag,
                    size=size,
                    n=len(cov),
                    coverage=r.mean(cov),
                    hit=r.mean([v >= 0.5 for v in cov]),
                )
            )
        logs["operating"].extend(
            dict(**tag, **row)
            for row in de.operating(x, m, y, np.ones(n, bool), regions)
        )
        parts = []
        for j in range(0, len(w), 128):
            g.check()
            b = w[j : j + 128].astype(float)
            tp = b @ pos
            fp = b @ neg
            normal = b[:, y == 0] / sum(y == 0)
            parts.append(
                np.column_stack(
                    [p2.integrate_histograms(tp, fp, limit) for limit in (0.30, 0.05)]
                    + [normal @ pixel[y == 0]]
                )
            )
            g.check()
        values = np.column_stack(
            [
                z[:, 0],
                np.vstack(parts),
                z[:, 1],
                ratios(w, stats[k][1])[:, ::-1],
                z[:, 2],
            ]
        )
        for metric, col in zip(MET, values.T):
            out[k, metric] = col
        if k == "B":
            for metric in MET:
                out["Bcal", metric] = out[k, metric]
            out["Bcal", "pixel"] = (
                w[:, y == 0].astype(float) @ stats["Bcal"][0][y == 0] / sum(y == 0)
            )
            for metric, col in zip(
                ["PRO", "tiny", "recall"], ratios(w, stats["Bcal"][1]).T
            ):
                out["Bcal", metric] = col
        require(abs(pro - values[0, 1]) < 1e-10, REG)
        if k in HIST:
            for metric in MET[:5]:
                require(abs(effects[HIST[k], metric] - out[k, metric][0]) <= 1e-7, REG)
        logs["diagnostics"].append(
            dict(
                **tag,
                within=np.nanmean(within),
                conditional=z[0, 2],
                direct=direct,
                **detail,
            )
        )
        del x
        g.check(True)
    diff = out["P", "AP"][0] - out["A", "AP"][0]
    require(
        abs(exact - diff) <= 1e-10
        and np.array_equal(out["P", "pixel"], out["A", "pixel"])
    )
    logs["identity"].append(
        dict(category=c, equation=exact, delta=diff, error=abs(exact - diff))
    )
    return out


def summarize(blocks, logs, stage):
    test = stage == "test"
    categories = list(blocks)
    point = {}
    extra = "P-B P-U P-V B-Q Q-A B-P M4-B M5-Bbal M1-B40 Bbal-B P-Bcal".split()
    for c, d in blocks.items():
        for k in OPER[1:]:
            for metric in MET if test else ["pixel"]:
                d[k + "-A", metric] = d[k, metric] - d["A", metric]
        if test:
            for pair in extra:
                left, right = pair.split("-")
                for metric in MET if left in OPER and right in OPER else ["AP"]:
                    d[pair, metric] = d[left, metric] - d[right, metric]
            d["rank", "AP"] = (d["P-A", "AP"] + d["B-Q", "AP"]) / 2
            d["distribution", "AP"] = (d["Q-A", "AP"] + d["B-P", "AP"]) / 2
            d["interaction", "AP"] = d["B-Q", "AP"] - d["P-A", "AP"]
            require(
                np.allclose(
                    d["rank", "AP"] + d["distribution", "AP"],
                    d["B-A", "AP"],
                    equal_nan=True,
                )
            )
    macro = {
        k: np.mean([d[k] for d in blocks.values()], 0) for k in blocks[categories[0]]
    }
    for c, d in [*blocks.items(), ("macro", macro)]:
        for key, v in d.items():
            k, metric = key
            wins = (
                sum(b[key][0] > 0 for b in blocks.values())
                if c == "macro" and "-" in k
                else None
            )
            valid = np.isfinite(v).all()
            lo, l, h, hi = (
                np.quantile(v[1:], [0.0125, 0.025, 0.975, 0.9875])
                if valid
                else [None] * 4
            )
            z = dict(
                category=c,
                method=k,
                metric=metric,
                point=v[0] if np.isfinite(v[0]) else None,
                low=l,
                high=h,
                lower975=lo,
                upper975=hi,
                wins=wins,
                undefined=int((~np.isfinite(v)).sum()),
            )
            logs["effects"].append(z)
            if c == "macro":
                point[key] = z
    require(np.all(macro["P-A", "pixel"] == 0))
    if not test:
        for k in ["A", "B"]:
            prior = next(
                z
                for z in rows(H / "development-risk.csv")
                if z["category"] == "macro"
                and z["method"] == HIST[k]
                and z["metric"] == "pixel"
            )
            require(abs(float(prior["point"]) - macro[k, "pixel"][0]) < 1e-12, REG)
        return "PASS"
    for k, n in dict(
        n=699,
        normal=200,
        abnormal=499,
        positive=88383,
        views=8388,
        pixels=420876288,
        regions=5681,
        nonempty=3260,
        fp=20,
        fn=94,
    ).items():
        require(sum(z[k] for z in logs["population"]) == n, REG)
    require(
        sum(z["ap"] is not None and z["method"] == "A" for z in logs["objects"]) == 431,
        REG,
    )
    if any(
        point[k, m]["undefined"]
        for k, m in [("P-B", "AP"), ("P-U", "AP")]
        + [
            ("P-A", metric)
            for metric in ("AP", "pixel", "recall", "tiny", "pro30", "pro05")
        ]
    ):
        return "INCONCLUSIVE"
    ap = point["P-A", "AP"]
    if not (
        ap["point"] >= 0.005
        and ap["wins"] >= 7
        and ap["lower975"] > 0
        and point["P-B", "AP"]["lower975"] > -0.002
    ):
        return "STOP_FIXED_AREA_AP"
    recall = point["P-A", "recall"]
    if not (
        recall["point"] > 0
        and recall["low"] > 0
        and min(point["P-A", k]["low"] for k in ("tiny", "pro30", "pro05")) >= -0.01
    ):
        return "STOP_FIXED_AREA_OPERATING"
    shift = point["P-U", "AP"]
    if not (shift["point"] > 0 and shift["low"] > 0):
        return "INCONCLUSIVE_SHIFT"
    return "GO_FIXED_AREA_EXPLORATORY"


def probe(g):
    from . import readout as r, decoupled as de

    t = now()
    a = np.random.default_rng(420123).random((1, 12, 224, 224), dtype=np.float32)
    data = maps(a[0], 1 - a[0], a[0])
    require(all(v.size == 602112 for v in data.values()))
    x = torch.as_tensor(a, device="cuda")
    group = torch.ones_like(x, dtype=torch.long)
    group.view(-1)[:1000] = 0
    key, h, p, total = r.count_tables(x, group)
    de.aps(p, total, np.ones((3, 1)), np.ones(1, bool), g)
    torch.cuda.synchronize()
    g.check(True)
    return dict(
        seconds=now() - t,
        N=a.size,
        **{k: v for k, v in g.cost.items() if k != "seconds"},
    )


@torch.inference_mode()
def main(stage):
    head = gate(stage)
    folder = ROOT / stage
    folder.mkdir(exist_ok=False, parents=True)
    logs = defaultdict(list)
    g = Guard(stage)
    status = "PASS"
    initial = set(R.iterdir())
    cfg = textsha(R / "freeze.json")
    try:
        if stage == "probe":
            logs["probe"].append(probe(g))
        else:
            seal = read(H / (stage + "-seal.json"))
            require(
                seal["stage"] == stage
                and seal["config"] == textsha(H / "frozen.json")
                and seal["status"] == ("STOP_MIISPR_AP" if stage == "test" else "PASS"),
                ASSET,
            )
            for name, digest in seal["outputs"].items():
                require(textsha(H / name) == digest, ASSET + " " + name)
            folds = read(FOLDS)["folds"]
            cuts = read(R / "thresholds.json") if stage in STAGES[3:] else {}
            blocks = {}
            for i, c in enumerate(sorted(folds)):
                g.check(True)
                t = now()
                ids, raw, target, w = inputs(c, i, stage, seal, logs, g)
                timing = dict(category=c, n=len(ids), archive_verify_replay=now() - t)
                torch.cuda.synchronize()
                if stage == "calibration":
                    cuts[c] = calibrate(c, raw, ids, logs)
                data = transform(raw, timing)
                t = now()
                base = timing["readout"]
                if stage == "test":
                    out = evaluation(
                        c,
                        ids,
                        raw,
                        data,
                        target,
                        cuts[c],
                        folder,
                        g,
                        logs,
                        i,
                        w,
                        timing,
                    )
                elif stage == "fit":
                    out = {}
                else:
                    out = develop(c, ids, data, cuts[c], logs, stage, w)
                torch.cuda.synchronize()
                timing["evaluation"] = now() - t - (timing["readout"] - base)
                if out:
                    np.savez(
                        folder / (c + "-draws.npz"),
                        **{k + "_" + m: v for (k, m), v in out.items()},
                    )
                    blocks[c] = out
                del raw, data, target
                logs["cost"].append(timing)
                g.check(True)
                print(stage, c, timing, g.cost, flush=True)
            require(
                sum(z["n"] for z in logs["cost"])
                == dict(fit=180, calibration=60, development=59, test=699)[stage],
                ASSET,
            )
            if stage == "calibration":
                save(R / "thresholds.json", cuts)
            if blocks:
                status = summarize(blocks, logs, stage)
        for k, v in logs.items():
            if len(v) > 1500:
                for c in folds:
                    table(
                        R / f"{stage}-{k}-{c}.csv", [z for z in v if z["category"] == c]
                    )
            else:
                table(R / f"{stage}-{k}.csv", v)
        require(
            git("rev-parse", "HEAD") == head
            and binding() == read(R / "freeze.json")["binding"],
            ASSET,
        )
        external = {
            p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in folder.glob("*.npz")
        }
        g.check(True)
        save(
            R / (stage + "-seal.json"),
            dict(
                head=head,
                config=cfg,
                status=status,
                stage=stage,
                cost=g.cost,
                external=external,
                outputs={
                    p.name: textsha(p) for p in sorted(set(R.iterdir()) - initial)
                },
                python=sys.version,
                numpy=np.__version__,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
            ),
        )
        print(stage, status, g.cost, flush=True)
    except Exception as exc:
        traceback.print_exc()
        status = next(
            (
                k
                for k in (LIMIT, ASSET, REG, "BLOCKED_INVARIANT", "INCONCLUSIVE")
                if k in str(exc)
            ),
            ASSET if isinstance(exc, OSError) else "BLOCKED_IMPLEMENTATION",
        )
        save(
            folder / "failure.json",
            dict(head=head, stage=stage, status=status, error=str(exc), cost=g.cost),
        )
        raise


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        require(
            git("rev-parse", "HEAD") == PARENT
            and git("branch", "--show-current") == BRANCH
        )
        save(
            R / "freeze.json",
            dict(
                parent=PARENT,
                branch=BRANCH,
                binding=binding(),
                hours=HOURS,
                GiB=dict(rss=8, gpu=8, output=20, free=30),
                primary="P",
                methods=METHODS,
                draws=10000,
                seeds=[420122, 420123],
                quantiles=[0.0125, 0.025, 0.975, 0.9875],
            ),
        )
    else:
        main(sys.argv[1])
