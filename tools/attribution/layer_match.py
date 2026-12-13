"""TASK-010C frozen CPU matching. Run one sealed phase per process."""

import sys
import time
import os
import numpy as np
from tools.attribution.layer_assets import (
    CACHE,
    MAN,
    ROOT,
    R,
    check,
    t,
    n,
    enable_offline,
    Guard,
    Path,
)
from tools.attribution import st_nrc_math as math

LAYERS = ("M4", "M8", "M12")
METHODS = LAYERS + ("Mavg", "Mscale")
PHASES = (*t.ROLES, "test")
CATS = sorted(t.read(t.FOLDS)["folds"])


def write(path, data):
    n.write(path, data)


def table(name, rows):
    with (R / name).open("x", encoding="utf8", newline="") as f:
        w = t.csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def ordered(a):
    peak = a.max(-1)
    result = np.zeros(len(a))
    for j in range(12):
        result += peak[:, j]
    return result / 12


def mix(x, s):
    a, b, c = [x[k] for k in LAYERS]
    u, v, w = [s[k] for k in LAYERS]
    return dict(**x, Mavg=(a + b + c) / 3, Mscale=v * ((a / u + b / v + c / w) / 3))


def reduce(raw, legal, gamma):
    # Keep the inherited slot-layout and FP32 light reduction, including edge groups.
    penalized = raw + np.float32(gamma) * math.RING.astype(np.float32)
    lamps = np.empty((len(raw), 10), np.float64)
    scores = np.empty(len(raw), np.float64)
    for slots in math.offset_types():
        chosen = (legal == np.isin(np.arange(9), slots)).all(1)
        if not chosen.any():
            continue
        bank = penalized[chosen][..., slots]
        scores[chosen] = bank.min(axis=-1).min(axis=-1).mean(axis=1)
        lamps[chosen] = bank.min(axis=(-1, -2))
    return scores, lamps


def match(query, ref, gamma):
    score = np.empty(256)
    light = np.empty((256, 10))
    for start in range(0, 256, 64):
        idx = np.arange(start, start + 64)
        score[idx], light[idx] = reduce(
            *math.squared_distances(query[idx], ref, idx), gamma
        )
    check(
        np.isfinite(light).all()
        and light.min() >= 0
        and abs(score - light.mean(-1)).max() <= 2e-6,
        "T2",
    )
    return score, light


def view(p, index, ids, j, b):
    a = np.load(p, mmap_mode="r", allow_pickle=False)
    ix = np.array([index[i] * 120 + j * 10 for i in ids])[:, None] + np.arange(10)
    data, norm = math.normalize(a[ix, b])
    check(abs(norm - 1).max() <= 0.005, "norm")
    return data.transpose(2, 1, 0, 3).copy(), [float(norm.min()), float(norm.max())]


def cache(c, split, manifest, audit):
    r = next(v for v in audit["caches"] if v["category"] == c and v["split"] == split)
    path = CACHE / r["registered_path"]
    p = path / "features.npy"
    ids, paths = n.ordered_groups(manifest[split][c], c)
    check(
        p.stat().st_mtime_ns == r["mtime"]
        and p.stat().st_size == int(r["file_bytes"])
        and t.sha(path / "features.json") == r["metadata_sha256"]
        and n.hashlib.sha256("".join(s + "\n" for s in paths).encode()).hexdigest()
        == r["order_sha256"],
        "cache binding",
    )
    return p, {v: i for i, v in enumerate(sorted(ids))}


def archived(c, phase, ids, audit):
    if phase != "test":
        path, _ = t.verify_archive(phase, c, ids)
        with np.load(path) as f:
            bank = f["raw"]
            lamps = f["diagnostics"][..., 28:38]
        past = [
            r for r in t.records(t.S / (phase + "-objects.csv")) if r["category"] == c
        ]
        check(
            [r["object_sha256"] for r in past] == ids
            and np.array_equal(bank.mean((1, 3))[:, 2], [float(r["T2"]) for r in past]),
            "B8 archived order/mean",
        )
    else:
        arrays = []
        lights = []
        for j in range(12):
            key = f"scores/{c}/view-{j:02d}"
            p = Path("E:/date/task-008c3-st-nrc") / key
            for ext in (".json", ".npz"):
                check(
                    t.sha(p.with_suffix(ext)) == audit["files"][key + ext]["sha256"],
                    "test seal",
                )
            meta = t.read(p.with_suffix(".json"))
            check(
                meta["view"] == j
                and meta["category"] == c
                and meta["objects"] == ids
                and meta["sha256"] == audit["files"][key + ".npz"]["sha256"],
                "order",
            )
            with np.load(p.with_suffix(".npz")) as f:
                arrays.append(f["raw"])
                lights.append(f["diagnostics"][..., 28:38])
        bank = np.stack(arrays, 1)
        lamps = np.stack(lights, 1)
    raw = bank[:, :, 2]
    check(
        bank.flags.c_contiguous
        and bank.dtype == lamps.dtype == np.float64
        and raw.shape == (len(ids), 12, 256)
        and lamps.shape == raw.shape + (10,)
        and np.isfinite(lamps).all()
        and lamps.min() >= 0
        and abs(lamps.mean(-1) - raw).max() <= 2e-6,
        "archive",
    )
    return raw, lamps, t.native(bank)


def run_class(c, phase, roles, manifest, audit, folder, g, logs):
    train, index = cache(c, "train", manifest, audit)
    fit = roles["fit"]
    loo = phase == "fit"
    allids = sum([roles[k] for k in t.ROLES], [])
    check(
        len(set(allids)) == len(allids) == len(index)
        and set(index) == set(allids)
        and len(fit) == 18
        and len(roles["calibration"]) == 6
        and all(
            not r["object_anomaly"] and not r["image_anomaly"]
            for r in manifest["train"][c]
        ),
        "split",
    )
    if phase == "test":
        target, idx = cache(c, "test", manifest, audit)
        p = Path(f"E:/date/task-007a3-p2/attempt-2/test/{c}/ordering.json")
        check(
            t.sha(p)
            == t.read(Path("results/real_defect_evaluation/external-hashes.json"))[
                f"attempt-2/test/{c}/ordering.json"
            ]["sha256"],
            "test order",
        )
        ids = t.read(p)["objects"]
        check(
            len(ids) == len(idx)
            and set(ids) == set(idx)
            and set(ids).isdisjoint(index),
            "test isolation",
        )
    else:
        ids = roles[phase]
        target, idx = train, index
    raw, lamps, m8score = archived(c, phase, ids, audit)
    old = t.read(t.S / "fit.json")["classes"][c]
    prior = {} if loo else t.read(R / "fit.json")[c]
    x = {"M8": raw}
    stats = {}
    scales = {}
    gammas = {}
    for b, k in enumerate(LAYERS):
        start = time.monotonic()
        a = raw if b == 1 else np.empty_like(raw)
        lights = lamps if b == 1 else np.empty_like(lamps)
        gammas[k] = []
        for j in range(12):
            g.check(True)
            gamma = old[j]["gamma"] if b == 1 else None if loo else prior["gamma"][k][j]
            if b != 1 or j == 0:
                ref, rnorm = view(train, index, fit, j, b)
                if loo and b != 1:
                    gamma = n.gamma_for(ref)
                if b == 1:
                    check(n.gamma_for(ref) == gamma, "gamma regression")
            for z in range(0, len(ids), 10):
                subset = ids[z : z + 10]
                query, qnorm = (
                    view(target, idx, subset, j, b)
                    if not loo or (b == 1 and j)
                    else (ref[:, :, z : z + 10], rnorm)
                )
                logs["norms"].append(
                    dict(
                        category=c,
                        layer=k,
                        view=j,
                        start=z,
                        minimum=qnorm[0],
                        maximum=qnorm[1],
                    )
                )
                for q, ident in enumerate(subset):
                    if b == 1 and (j or z or q):
                        continue
                    ix = math.reference_indices(fit, ident, loo)
                    check(len(ix) == (17 if loo else 18), "LOO")
                    score, lamp = match(
                        query[:, :, q], ref[:, :, ix] if phase != "test" else ref, gamma
                    )
                    if b == 1:
                        base = raw[0, 0]
                        err = float(abs(base - score).max())
                        le = float(abs(lamp - lamps[0, 0]).max())
                        check(
                            max(err, le) <= 2e-6
                            and np.array_equal(
                                np.argsort(base, kind="stable"),
                                np.argsort(score, kind="stable"),
                            ),
                            "B8 regression",
                        )
                        if not loo:
                            cut = t.read(t.R / "thresholds.json")[c][0]["patch"]
                            check(
                                np.array_equal(base > cut, score > cut), "B8 threshold"
                            )
                        logs["regression"].append(
                            dict(
                                category=c,
                                identity=ident,
                                gamma=gamma,
                                score_error=err,
                                lamp_error=le,
                                rank=True,
                                refs=len(ix),
                            )
                        )
                        np.save(folder / (c + "-regression.npy"), score)
                    else:
                        a[z + q, j] = score
                        lights[z + q, j] = lamp
                del query
            if b != 1 or j == 0:
                del ref
            gammas[k].append(gamma)
            g.check(True)
        x[k] = a
        scales[k] = (
            max(float(np.median(a.mean(-1))), 1e-6) if loo else prior["scale"][k]
        )
        stats[k] = dict(
            mean=float(a.mean()),
            minimum=float(a.min()),
            maximum=float(a.max()),
            lamp_means=lights.mean((0, 1, 2)).tolist(),
            lamp_std=lights.std((0, 1, 2)).tolist(),
            seconds=time.monotonic() - start,
            reference_bytes_per_view=18 * 10 * 256 * 768 * 4,
        )
        if b != 1:
            np.save(folder / (c + "-" + k + "-lights.npy"), lights.astype(np.float32))
    x = mix(x, scales)
    scores = {k: m8score if k == "M8" else ordered(a) for k, a in x.items()}
    np.savez(
        folder / (c + ".npz"),
        ids=np.array(ids),
        **x,
        **{k + "_score": a for k, a in scores.items()},
    )
    if phase in t.ROLES[1:]:
        normal(c, phase, ids, x, scores, logs, folder, g)
    return dict(scale=scales, gamma=gammas, stats=stats, objects=len(ids))


def interval(z):
    return [float(v) for v in np.quantile(z, [0.025, 0.975])]


def normal(c, phase, ids, x, scores, logs, folder, g):
    cal = phase == "calibration"
    old = t.read(t.R / "thresholds.json")[c][0]
    past = [r for r in t.records(t.R / (phase + "-objects.csv")) if r["category"] == c]
    check([r["identity"] for r in past] == ids, "historical order")
    cuts = {} if cal else t.read(R / "thresholds.json")[c]
    flags = {}
    for k in METHODS:
        if cal:
            cut = t.cut(c, "R0", x[k], scores[k], ids, None)
            if k == "M8":
                check(cut == old, "threshold regression")
                cut = dict(old, source="009B2")
                for stage in ["fit", "calibration"]:
                    base = (
                        ROOT / t.read(R / (stage + "-seal.json"))["attempt"]
                        if stage == "fit"
                        else folder
                    )
                    sample = np.load(base / (c + "-regression.npy"))
                    with np.load(base / (c + ".npz")) as f:
                        check(
                            np.array_equal(
                                f[k][0, 0] > cut["patch"], sample > cut["patch"]
                            ),
                            "first view thresholds",
                        )
            cuts[k] = dict(cut, method=k)
        th = cuts[k]
        flags[k] = t.flags(x[k], scores[k], (th["patch"], th["object"]))
    logs["cuts"][c] = cuts
    ref, base = flags["M8"]
    check(
        all(
            float(r["R0_score"]) == scores["M8"][i]
            and int(r["R0_count"]) == ref[i].sum()
            and int(r["R0_object"]) == base[i]
            and float(r["R0_p99"]) == t.p99(x["M8"])[i]
            for i, r in enumerate(past)
        ),
        "historical risk",
    )
    for k, (f, o) in flags.items():
        for i, ident in enumerate(ids):
            new, cleared = t.changes(f[i], ref[i])
            logs["objects"].append(
                dict(
                    category=c,
                    identity=ident,
                    method=k,
                    score=scores[k][i],
                    patch_count=f[i].sum(),
                    patch=f[i].mean(),
                    object=int(o[i]),
                    added=new,
                    cleared=cleared,
                    new_object=int(o[i] and not base[i]),
                    cleared_object=int(base[i] and not o[i]),
                    **{f"v{j}": int(f[i, j].sum()) for j in range(12)},
                )
            )
        logs["risk"].append(
            dict(
                category=c,
                method=k,
                patch=f.mean(),
                object=o.mean(),
                patch_count=f.sum(),
                objects=o.sum(),
                added=(f & ~ref).sum(),
                cleared=(ref & ~f).sum(),
                new_object=(o & ~base).sum(),
                cleared_object=(base & ~o).sum(),
            )
        )
    if cal:
        return
    rng = np.random.default_rng(np.random.SeedSequence(420104).spawn(10)[CATS.index(c)])
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000).astype(
        np.uint8
    )
    np.save(folder / (c + "-weights.npy"), w)
    f, o = flags["Mavg"]
    data = np.column_stack([f.mean((1, 2)) - ref.mean((1, 2)), o.astype(float) - base])
    draws = []
    g.check(True)
    for j in range(0, 10000, 128):
        g.check()
        draws.append(w[j : j + 128] @ data / len(ids))
        g.check()
    logs["diff"][c] = np.vstack([data.mean(0), *draws])


def summarize(phase, logs):
    for k in ["regression", "norms", "objects", "risk"]:
        rows = logs[k]
        if not rows:
            continue
        if k == "risk":
            for method in METHODS:
                sub = [r for r in rows if r["method"] == method]
                rows.append(
                    dict(
                        category="macro",
                        method=method,
                        **{
                            field: np.mean([r[field] for r in sub])
                            if field in ("object", "patch")
                            else sum(r[field] for r in sub)
                            for field in sub[0]
                            if field not in ("category", "method")
                        },
                    )
                )
        table(phase + "-" + k + ".csv", rows)
    if phase == "calibration":
        write(R / "thresholds.json", logs["cuts"])
    if phase != "development":
        return "PASS"
    d = logs["diff"]
    d["macro"] = np.mean(list(d.values()), axis=0)
    result = []
    for c, a in d.items():
        for j, k in enumerate(["patch", "object"]):
            lo, hi = interval(a[1:, j])
            result.append(
                dict(
                    category=c, metric=k, delta=a[0, j], lower=lo, upper=hi, draws=10000
                )
            )
    table("intervals.csv", result)
    return (
        "PASS"
        if result[-2]["upper"] <= 0.01 and result[-1]["upper"] <= 0.05
        else "STOP_NORMAL_RISK"
    )


def gate(phase):
    check(not t.git("status", "--porcelain"), "dirty tree")
    cfg = t.read(R / "frozen.json")
    for path, digest in cfg["bindings"].items():
        check(t.git("rev-parse", "HEAD:" + path) == digest, path)
    for prev in PHASES[: PHASES.index(phase)]:
        p = R / (prev + "-seal.json")
        check(
            t.git("rev-parse", "HEAD:" + p.as_posix()) == t.git("hash-object", str(p)),
            "commit",
        )
        seal = t.read(p)
        check(
            seal["decision"] == "PASS"
            and seal["config"] == t.text_sha(R / "frozen.json")
            and seal["code"] == t.text_sha(Path(__file__)),
            "stage gate",
        )
        for key, v in seal["outputs"].items():
            check(t.text_sha(R / key) == v, key)
        for name, v in seal["external"].items():
            check(t.sha(ROOT / seal["attempt"] / name) == v, name)


def main(phase, attempt):
    enable_offline()
    check(
        os.getenv("OPENBLAS_NUM_THREADS") == "4"
        and phase in PHASES
        and attempt.isalnum(),
        "execution",
    )
    gate(phase)
    folder = ROOT / attempt
    folder.mkdir()
    g = Guard(21600 if phase == "test" else 7200)
    try:
        before = set(R.iterdir())
        audit = t.read(R / "audit.json")
        folds = t.read(t.FOLDS)["folds"]
        check(t.sha(MAN) == n.MANIFEST_SHA, "manifest")
        source = t.read(MAN)
        logs = dict(regression=[], norms=[], objects=[], risk=[], diff={}, cuts={})
        classes = {}
        for c in CATS:
            g.check(True)
            classes[c] = run_class(c, phase, folds[c], source, audit, folder, g, logs)
            print(phase, c, g.report(), flush=True)
        write(R / (phase + ".json"), classes)
        decision = summarize(phase, logs)
        seal = dict(
            phase=phase,
            attempt=attempt,
            head=t.git("rev-parse", "HEAD"),
            config=t.text_sha(R / "frozen.json"),
            code=t.text_sha(Path(__file__)),
            decision=decision,
            external={p.name: t.sha(p) for p in folder.iterdir()},
            outputs={p.name: t.text_sha(p) for p in set(R.iterdir()) - before},
            resources=g.report(),
            numpy=np.__version__,
            python=sys.version,
        )
        write(R / (phase + "-seal.json"), seal)
        print(decision, g.report())
    except Exception as e:
        write(folder / "failure.json", dict(error=repr(e), seconds=g.sec, peak=g.peak))
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
