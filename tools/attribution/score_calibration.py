"""Frozen normal-only score calibration. Run audit, fit, calibration, development in order."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import psutil

R = Path("results/score_calibration")
S = Path("results/st_nrc_mechanism")
A = Path("E:/date/task-008c2-st-nrc-verified")
OUT = Path("E:/date/task-009b")
FOLDS = Path("results/mechanism_audit/frozen-splits.json")
P0 = Path("results/generalization_audit/object-history.csv")
ROLES = ("fit", "calibration", "development")
PHASES = ("audit", *ROLES)
METHODS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C6-center-only", "C6-scale-only"]
LEFT, RIGHT = np.array(list(combinations(range(12), 2))).T
TOL = 1e-10


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(p, x):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(x, f, indent=2, allow_nan=False)
        f.write("\n")


def table(p, x):
    with p.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for v in x for k in v)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(x)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def h(b):
    return hashlib.sha256(b).hexdigest()


def git(*a):
    return subprocess.check_output(["git", *a])


def clean(p):
    return p.read_bytes().replace(b"\r\n", b"\n")


def close(a, b, t=TOL):
    err = float(np.max(abs(np.asarray(a) - np.asarray(b))))
    need(err <= t, f"regression error {err}")
    return err


class Budget:
    def __init__(self):
        self.start = time.monotonic()
        self.calls = 0
        self.low = 1 << 62
        self.peak = 0

    def check(self):
        seconds = time.monotonic() - self.start
        self.calls += 1
        m = psutil.Process().memory_info()
        self.peak = max(self.peak, getattr(m, "peak_wset", m.rss))
        self.low = min(self.low, shutil.disk_usage(OUT).free)
        self.used = sum(
            p.stat().st_size for d in (OUT, R) for p in d.rglob("*") if p.is_file()
        )
        self.seconds = seconds
        need(
            seconds < 1800
            and self.peak < 8 * 2**30
            and self.used < 2 * 2**30
            and self.low >= 5 * 2**30,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        return dict(
            checks=self.calls,
            seconds=self.seconds,
            peak_process_bytes=self.peak,
            min_free=self.low,
            output_bytes=self.used,
            system_peak=None,
        )


def identities(role, c, ids, ledger):
    flat = [i for k in ROLES for i in ids[k]]
    need(
        len(flat) == len(set(flat))
        and set(flat) == ledger
        and [len(ids[k]) for k in ROLES] == [18, 6, 5 if c == "Dice" else 6],
        "identity/split",
    )
    with (A / (role + "-objects.csv")).open() as f:
        actual = [r["object_sha256"] for r in csv.DictReader(f) if r["category"] == c]
    need(actual == ids[role], "archive order")


def sample(n, j):
    a, b = [
        np.random.default_rng(z.spawn(10)[j])
        for z in np.random.SeedSequence(42092).spawn(2)
    ]
    pairs = a.integers(256, size=(n, 66, 256, 2), dtype=np.uint16)
    index = b.integers(n, size=(10000, n))
    w = (index[:, :, None] == np.arange(n)).sum(1).astype(np.uint8)
    need(np.all(w.sum(1) == n), "draw")
    return pairs, w


def audit(folds, folder, guard):
    old = read(S / "frozen.json")["bindings"]
    need(sha(FOLDS) == old["splits"] and sha(P0) == old["p0_ledger"], "role source")
    index = read(S / "external-hashes.json")
    ledger = rows(P0)
    assets = []
    for name in ["fit.json", "calibration.json", *[r + "-objects.csv" for r in ROLES]]:
        meta = index[name]
        need(
            sha(A / name) == meta["sha256"]
            and (A / name).stat().st_size == meta["size"],
            name,
        )
        need(clean(A / name) == clean(S / name), name)
    for j, (c, ids) in enumerate(sorted(folds.items())):
        guard.check()
        for role in ROLES:
            identities(
                role,
                c,
                ids,
                {
                    v["object_sha256"]
                    for v in ledger
                    if v["category"] == c and v["official_group"] == "train_good"
                },
            )
            n = len(ids[role])
            name = f"{role}-{c}-maps.npz"
            path = A / name
            meta = index[name]
            need(
                sha(path) == meta["sha256"] and path.stat().st_size == meta["size"],
                name,
            )
            shapes = {}
            with zipfile.ZipFile(path) as z:
                for k, shape in dict(
                    raw=(n, 12, 15, 256),
                    standardized=(n, 12, 13, 256),
                    diagnostics=(n, 12, 256, 38),
                ).items():
                    if k == "diagnostics" and "diagnostics.npy" not in z.namelist():
                        continue
                    with z.open(k + ".npy") as f:
                        need(np.lib.format.read_magic(f) == (1, 0), "npy")
                        dims, fort, dt = np.lib.format.read_array_header_1_0(f)
                        need(shape == dims and not fort and dt == np.float64, "header")
                        shapes[k] = list(dims)
            assets.append(
                dict(
                    name=name,
                    **meta,
                    ids_sha=h("\n".join(ids[role]).encode()),
                    dtype="float64",
                    order="C",
                    shapes=shapes,
                )
            )
        for k, v in zip(
            ("pairs", "weights"), sample(len(ids["development"]), j), strict=True
        ):
            np.save(folder / f"{c}-{k}.npy", v)
        guard.check()
    save(R / "assets.json", assets)


def stats(m):
    mu = np.median(m, 0)
    mad = np.median(abs(m - mu), 0)
    s = np.maximum(mad, 1e-6)
    u = np.median(mu)
    t = np.exp(np.median(np.log(s)))
    return mu, mad, s, u, t, np.stack([(mu - u) / t, np.log(s / t)])


def shrink(q, v):
    return np.where(q <= 1e-12, 0, np.clip(1 - v / np.maximum(q, 1e-12), 0, 0.5))


def fit(m):
    mu, mad, s, u, t, theta = stats(m)
    n = len(m)
    jack = [stats(np.delete(m, j, 0)) for j in range(n)]
    sub = np.stack([x[-1] for x in jack])
    V = ((n - 1) / n * ((sub - sub.mean(0)) ** 2).sum(0)).mean(1)
    Q = (theta**2).mean(1)
    a, b = shrink(Q, V)
    settings = [
        (0, 0),
        (0, 0),
        (1, 1),
        (1, 0),
        (0, 1),
        (0.5, 0.5),
        (a, b),
        (a, 0),
        (0, b),
    ]
    pars = {}
    for k, (x, y) in zip(METHODS, settings, strict=True):
        center = mu if x == 1 else u + x * (mu - u)
        scale = (
            s
            if y == 1
            else np.exp(np.log(t) + y * (np.log(s) - np.log(t)))
            if y
            else np.full(12, t)
        )
        slope = t / scale
        need(np.all(np.isfinite(slope) & (slope > 0)), "affine")
        pars[k] = dict(
            center=center.tolist(),
            scale=scale.tolist(),
            slope=slope.tolist(),
            intercept=(u - slope * center).tolist(),
        )
    return dict(
        mu=mu.tolist(),
        mad=mad.tolist(),
        s=s.tolist(),
        u=u,
        t=t,
        V=V.tolist(),
        Q=Q.tolist(),
        lambdas=[a, b],
        full_floor=int((mad < 1e-6).sum()),
        loo_floor=sum(int((z[1] < 1e-6).sum()) for z in jack),
        maps=pars,
    )


def transform(d, p, k):
    v = p["maps"][k]
    z = (d - np.array(v["center"])[:, None]) / np.array(v["scale"])[:, None]
    x = p["u"] + p["t"] * z
    if k in ("C0", "C1") or (
        k.startswith("C6")
        and np.all(np.array(v["slope"]) == 1)
        and not np.any(v["intercept"])
    ):
        close(x, d)
        x = d
    need(np.isfinite(x).all(), "nonfinite")
    return x, z


def tails(x):
    return np.quantile(x.reshape(len(x), -1), 0.99, axis=1, method="higher"), x.max(
        -1
    ).mean(-1)


def threshold(x):
    return [float(u.max()) for u in tails(x)]


def risk(x, t):
    return x > t[0], tails(x)[1] > t[1]


def flips(a, b, x, y):
    gap = a - b
    diff = x - y
    valid = gap != 0
    flip = ((gap > 0) & (diff < 0)) | ((gap < 0) & (diff > 0))
    new = valid & (diff == 0)
    slack = abs(gap) - abs(x - a) - abs(y - b)
    bad = (flip | new) & (slack > 0)
    need(not np.any(bad & (slack > 1e-12)), "order bound")
    return valid, flip, new, slack > 0, bad


def rank(d, x, pairs, t):
    def gather(z):
        return tuple(
            np.take_along_axis(z[:, idx, :], pairs[:, :, :, i], axis=-1)
            for i, idx in enumerate((LEFT, RIGHT))
        )

    a, b = gather(d)
    u, v = gather(x)
    valid, flip, new, safe, bad = flips(a, b, u, v)
    margin = abs(a - b) / t
    output = []
    for j in range(len(d)):
        row = dict(
            raw_ties=int((~valid[j]).sum()),
            sufficient=int(safe[j].sum()),
            violations=int(bad[j].sum()),
        )
        for label, use in zip(
            ["all", "low", "middle", "high"],
            [
                valid,
                valid & (margin <= 0.5),
                valid & (margin > 0.5) & (margin <= 1),
                valid & (margin > 1),
            ],
            strict=True,
        ):
            n = int(use[j].sum())
            f = int((flip[j] & use[j]).sum())
            e = int((new[j] & use[j]).sum())
            row.update(
                {
                    label + "_n": n,
                    label + "_flip": f,
                    label + "_new_ties": e,
                    label + "_rate": f / n if n else None,
                    label + "_combined": (f + e) / n if n else None,
                }
            )
        output.append(row)
    return output


def imbalance(m, t):
    return np.mean(abs(m - np.median(m, axis=-1, keepdims=True)), axis=-1) / t


def ratio(a, b):
    return np.divide(a - b, a, out=np.full_like(a, np.nan), where=a != 0)


def summarize(cat, matrix, w, t, guard):
    parts = []
    for start in range(0, len(w), 500):
        guard.check()
        data = {}
        for k, (means, values) in matrix.items():
            weights = w[start : start + 500].astype(float) / means.shape[0]
            data[k + "_V"] = imbalance(weights @ means, t)
            for j, a in zip(
                ["flip", "patch", "object"], (weights @ values).T, strict=True
            ):
                data[k + "_" + j] = a
        for key, base, suffix in [("H1", "C0", "V"), ("H2", "C2", "flip")]:
            a = data[base + "_" + suffix]
            b = data["C6_" + suffix]
            data[key] = ratio(a, b)
            data[key + "_absolute"] = a - b
        for k in ["C0", "C2"]:
            for metric in ["patch", "object"]:
                data[metric + "_vs_" + k] = (
                    data["C6_" + metric] - data[k + "_" + metric]
                )
        parts.append(data)
        guard.check()
    return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}


def interval(x):
    ok = np.isfinite(x[1:])
    row = dict(point=float(x[0]) if np.isfinite(x[0]) else None, valid=int(ok.sum()))
    if ok.all() and row["point"] is not None:
        row.update(
            zip(
                ["lo975", "lo95", "hi95", "hi975"],
                np.quantile(x[1:], [0.0125, 0.025, 0.975, 0.9875]),
                strict=True,
            )
        )
    return row


def decision(samples, params, folder, guard):
    allrows = []
    overall = {}
    for k in next(iter(samples.values())):
        guard.check()
        a = np.stack([d[k] for d in samples.values()])
        for c, x in zip(samples, a, strict=True):
            allrows.append(dict(category=c, metric=k, **interval(x)))
        row = interval(a.mean(0))
        row["positive"] = int((a[:, 0] > 0).sum())
        overall[k] = row
        allrows.append(dict(category="macro", metric=k, **row))
        guard.check()
    table(R / "intervals.csv", allrows)
    gates = {}
    for k, goal in [("H1", 0.1), ("H2", 0.25)]:
        r = overall[k]
        gates[k] = (
            bool(r["point"] >= goal and r["positive"] >= 7 and r["lo975"] > 0)
            if "lo975" in r
            else None
        )
    for key, goal in [("patch_vs_C0", 0.01), ("object_vs_C0", 0.05)]:
        gates[key] = bool(overall[key]["hi95"] <= goal)
    outcome = "GO_CALIBRATION_MECHANISM"
    if None in gates.values():
        outcome = "INCONCLUSIVE"
    elif any(p["full_floor"] or p["loo_floor"] for p in params.values()) or not any(
        any(p["lambdas"]) for p in params.values()
    ):
        outcome = "REVISE"
    elif not all(gates.values()):
        outcome = "STOP_CALIBRATION_SHRINKAGE"
    save(R / "decision.json", dict(outcome=outcome, gates=gates, macro=overall))
    np.savez(
        folder / "draws.npz",
        **{c + "_" + k: v for c, a in samples.items() for k, v in a.items()},
    )


def evaluate(c, ids, d, p, thresholds, folder, guard):
    pairs = np.load(OUT / "audit" / (c + "-pairs.npy"))
    w = np.load(OUT / "audit" / (c + "-weights.npy"))
    w = np.vstack([np.ones(len(d), dtype=np.uint8), w])
    matrix = {}
    views = []
    objects = []
    stored = []
    base, baseobj = risk(d, thresholds["C0"])
    for k in METHODS:
        x, z = transform(d, p, k)
        stored.append(x)
        over, obj = risk(x, thresholds[k])
        means = x.mean(2)
        peaks = x.max(2)
        tail, score = tails(x)
        p99 = np.quantile(x, 0.99, axis=2, method="higher")
        ranks = rank(d, x, pairs, p["t"])
        for i, row in enumerate(ranks):
            row["within_duplicate_values"] = int(
                (np.diff(np.sort(x[i]), axis=-1) == 0).sum()
            )
            row["delta_mean_abs"] = float(abs(d[i] - x[i]).mean())
        for i, key in enumerate(ids):
            objects.append(
                dict(
                    category=c,
                    method=k,
                    id=key,
                    mean=float(x[i].mean()),
                    centered_V=imbalance(means[i], p["t"]),
                    p99=tail[i],
                    score=score[i],
                    z_score=tails(z[i : i + 1])[1][0],
                    overpatch=over[i].mean(),
                    overobject=int(obj[i]),
                    newpatch=int((over[i] & ~base[i]).sum()),
                    removedpatch=int((~over[i] & base[i]).sum()),
                    newobject=int(obj[i] and not baseobj[i]),
                    removedobject=int(not obj[i] and baseobj[i]),
                    **ranks[i],
                )
            )
        for j in range(12):
            views.append(
                dict(
                    category=c,
                    method=k,
                    angle=j * 30,
                    mean=means[:, j].mean(),
                    mean_peak=peaks[:, j].mean(),
                    max_peak=peaks[:, j].max(),
                    mean_p99=p99[:, j].mean(),
                    max_p99=p99[:, j].max(),
                    patch_rate=over[:, j].mean(),
                    view_rate=over[:, j].any(1).mean(),
                )
            )
        matrix[k] = (
            means,
            np.column_stack(
                [
                    [
                        r["all_rate"] if r["all_rate"] is not None else np.nan
                        for r in ranks
                    ],
                    over.mean((1, 2)),
                    obj,
                ]
            ),
        )
        order = np.argsort(d, axis=-1, kind="stable")
        ordered = np.take_along_axis(x, order, -1)
        need(np.all(np.diff(ordered, axis=2) >= 0), "within-view reversal")
    np.savez_compressed(
        folder / (c + ".npz"),
        maps=np.stack(stored).reshape(len(METHODS), len(d), 12, 16, 16),
        peaks=np.stack(stored).max(-1),
        view_p99=np.quantile(np.stack(stored), 0.99, axis=-1, method="higher"),
    )
    return summarize(c, matrix, w, p["t"], guard), objects, views


def execute(stage, folds, folder, guard):
    fit_stage = stage == "fit"
    dev = stage == "development"
    params = {} if fit_stage else read(R / "fit.json")
    thresholds = read(R / "calibration.json") if dev else {}
    oldfit = read(A / "fit.json")["classes"]
    oldcal = None if fit_stage else read(A / "calibration.json")["classes"]
    history = rows(A / (stage + "-objects.csv"))
    samples = {}
    objects = []
    views = []
    checks = []
    details = []
    for c, roles in sorted(folds.items()):
        guard.check()
        ids = roles[stage]
        name = f"{stage}-{c}-maps.npz"
        need(sha(A / name) == read(S / "external-hashes.json")[name]["sha256"], name)
        with np.load(A / name) as f:
            d = f["raw"][:, :, 2]
            oldz = f["standardized"][:, :, 2]
            need(
                np.isfinite(d).all() and np.isfinite(oldz).all() and d.min() >= 0,
                "distance",
            )
            check = dict(
                category=c,
                n=len(ids),
                raw_min=d.min(),
                raw_max=d.max(),
                lamp_status="MISSING",
            )
            if "diagnostics" in f:
                lamp = f["diagnostics"][:, :, :, 28:38]
                need(np.isfinite(lamp).all() and lamp.min() >= 0, "lamp")
                edge = np.ones((16, 16), bool)
                edge[1:-1, 1:-1] = False
                check.update(
                    lamp_status="PASS",
                    lamp_error=close(lamp.mean(-1), d, 2e-6),
                    lamp_min=lamp.min(),
                    lamp_max=lamp.max(),
                    edge_mean=lamp[:, :, edge.ravel()].mean(),
                    interior_mean=lamp[:, :, ~edge.ravel()].mean(),
                )
        if fit_stage:
            params[c] = fit(d.mean(-1))
        p = params[c]
        check["fit_error"] = max(
            close(p[k], [r[orig][2] for r in oldfit[c]])
            for k, orig in [("mu", "median"), ("mad", "raw_mad"), ("s", "mad")]
        )
        expected = [v for v in history if v["category"] == c]
        need([v["object_sha256"] for v in expected] == ids, "object order")
        c2, z = transform(d, p, "C2")
        check.update(
            z_error=close(z, oldz),
            object_error=close(
                tails(z)[1], [float(v["T2_normal_object_score"]) for v in expected]
            ),
            raw_error=close(d.mean((1, 2)), [float(v["T2"]) for v in expected]),
        )
        if not fit_stage:
            if not dev:
                thresholds[c] = {}
                for k in METHODS:
                    x, zz = transform(d, p, k)
                    q, o = tails(x)
                    thresholds[c][k] = threshold(x)
                    for i, key in enumerate(ids):
                        details.append(
                            dict(
                                category=c,
                                id=key,
                                method=k,
                                p99=q[i],
                                score=o[i],
                                patch_exceed=float((x[i] > q.max()).mean()),
                                object_exceed=int(o[i] > o.max()),
                            )
                        )
            t = thresholds[c]
            old = [oldcal[c][k][2] for k in ("patch", "object")]
            if not dev:
                check["historical_threshold_error"] = close(threshold(z), old)
            check["mapped_error"] = close(t["C2"], p["u"] + p["t"] * np.array(old))
            a, b = risk(z, old)
            need(
                all(
                    np.array_equal(i, j)
                    for i, j in zip((a, b), risk(c2, t["C2"]), strict=True)
                ),
                "C2 decisions",
            )
            need(t["C0"] == t["C1"], "shared decision")
            if dev:
                close(a.mean((1, 2)), [float(v["T2_overpatch"]) for v in expected])
                close(b.astype(int), [int(v["T2_overobject"]) for v in expected])
                samples[c], obj, view = evaluate(c, ids, d, p, t, folder, guard)
                objects.extend(obj)
                views.extend(view)
        checks.append(check)
        guard.check()
    table(R / (stage + "-checks.csv"), checks)
    if fit_stage:
        save(R / "fit.json", params)
        table(
            R / "shrinkage.csv",
            [
                dict(
                    category=c,
                    full_floor=p["full_floor"],
                    loo_floor=p["loo_floor"],
                    lambda_mu=p["lambdas"][0],
                    lambda_s=p["lambdas"][1],
                    V_mu=p["V"][0],
                    V_s=p["V"][1],
                    Q_mu=p["Q"][0],
                    Q_s=p["Q"][1],
                    raw_equal=int(not any(p["lambdas"])),
                    half_equal=int(p["lambdas"] == [0.5, 0.5]),
                )
                for c, p in params.items()
            ],
        )
    elif dev:
        table(R / "objects.csv", objects)
        table(R / "views.csv", views)
        decision(samples, params, folder, guard)
    else:
        save(R / "calibration.json", thresholds)
        table(R / "calibration-objects.csv", details)


def main(stage):
    need(__debug__, "optimized execution prohibited")
    sys.addaudithook(
        lambda event, args: need(
            event not in ("socket.connect", "socket.getaddrinfo"), "offline"
        )
    )
    guard = Budget()
    need(stage in PHASES, "unknown role")
    head = git("rev-parse", "HEAD").decode().strip()
    need(not git("status", "--porcelain"), "unclean checkout")
    cfg = read(R / "frozen.json")
    for path, meta in cfg["bindings"].items():
        b = git("show", cfg["parent"] + ":" + path)
        need(
            len(b) == meta["bytes"]
            and h(b) == meta["sha256"]
            and clean(Path(path)) == b.replace(b"\r\n", b"\n"),
            path,
        )
    need(
        git("rev-parse", "HEAD:results/ap_diagnosis")
        == git("rev-parse", cfg["parent"] + ":results/ap_diagnosis"),
        "009A",
    )
    for prev in PHASES[: PHASES.index(stage)]:
        seal = read(R / (prev + "-seal.json"))
        for path, digest in seal["tracked"].items():
            need(h(clean(Path(path))) == digest, path)
        for path, digest in seal["external"].items():
            need(sha(OUT / prev / path) == digest, path)
    folder = OUT / stage
    folder.mkdir(parents=True)
    guard.check()
    folds = read(FOLDS)["folds"]
    need(len(folds) == 10, "class count")
    if stage == "audit":
        audit(folds, folder, guard)
    else:
        execute(stage, folds, folder, guard)
    guard.check()
    files = [
        Path("instructions/TASK-009B.md"),
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("tests/attribution/test_score_calibration.py"),
        *R.glob("*.*"),
    ]
    tracked = {p.as_posix(): h(clean(p)) for p in files}
    external = {p.name: sha(p) for p in folder.iterdir()}
    guard.check()
    save(
        R / (stage + "-seal.json"),
        dict(
            stage=stage,
            execution_commit=head,
            tracked=tracked,
            external=external,
            resources=guard.report(),
        ),
    )
    guard.check()
    print(stage, head, guard.report())


if __name__ == "__main__":
    main(sys.argv[1])
