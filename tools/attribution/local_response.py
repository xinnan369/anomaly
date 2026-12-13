"""Frozen TASK-010A normal phases and conditional score generation."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np

if os.name == "nt":
    from tools.attribution import raw_t2 as old
    from tools.attribution.raw_t2 import git


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def records(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save(p, x):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(x, f, indent=2, allow_nan=False)
        f.write("\n")


R = Path("results/local_response")
ROOT = Path("E:/date" if os.name == "nt" else "/mnt/e/date")
OUT = ROOT / "task-010a"
BANK = ROOT / "task-008c3-st-nrc"
ST = Path("results/st_nrc_real_defect")
CFG = read(R / "frozen.json")
METHODS = CFG["methods"]
PHASES = ("fit", "calibration", "development", "score", "statistics")
EDGE = np.ones((16, 16), bool)
EDGE[1:-1, 1:-1] = False
EDGE = EDGE.ravel()
FOLDS = read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
CATS = sorted(FOLDS)


def table(name, rows):
    if not rows:
        return
    with (R / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


class Guard:
    def __init__(self, phase):
        self.start = time.monotonic()
        self.calls = 0
        self.peak = 0
        self.low = 2**60
        self.limit = 1800 if phase in PHASES[:3] else 14400
        self.folder = OUT / ("calibration-2" if phase == "calibration" else phase)
        self.folder.mkdir(parents=True)
        self.prior = size(OUT)
        if os.name == "nt":
            import psutil

            self.proc = psutil.Process()

    def check(self, full=False):
        self.calls += 1
        if os.name == "nt":
            peak = self.proc.memory_info().peak_wset
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        self.peak = max(self.peak, peak)
        self.low = min(self.low, shutil.disk_usage(OUT).free)
        # Current stage writes flat files, repository tables only between classes.
        if full or not hasattr(self, "repo"):
            self.repo = size(R)
            self.used = self.prior + self.repo + size(self.folder)
        self.seconds = time.monotonic() - self.start
        require(
            self.peak < 8 * 2**30
            and self.low >= 10 * 2**30
            and self.used < 20 * 2**30
            and self.seconds < self.limit,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        return dict(
            seconds=self.seconds,
            peak_bytes=self.peak,
            free_min=self.low,
            output_bytes=self.used,
            checks=self.calls,
            system_peak=None,
        )


def neighbors(p):
    y, x = divmod(p, 16)
    return [
        16 * i + j
        for i in range(max(y - 1, 0), min(y + 2, 16))
        for j in range(max(x - 1, 0), min(x + 2, 16))
        if (i, j) != (y, x)
    ]


SETS = [
    np.array([neighbors(i) for i in range(256) if len(neighbors(i)) == k])
    for k in (3, 5, 8)
]
DEST = [np.array([i for i in range(256) if len(neighbors(i)) == k]) for k in (3, 5, 8)]


def ring(x):
    # (..., patch, lamp)
    y = np.empty_like(x)
    for dst, idx in zip(DEST, SETS, strict=True):
        y[..., dst, :] = np.median(x[..., idx, :], axis=-2)
    return y


def slopes(x, y):
    den = (x * x).sum((0, 1, 2))
    num = (x * y).sum((0, 1, 2))
    raw = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
    return den, raw, np.clip(raw, 0, 1)


def estimate(x, ids, c):
    require(ids == FOLDS[c]["fit"] and len(ids) == len(x) == 18, "fit isolation")
    r = ring(x)
    u = np.median(r, 0)
    m = np.median(x, 0)
    excess = np.maximum(0, r - u)
    target = x - m
    den, raw, beta = slopes(excess, target)
    return dict(u=u, m=m, beta=beta, den=den, raw=raw)


def protect(d, amount):
    return np.maximum(0, d - np.minimum(d / 2, amount))


def score(x, z, p):
    # Ten lamp distances followed by the independent stored raw score.
    d = x[..., -1]
    r = ring(x)
    a = np.maximum(r - p["u"], 0)
    b = p["beta"]
    lamp = x[..., :10]
    fixed = np.minimum(lamp / 2, a[..., :10]).mean(-1)
    learned = np.minimum(lamp / 2, (a * b)[..., :10]).mean(-1)
    out = np.stack(
        [
            d,
            protect(d, r[..., -1]),
            protect(d, fixed),
            protect(d, a[..., -1] * b[-1]),
            protect(d, learned),
            z,
        ]
    )
    require(
        np.isfinite(out).all() and (out[:5] >= d / 2).all() and (out[:5] <= d).all(),
        "bound",
    )
    return out


def ordered(m):
    peaks = m.max(-1)
    v = np.zeros(len(m))
    for j in range(12):
        v += peaks[:, j]
    return v / 12


def describe(v):
    return dict(
        mean=float(v.mean()), p95=float(np.quantile(v, 0.95)), maximum=float(v.max())
    )


def deduction(d, s):
    frac = np.divide(d - s, d, out=np.zeros_like(d), where=d > 0)
    return dict(
        zero=float((s == d).mean()),
        cap=float(((s == d / 2) & (d > 0)).mean()),
        **describe(frac),
    )


def interval(v):
    require(v.shape == (10001,) and np.isfinite(v).all(), "draw count")
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return dict(point=v[0], low=lo, high=hi, valid=10000)


def stream(seed, c):
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(10)[CATS.index(c)])


def candidate_cut(c, key, v, s, ids):
    # The historical helper selects its new-threshold path by the literal R0.
    require(key in METHODS[1:5], "candidate")
    rec = old.cut(c, "R0", v, s, ids, None)
    return dict(rec, method=key, source="normal_calibration")


def normal(role, g):
    fits = []
    audits = []
    objs = []
    dist = []
    params = {}
    stats = {}
    errors = []
    history = records(old.S / (role + "-objects.csv"))
    inherited = read(old.R / "thresholds.json")
    if role == "development":
        params = read(R / "thresholds.json")
    for c in CATS:
        g.check(True)
        ids = FOLDS[c][role]
        n = len(ids)
        require(
            len(set(sum(FOLDS[c].values(), []))) == sum(map(len, FOLDS[c].values())),
            "overlap",
        )
        d, z, a, b, _, info = old.check_scores(role, c, ids, history)
        src, meta = old.verify_archive(role, c, ids)
        ref = next(r for r in read(old.R / "assets.json") if r["name"] == src.name)
        require(
            all(ref[k] == meta[k] for k in ("sha256", "size", "ids_sha", "shapes")),
            "binding",
        )
        with np.load(src) as f:
            for k, v in meta["shapes"].items():
                require(list(f[k].shape) == v and f[k].dtype == np.float64, k)
            lamp = f["diagnostics"][..., 28:38]
        x = np.concatenate([lamp, d[..., None]], -1)
        path = OUT / "fit" / (c + ".npz")
        if role == "fit":
            p = estimate(x, ids, c)
            np.savez(path, **p)
            for j in range(11):
                fits.append(
                    dict(
                        category=c,
                        channel=j if j < 10 else "fused",
                        den=p["den"][j],
                        unclipped=p["raw"][j],
                        beta=p["beta"][j],
                        u_mean=p["u"][..., j].mean(),
                        m_mean=p["m"][..., j].mean(),
                        zero_share=(p["beta"][:10] == 0).mean(),
                        upper_share=(p["beta"][:10] == 1).mean(),
                    )
                )
        else:
            with np.load(path) as f:
                p = dict(f)
        maps = []
        for j in range(12):
            g.check()
            maps.append(score(x[:, j], z[:, j], dict(u=p["u"][j], beta=p["beta"])))
            g.check()
        maps = np.stack(maps, 2)
        scores = np.stack([ordered(v) for v in maps])
        info.update(
            category=c,
            sha256=sha(src),
            size=src.stat().st_size,
            ids_sha=meta["ids_sha"],
            order_error=float(abs(scores[0] - a).max()),
        )
        scores[0] = a
        scores[5] = b
        audits.append(info)
        excess = np.maximum(ring(x) - p["u"], 0)
        y = x - p["m"]
        for j in range(11):
            errors.append(
                dict(
                    category=c,
                    channel=j if j < 10 else "fused",
                    mse=float(
                        np.mean((y[..., j] - excess[..., j] * p["beta"][j]) ** 2)
                    ),
                    fixed_mse=float(np.mean((y[..., j] - excess[..., j]) ** 2)),
                )
            )
        for k, key in enumerate(METHODS):
            for mask, zone in [
                (EDGE, "edge"),
                (~EDGE, "inside"),
                (np.ones(256, bool), "all"),
            ]:
                v = maps[k][..., mask]
                desc = describe(v)
                dist.append(
                    dict(
                        category=c,
                        method=key,
                        zone=zone,
                        **{"score_" + j: q for j, q in desc.items()},
                        **(deduction(d[..., mask], v) if k != 5 else {}),
                    )
                )
        if role == "fit":
            g.check(True)
            continue
        if role == "calibration":
            params[c] = {}
        baseline = [
            r for r in records(old.R / (role + "-objects.csv")) if r["category"] == c
        ]
        require([r["identity"] for r in baseline] == ids, "baseline order")
        measures = []
        for k, key in enumerate(METHODS):
            v = maps[k]
            q = old.p99(v)
            s = scores[k]
            if role == "calibration":
                params[c][key] = (
                    inherited[c][int(k == 5)]
                    if k in (0, 5)
                    else candidate_cut(c, key, v, s, ids)
                )
            rec = params[c][key]
            t = [rec["patch"], rec["object"]]
            if role == "calibration":
                require(t == [q.max(), s.max()], "cal threshold")
            over, obj = old.flags(v, s, t)
            if k in (0, 5):
                tag = "R" + str(int(k == 5))
                for j, r in enumerate(baseline):
                    require(
                        float(r[tag + "_score"]) == s[j]
                        and float(r[tag + "_p99"]) == q[j]
                        and int(r[tag + "_count"]) == over[j].sum()
                        and int(r[tag + "_object"]) == obj[j],
                        "strict regression",
                    )
            if k == 0:
                base = over
                baseobj = obj
            measures.append(np.column_stack([over.mean((1, 2)), obj]))
            for j, ident in enumerate(ids):
                new, cleared = old.changes(over[j], base[j])
                objs.append(
                    dict(
                        category=c,
                        method=key,
                        identity=ident,
                        score=s[j],
                        p99=q[j],
                        patch_rate=over[j].mean(),
                        object_over=int(obj[j]),
                        patch_count=int(over[j].sum()),
                        edge=over[j, :, EDGE].mean(),
                        inside=over[j, :, ~EDGE].mean(),
                        new_patch=new,
                        cleared_patch=cleared,
                        new_object=int(obj[j] and not baseobj[j]),
                        cleared_object=int(not obj[j] and baseobj[j]),
                        **(deduction(d[j], v[j]) if k != 5 else {}),
                    )
                )
        if role == "development":
            w = (
                stream(420101, c)
                .multinomial(n, np.full(n, 1 / n), size=10000)
                .astype(np.int16)
            )
            np.save(g.folder / (c + "-weights.npy"), w)
            values = np.stack(measures, 1).reshape(n, 12)
            chunks = [values.mean(0, keepdims=True)]
            for j in range(0, len(w), 500):
                g.check()
                chunks.append(w[j : j + 500] @ values / n)
                g.check()
            stats[c] = np.vstack(chunks).reshape(-1, 6, 2)
        g.check(True)
    table(role + "-audit", audits)
    table(role + "-distribution", dist)
    table(role + "-mse", errors)
    table(role + "-objects", objs)
    if role == "fit":
        table("coefficients", fits)
        zero = sum(
            all(
                r["beta"] == 0
                for r in fits
                if r["category"] == c and r["channel"] != "fused"
            )
            for c in CATS
        )
        save(R / "structure.json", dict(zero=zero, proceed=zero < 4))
    elif role == "calibration":
        save(R / "thresholds.json", params)
    else:
        stats["macro"] = np.mean(list(stats.values()), axis=0)
        result = []
        gates = {}
        for c, v in stats.items():
            g.check()
            for k, key in enumerate(METHODS):
                for j, name in enumerate(["patch", "object"]):
                    ci = interval(v[:, k, j] - v[:, 0, j])
                    result.append(
                        dict(category=c, method=key, metric=name, rate=v[0, k, j], **ci)
                    )
                    if c == "macro" and k == 4:
                        gates[name] = bool(ci["high"] <= [0.01, 0.05][j])
            g.check()
        table("normal-risk", result)
        save(R / "gate.json", dict(gates=gates, proceed=all(gates.values())))


def test_scores(g):
    manifest = read(ST / "external-hashes.json")
    previous = read(Path("results/ap_diagnosis/tables/assets.json"))
    checks = []
    for c in CATS:
        g.check(True)

        def bound(key):
            path = BANK / key
            ref = manifest[key]
            require(
                sha(path)
                == ref["sha256"]
                == previous[c]["assets"]["/mnt/e/date/task-008c3-st-nrc/" + key]
                and path.stat().st_size == ref["size"],
                key,
            )
            return path

        with np.load(bound(c + "-targets.npz")) as targets:
            ids = targets["objects"].tolist()
        require(
            len(set(ids)) == len(ids) == previous[c]["objects"]
            and set(ids).isdisjoint(sum(FOLDS[c].values(), [])),
            "test identities",
        )
        n = len(ids)
        raw = np.empty((n, 12, 15, 256))
        z = np.empty((n, 12, 13, 256))
        with np.load(OUT / "fit" / (c + ".npz")) as f:
            p = dict(f)
        maps = []
        for j in range(12):
            g.check()
            key = f"scores/{c}/view-{j:02d}"
            rec = read(bound(key + ".json"))
            require(
                rec["objects"] == ids
                and rec["category"] == c
                and rec["view"] == j
                and rec["sha256"] == manifest[key + ".npz"]["sha256"],
                "view binding",
            )
            with np.load(bound(key + ".npz")) as f:
                for name, shape in [
                    ("raw", (n, 15, 256)),
                    ("calibrated", (n, 13, 256)),
                    ("diagnostics", (n, 256, 38)),
                ]:
                    require(
                        f[name].shape == shape and f[name].dtype == np.float64, "header"
                    )
                raw[:, j] = f["raw"]
                z[:, j] = f["calibrated"]
                lamp = f["diagnostics"][..., 28:38]
            d = raw[:, j, 2]
            err = abs(lamp.mean(-1) - d).max()
            require(
                err <= 2e-6
                and lamp.min() >= 0
                and d.min() >= 0
                and np.isfinite(lamp).all(),
                "distances",
            )
            maps.append(
                score(
                    np.concatenate([lamp, d[..., None]], -1),
                    z[:, j, 2],
                    dict(u=p["u"][j], beta=p["beta"]),
                )
            )
            checks.append(
                dict(
                    category=c,
                    view=j,
                    error=err,
                    sha=rec["sha256"],
                    receipt=manifest[key + ".json"]["sha256"],
                    size=manifest[key + ".npz"]["size"],
                    target=manifest[c + "-targets.npz"]["sha256"],
                )
            )
            g.check()
        maps = np.stack(maps, 2)
        scores = np.stack([ordered(v) for v in maps])
        scores[0] = old.native(raw)
        scores[5] = old.native(z)
        np.savez(g.folder / (c + ".npz"), scores=scores, maps=maps, ids=np.asarray(ids))
        g.check(True)
    table("test-inputs", checks)


def main(phase):
    sys.addaudithook(
        lambda event, args: require(
            event not in ("socket.connect", "socket.getaddrinfo"), "offline"
        )
    )
    require(__debug__ and phase in PHASES, "phase")
    if os.name == "nt":
        require(not git("status", "--porcelain"), "dirty")
        head = git("rev-parse", "HEAD")
        for name, oid in CFG["bindings"].items():
            require(git("rev-parse", "HEAD:" + name) == oid, name)
    else:
        head = sys.argv[2]
        require(phase == "statistics" and len(head) == 40, "WSL launch")
    for prior in PHASES[: PHASES.index(phase)]:
        seal = read(R / (prior + "-seal.json"))
        for name, digest in seal["tracked"].items():
            if prior == "fit" and name == "tools/attribution/local_response.py":
                change = read(R / "calibration-repair.json")
                require(digest == change["before"], "fit implementation")
                digest = change["after"]
            require(text_sha(Path(name)) == digest, name)
        for name, digest in seal["external"].items():
            require(sha(OUT / prior / name) == digest, name)
        if prior == "fit":
            require(read(R / "structure.json")["proceed"], "STOP_STRUCTURAL_GATE")
        if prior == "development":
            require(read(R / "gate.json")["proceed"], "STOP_NORMAL_RISK")
    g = Guard(phase)
    try:
        g.check(True)
        if phase in PHASES[:3]:
            normal(phase, g)
        elif phase == "score":
            test_scores(g)
        else:
            from tools.attribution.local_statistics import evaluate

            evaluate(g)
        g.check(True)
        paths = [
            Path("instructions/TASK-010A.md"),
            *Path("tools/attribution").glob("local_*.py"),
            Path("tests/attribution/test_local_response.py"),
            *R.glob("*.*"),
        ]
        receipt = dict(
            commit=head,
            python=sys.version.split()[0],
            numpy=np.__version__,
            tracked={p.as_posix(): text_sha(p) for p in paths},
            external={p.name: sha(p) for p in g.folder.iterdir()},
        )
        g.check(True)
        save(R / (phase + "-seal.json"), dict(**receipt, resources=g.report()))
        g.check(True)
        print(phase, g.report())
    except Exception as exc:
        save(g.folder / "failure.json", dict(error=str(exc), phase=phase, head=head))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
