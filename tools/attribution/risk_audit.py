"""TASK-011A. Read only normal role tables. Never export counterfactual thresholds."""

import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import psutil

R = Path("results/risk_identifiability")
DIRS = [
    Path("results") / p for p in ("raw_t2_baseline", "local_response", "layer_matching")
]
PAIRS = [("R0", "R1"), ("L4", "L0"), ("Mavg", "M8")]
ROLES = ("calibration", "development")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, x):
    with (R / name).open("x", encoding="utf8") as f:
        json.dump(x, f, indent=2, default=lambda v: v.item(), allow_nan=False)
        f.write("\n")


def table(name, data):
    with (R / (name + ".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Guard:
    def __init__(self):
        self.t = time.monotonic()
        self.calls = 0
        self.free = 2**62
        self.check()

    def check(self):
        self.calls += 1
        self.sec = time.monotonic() - self.t
        self.free = min(self.free, shutil.disk_usage(R).free)
        self.size = sum(p.stat().st_size for p in R.iterdir())
        self.peak = psutil.Process().memory_info().peak_wset
        check(
            self.sec < 1800
            and self.free >= 5 * 2**30
            and self.size < 2 * 2**30
            and self.peak < 8 * 2**30,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        self.check()
        return dict(
            seconds=self.sec,
            calls=self.calls,
            minimum_free=self.free,
            peak=self.peak,
            size=self.size,
        )


def four(a, b):
    return dict(
        both=int(sum(a & b)),
        neither=int(sum(~a & ~b)),
        added=int(sum(a & ~b)),
        cleared=int(sum(~a & b)),
    )


def macro(xs):
    check(len(xs) == 10, "missing category")
    return np.mean(xs, axis=0)


def ci(a):
    return np.quantile(a, [0.025, 0.975])


def flags(scores, cal):
    check(len(cal) > 0, "no calibration")
    return scores > max(cal)


def deletion(cal, d, i):
    left = np.delete(cal, i)
    return (max(cal) - max(left)) / max(cal), flags(d, left)


def cdf(n, k, p):
    return sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))


def upper(n, k, alpha):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if cdf(n, k, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def weight(j, i, n):
    if j == 0:
        rng = np.random.default_rng(
            np.random.SeedSequence(42092).spawn(2)[1].spawn(10)[i]
        )
        return (
            (rng.integers(n, size=(10000, n))[:, :, None] == np.arange(n))
            .sum(1)
            .astype(np.uint8)
        )
    rng = np.random.default_rng(
        np.random.SeedSequence([42092, 420101, 420104][j]).spawn(10)[i]
    )
    return rng.multinomial(n, [1 / n] * n, 10000).astype(
        np.int16 if j == 1 else np.uint8
    )


def digest(w):
    f = io.BytesIO()
    np.save(f, w)
    return sha(f.getvalue())


def inputs(g):
    config = read(R / "frozen.json")
    assets = {}
    for key, h in config["sha"].items():
        p = Path(key)
        b = p.read_bytes()
        check(sha(b) == h, key)
        assets[key] = dict(bytes=len(b), sha256=h)
    folds = read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
    check(len(folds) == 10, "fold count")
    seen = set()
    for c, roles in folds.items():
        flat = sum([roles[k] for k in ("fit", *ROLES)], [])
        check(
            len(set(flat)) == len(flat)
            and seen.isdisjoint(flat)
            and [len(roles[k]) for k in ("fit", *ROLES)]
            == [18, 6, 5 if c == "Dice" else 6],
            "roles",
        )
        seen.update(flat)
    check(len(seen) == 299, "ledger")
    data = {}
    proof = []
    margins = []
    for j, root in enumerate(DIRS):
        cuts = read(root / "thresholds.json")
        for role in ROLES:
            g.check()
            seal = read(root / (role + "-seal.json"))
            path = root / (role + "-objects.csv")
            for p in [path] + (
                [root / "thresholds.json"]
                if role == "calibration"
                else [root / ["risk.csv", "normal-risk.csv", "intervals.csv"][j]]
            ):
                h = seal["outputs"][p.name] if j == 2 else seal["tracked"][p.as_posix()]
                check(sha(p.read_bytes().replace(b"\r\n", b"\n")) == h, str(p))
            tab = rows(path)
            for i, c in enumerate(sorted(folds)):
                ids = folds[c][role]
                n = len(ids)
                if role == "development":
                    h = digest(weight(j, i, n))
                    if j == 0:
                        old = next(
                            r["weights_sha"]
                            for r in rows(root / "development-checks.csv")
                            if r["category"] == c
                        )
                    else:
                        old = seal["external"][c + "-weights.npy"]
                    check(h == old, "weights " + c)
                    proof.append(
                        dict(source=root.name, category=c, weights_sha=h, draws=10000)
                    )
                for k in PAIRS[j]:
                    sub = [
                        v
                        for v in tab
                        if v["category"] == c and (not j or v["method"] == k)
                    ]
                    check(ids == [v["identity"] for v in sub], "order")

                    def col(key):
                        return np.array([float(v[key]) for v in sub])

                    a = cuts[c][int(k == "R1")] if not j else cuts[c][k]
                    score = col(k + "_score" if not j else "score")
                    obj = col([k + "_object", "object_over", "object"][j])
                    count = col(k + "_count" if not j else "patch_count")
                    rate = col([k + "_rate", "patch_rate", "patch"][j])
                    check(
                        np.array_equal(score > a["object"], obj)
                        and np.array_equal(count / 3072, rate)
                        and np.isfinite(score).all()
                        and (score > 0).all(),
                        "strict flags",
                    )
                    if role == "calibration":
                        check(
                            score.max() == a["object"]
                            and [ids[z] for z in np.flatnonzero(score == score.max())]
                            == a["object_sources"]
                            and set(a["p99_sources"]) <= set(ids)
                            and a["p99_sources"],
                            "sources",
                        )
                        if j != 2:
                            q = col(k + "_p99" if not j else "p99")
                            check(
                                max(q) == a["patch"]
                                and set(a["p99_sources"])
                                == {ids[z] for z in np.flatnonzero(q == max(q))},
                                "p99",
                            )
                    rec = (score, obj.astype(bool), rate, a["object"], a["patch"])
                    if k in ("M8", "L0"):
                        check(
                            all(
                                np.array_equal(x, y)
                                for x, y in zip(rec, data[c, role, "R0"])
                            ),
                            "common raw",
                        )
                    data[c, role, k] = rec
                    for z, ident in enumerate(ids):
                        margins.append(
                            dict(
                                category=c,
                                role=role,
                                method=k,
                                identity=ident,
                                ratio=score[z] / a["object"],
                                margin=score[z] - a["object"],
                                event=int(obj[z]),
                            )
                        )
    table("margins", margins)
    table("weights", proof)
    write("assets.json", assets)
    return folds, data


def paired(folds, data, g):
    counts = []
    sens = []
    changes = []
    intervals = []
    bounds = []
    for j, (a, b) in enumerate(PAIRS):
        name = a + "-" + b
        sign = -1 if j == 0 else 1
        src = rows(DIRS[j] / ["risk.csv", "normal-risk.csv", "intervals.csv"][j])
        estimates = []
        ranges = []
        u = []
        for i, c in enumerate(sorted(folds)):
            g.check()
            ids = folds[c]["calibration"]
            ac, bc = [data[c, "calibration", k][0] for k in (a, b)]
            (x, p, pa, *_), (y, q, pb, *_) = [data[c, "development", k] for k in (a, b)]
            n = len(x)
            f = four(p, q)
            z = p.astype(float) - q
            d = z.mean()
            shared = [
                ids[slot]
                for slot in range(6)
                if ac[slot] == max(ac) and bc[slot] == max(bc)
            ]
            counts.append(
                dict(
                    pair=name,
                    category=c,
                    n=n,
                    **f,
                    delta=d,
                    contribution=d / 10,
                    nonraw_minus_raw=d * sign,
                    shared_source="|".join(shared),
                )
            )
            ub = upper(n, f["added"], 0.005)
            u.append(ub)
            bounds.append(dict(pair=name, category=c, qplus_upper=ub))
            diffs = []
            for slot, ident in enumerate(ids):
                drop1, s = deletion(ac, x, slot)
                drop2, t = deletion(bc, y, slot)
                df = four(s, t)
                delta = (df["added"] - df["cleared"]) / n
                diffs.append(delta)
                changes.append(
                    dict(
                        pair=name,
                        category=c,
                        removed=ident,
                        drop_left=drop1,
                        drop_right=drop2,
                        gap_left=max(ac) - np.sort(ac)[-2],
                        gap_right=max(bc) - np.sort(bc)[-2],
                        flip_left=sum(s != p),
                        flip_right=sum(t != q),
                        **df,
                        added_change=df["added"] - f["added"],
                        cleared_change=df["cleared"] - f["cleared"],
                        delta=delta,
                        shift=delta - d,
                    )
                )
            ranges.append([d, np.mean(diffs), min(diffs), max(diffs)])
            w = weight(j, i, n).astype(float)
            r1, r2 = [
                np.random.default_rng(seed)
                for seed in np.random.SeedSequence(420111).spawn(10)[i].spawn(2)
            ]
            cal = r1.integers(6, size=(10000, 6))
            dev = r2.integers(n, size=(10000, n))
            joint = (
                (x[dev] > ac[cal].max(1)[:, None]).astype(float)
                - (y[dev] > bc[cal].max(1)[:, None])
            ).mean(1)
            estimates.append(
                np.vstack(
                    [
                        np.r_[d, w @ z / n],
                        np.r_[(pa - pb).mean(), w @ (pa - pb) / n],
                        np.r_[d, joint],
                    ]
                )
            )
            g.check()
        bounds.append(dict(pair=name, category="macro", qplus_upper=macro(u)))
        for c, v, e in zip(
            sorted(folds) + ["macro"],
            ranges + [macro(ranges)],
            estimates + [macro(estimates)],
            strict=True,
        ):
            sens.append(
                dict(
                    pair=name,
                    category=c,
                    original=v[0],
                    mean=v[1],
                    minimum=v[2],
                    maximum=v[3],
                )
            )
            for m, metric in enumerate(["object", "patch"]):
                row = next(
                    r
                    for r in src
                    if r["category"] == c
                    and r["metric"] == metric
                    and (j != 1 or r["method"] == a)
                )
                point = e[m, 0]
                lo, hi = ci(e[m, 1:])
                keys = [
                    ("point", "lower", "upper"),
                    ("point", "low", "high"),
                    ("delta", "lower", "upper"),
                ][j]
                err = max(abs(float(row[k]) - v) for k, v in zip(keys, [point, lo, hi]))
                check(
                    err < 1e-12 and int(row.get("valid", row.get("draws"))) == 10000,
                    "old interval " + name + c + metric,
                )
                joint = e[2, 1:]
                intervals.append(
                    dict(
                        pair=name,
                        category=c,
                        metric=metric,
                        delta=point,
                        nonraw_minus_raw=point * sign,
                        low=lo,
                        high=hi,
                        error=err,
                        joint_mean=joint.mean() if not m else None,
                        joint_low=ci(joint)[0] if not m else None,
                        joint_high=ci(joint)[1] if not m else None,
                    )
                )
    for label, arr in zip(
        ["paired", "leave_one", "ranges", "intervals", "bounds"],
        [counts, changes, sens, intervals, bounds],
    ):
        table(label, arr)
    return any(abs(row["shift"]) > 1e-12 for row in changes)


def sample(rng, n, p, q):
    a = rng.binomial(n, p)
    b = rng.binomial(
        n - a,
        np.divide(q, 1 - p, out=np.zeros_like(q, dtype=float), where=p < 1).clip(0, 1),
    )
    return a, b


def design(g):
    sizes = []
    out = []
    for alpha in (0.05, 0.025, 0.005):
        for target in (0.05, 0.02, 0.01):
            n = math.ceil(math.log(alpha) / math.log(1 - target))
            sizes.append(
                dict(alpha=alpha, target=target, n=n, upper=upper(n, 0, alpha))
            )
    table("sizes", sizes)
    streams = iter(np.random.SeedSequence(420112).spawn(36))
    for n in [6, 12, 20, 30, 50, 100]:
        for label, p, q in [
            ("zero", 0, 0),
            ("2_2", 0.02, 0.02),
            ("5_5", 0.05, 0.05),
            ("5_2", 0.05, 0.02),
            ("8_2", 0.08, 0.02),
            ("hot", 0.02, 0.02),
        ]:
            rng, boot = [np.random.default_rng(s) for s in next(streams).spawn(2)]
            u = np.full(10, p, float)
            v = np.full(10, q, float)
            if label == "hot":
                u[0], v[0] = 0.2, 0
            se = np.sqrt((u + v - (u - v) ** 2).sum() / n) / 10
            series = []
            passed = 0
            for _ in range(80):
                g.check()
                a, b = sample(
                    rng, n, np.broadcast_to(u, (25, 10)), np.broadcast_to(v, (25, 10))
                )
                series.extend((a - b).sum(1) / (10 * n))
                aa, bb = sample(
                    boot,
                    n,
                    np.broadcast_to(a[:, None, :] / n, (25, 1000, 10)),
                    np.broadcast_to(b[:, None, :] / n, (25, 1000, 10)),
                )
                passed += int(
                    np.sum(
                        np.quantile((aa - bb).sum(2) / (10 * n), 0.975, axis=1) <= 0.05
                    )
                )
                g.check()
            rate = passed / 2000
            z = 1.95996398454
            center = (rate + z * z / 4000) / (1 + z * z / 2000)
            width = (
                z
                * np.sqrt(rate * (1 - rate) / 2000 + z * z / 16000000)
                / (1 + z * z / 2000)
            )
            out.append(
                dict(
                    n=n,
                    scenario=label,
                    true_delta=(u - v).mean(),
                    discordance=(u + v).mean(),
                    se=se,
                    sd=np.std(series, ddof=1),
                    passes=passed,
                    probability=rate,
                    mcse=np.sqrt(rate * (1 - rate) / 2000),
                    wilson_low=max(0, center - width),
                    wilson_high=min(1, center + width),
                )
            )
    table("design", out)


def main():
    from tools.comprehensive.offline import enable_offline

    enable_offline()
    result = dict(
        python=sys.version,
        numpy=np.__version__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
    )
    for step in ["E0", "E1", "E2"]:
        g = Guard()
        try:
            if step == "E0":
                folds, data = inputs(g)
            elif step == "E1":
                sensitive = paired(folds, data, g)
            else:
                design(g)
            result[step] = g.report()
        except Exception as e:
            write(
                "failure.json",
                dict(stage=step, error=repr(e), status="BLOCKED", resources=vars(g)),
            )
            raise
    result.update(
        status="RISK_GATE_AUDITED",
        diagnosis="THRESHOLD_SENSITIVE" if sensitive else "INCONCLUSIVE",
        external_files=[],
        hashes={p.name: sha(p.read_bytes()) for p in R.glob("*.csv")},
    )
    write("receipt.json", result)


if __name__ == "__main__":
    main()
