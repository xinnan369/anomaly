"""TASK-009B2. Replay native reductions and evaluate only archived normal T2."""

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import psutil

R = Path("results/raw_t2_baseline")
B = Path("results/score_calibration")
S = Path("results/st_nrc_mechanism")
A = Path("E:/date/task-008c2-st-nrc-verified")
W = Path("E:/date/task-009b/audit")
OUT = Path("E:/date/task-009b2")
ROLES = ("fit", "calibration", "development")
FOLDS = Path("results/mechanism_audit/frozen-splits.json")
LEDGER = Path("results/generalization_audit/object-history.csv")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def records(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(p, x):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(x, f, allow_nan=False, indent=2)
        f.write("\n")


def table(name, rows):
    with (R / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


class Guard:
    def __init__(self):
        self.start = time.monotonic()
        self.calls = 0
        self.low = 2**60
        self.peak = 0

    def check(self):
        self.calls += 1
        self.peak = max(self.peak, psutil.Process().memory_info().peak_wset)
        self.low = min(self.low, shutil.disk_usage(OUT).free)
        self.size = sum(
            p.stat().st_size for d in (R, OUT) for p in d.rglob("*") if p.is_file()
        )
        self.seconds = time.monotonic() - self.start
        require(
            self.seconds < 1800
            and self.peak < 8 * 2**30
            and self.low >= 5 * 2**30
            and self.size < 2 * 2**30,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        return dict(
            seconds=self.seconds,
            checks=self.calls,
            peak_process_bytes=self.peak,
            free_min=self.low,
            output_bytes=self.size,
            system_peak=None,
        )


def verify_archive(role, c, ids):
    name = f"{role}-{c}-maps.npz"
    p = A / name
    meta = next(r for r in read(B / "assets.json") if r["name"] == name)
    old = read(S / "external-hashes.json")[name]
    require(
        sha(p) == meta["sha256"] == old["sha256"]
        and p.stat().st_size == old["size"] == meta["size"],
        name,
    )
    require(
        hashlib.sha256("\n".join(ids).encode()).hexdigest() == meta["ids_sha"],
        "identity order",
    )
    return p, meta


def audit(folds, guard):
    ledger = records(LEDGER)
    entries = []
    for c, roles in sorted(folds.items()):
        guard.check()
        flat = sum([roles[r] for r in ROLES], [])
        require(
            len(set(flat)) == len(flat)
            and set(flat)
            == {
                r["object_sha256"]
                for r in ledger
                if r["category"] == c and r["official_group"] == "train_good"
            },
            "identity leak",
        )
        require(
            [len(roles[r]) for r in ROLES] == [18, 6, 5 if c == "Dice" else 6], "count"
        )
        for role in ROLES:
            ids = roles[role]
            p, meta = verify_archive(role, c, ids)
            n = len(ids)
            shapes = {}
            with zipfile.ZipFile(p) as z:
                for k, shape in dict(
                    raw=(n, 12, 15, 256),
                    standardized=(n, 12, 13, 256),
                    diagnostics=(n, 12, 256, 38),
                ).items():
                    if k == "diagnostics" and k + ".npy" not in z.namelist():
                        continue
                    with z.open(k + ".npy") as f:
                        require(np.lib.format.read_magic(f) == (1, 0), "header")
                        dims, fort, dt = np.lib.format.read_array_header_1_0(f)
                        require(
                            dims == shape
                            and list(dims) == meta["shapes"][k]
                            and not fort
                            and dt == np.float64,
                            "array contract",
                        )
                        shapes[k] = list(dims)
            entries.append(
                dict(
                    name=p.name,
                    sha256=meta["sha256"],
                    size=meta["size"],
                    ids_sha=meta["ids_sha"],
                    dtype="float64",
                    shapes=shapes,
                )
            )
        guard.check()
    require(
        len(entries) == 30 and sum(e["size"] for e in entries) == 182861247,
        "asset total",
    )
    save(R / "assets.json", entries)


def native(bank):
    # Reducing a contiguous T2 slice would change the floating-point operation order.
    return bank.max(axis=-1).mean(axis=1)[:, 2]


def p99(x):
    return np.quantile(x.reshape(len(x), -1), 0.99, axis=1, method="higher")


def flags(x, score, t):
    return x > t[0], score > t[1]


def cube():
    old = read(B / "blocked.json")["diagnostic_only"]["Cube"]
    z = np.zeros((6, 12, 13, 256))
    z[1, :, 2, 0] = old["peaks"]
    a = native(z)[1]
    b = z[:, :, 2].max(-1).mean(1)[1]
    require(
        a == old["archived"] == 28.473657057933043
        and b == old["contiguous"] == 28.473657057933053,
        "Cube arithmetic",
    )
    return dict(
        native=a,
        continuous=b,
        native_gt=bool(a > old["historical_max"]),
        continuous_gt=bool(b > old["historical_max"]),
    )


def lamp_checks(f, d):
    if "diagnostics" not in f:
        return dict(lamps="BLOCKED_MISSING")
    x = f["diagnostics"][..., 28:38]
    require(
        x.shape == d.shape + (10,) and np.isfinite(x).all() and x.min() >= 0,
        "lamp values",
    )
    err = float(abs(x.mean(-1) - d).max())
    require(err <= 2e-6, "lamp residual")
    edge = np.ones((16, 16), bool)
    edge[1:-1, 1:-1] = False
    return dict(
        lamps="PASS",
        max_error=err,
        minimum=x.min(),
        maximum=x.max(),
        boundary=x[:, :, edge.ravel()].mean(),
        interior=x[:, :, ~edge.ravel()].mean(),
    )


def check_scores(role, c, ids, history):
    src, _ = verify_archive(role, c, ids)
    with np.load(src, allow_pickle=False) as f:
        raw, z = f["raw"], f["standardized"]
        d = raw[:, :, 2]
        s = z[:, :, 2]
        require(
            raw.flags.c_contiguous
            and z.flags.c_contiguous
            and np.isfinite(d).all()
            and d.min() >= 0
            and np.isfinite(s).all(),
            "maps",
        )
        diag = lamp_checks(f, d)
    scale = read(S / "fit.json")["classes"][c]
    for j, item in enumerate(scale):
        require(
            np.array_equal((d[:, j] - item["median"][2]) / item["mad"][2], s[:, j]),
            "historical z",
        )
    a, b = native(raw), native(z)
    past = [r for r in history if r["category"] == c]
    require([r["object_sha256"] for r in past] == ids, "table order")
    historical_mean = raw.mean(axis=(1, 3))[:, 2]
    require(
        np.array_equal(historical_mean, [float(v["T2"]) for v in past]),
        "historical raw mean",
    )
    require(
        np.array_equal(b, [float(v["T2_normal_object_score"]) for v in past]),
        "historical native peak mean",
    )
    info = dict(
        category=c,
        objects=len(ids),
        dtype=str(raw.dtype),
        raw_stride=str(raw.strides),
        z_stride=str(z.strides),
        raw_peak_stride=str(raw.max(-1).strides),
        z_peak_stride=str(z.max(-1).strides),
        raw_mean_error=0,
        z_error=0,
        z_object_error=0,
        **diag,
    )
    return d, s, a, b, past, info


def cut(c, k, x, score, ids, old):
    q = p99(x)
    t = [q.max(), score.max()] if k == "R0" else old
    require(q.max() == t[0] and score.max() == t[1], "historical maximum")
    require(not (score > t[1]).any(), "cal object exceeds")
    return dict(
        category=c,
        method=k,
        patch=t[0],
        object=t[1],
        source="new_raw" if k == "R0" else "008C2",
        p99_sources=[i for i, v in zip(ids, q, strict=True) if v == t[0]],
        object_sources=[i for i, v in zip(ids, score, strict=True) if v == t[1]],
        equal_patch_count=int((x == t[0]).sum()),
        equal_object_count=int((score == t[1]).sum()),
    )


def weights(c, n):
    p = W / (c + "-weights.npy")
    digest = read(B / "audit-seal.json")["external"][p.name]
    require(sha(p) == digest, "weight SHA")
    w = np.load(p, allow_pickle=False)
    require(
        w.shape == (10000, n) and w.dtype == np.uint8 and np.all(w.sum(1) == n),
        "weights",
    )
    return w, digest


def changes(a, b):
    return int((a & ~b).sum()), int((~a & b).sum())


def describe(c, ids, d, s, a, b, t0, t1, objects, views):
    r0, o0 = flags(d, a, t0)
    r1, o1 = flags(s, b, t1)
    for i, key in enumerate(ids):
        new, off = changes(r0[i], r1[i])
        row = dict(
            category=c,
            identity=key,
            new_patches=new,
            cleared_patches=off,
            new_object=int(o0[i] and not o1[i]),
            cleared_object=int(o1[i] and not o0[i]),
        )
        for k, x, score, r, o in (("R0", d, a, r0, o0), ("R1", s, b, r1, o1)):
            row.update(
                {
                    k + "_score": score[i],
                    k + "_p99": p99(x[i : i + 1])[0],
                    k + "_count": int(r[i].sum()),
                    k + "_rate": r[i].mean(),
                    k + "_object": int(o[i]),
                }
            )
            for j, v in enumerate(x[i]):
                views.append(
                    dict(
                        category=c,
                        identity=key,
                        angle=j * 30,
                        method=k,
                        peak=v.max(),
                        mean=v.mean(),
                        p99=np.quantile(v, 0.99, method="higher"),
                        over=int(r[i, j].sum()),
                    )
                )
        objects.append(row)
    return np.column_stack([r0.mean((1, 2)), r1.mean((1, 2)), o0, o1])


def draws(c, m, guard):
    w, digest = weights(c, len(m))
    parts = []
    for j in range(0, len(w), 500):
        guard.check()
        parts.append(w[j : j + 500] @ m / len(m))
        guard.check()
    return np.vstack([m.mean(0), *parts]), digest


def interval(x):
    require(len(x) == 10001 and np.isfinite(x).all(), "invalid draws")
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return dict(point=x[0], lower=lo, upper=hi, valid=10000)


def summarize(samples, objects, folder, guard):
    guard.check()
    np.savez(folder / "draws.npz", **samples)
    samples["macro"] = np.mean(list(samples.values()), axis=0)
    out = []
    counts = []
    decision = {}
    for c, a in samples.items():
        guard.check()
        obs = [r for r in objects if c == "macro" or r["category"] == c]
        fields = [
            "new_patches",
            "cleared_patches",
            "new_object",
            "cleared_object",
            "R0_count",
            "R1_count",
            "R0_object",
            "R1_object",
        ]
        counts.append(
            dict(
                category=c if c != "macro" else "total",
                objects=len(obs),
                patches=len(obs) * 3072,
                **{k: sum(r[k] for r in obs) for k in fields},
            )
        )
        for j, key, limit in [(0, "patch", 0.01), (2, "object", 0.05)]:
            r = interval(a[:, j] - a[:, j + 1])
            out.append(dict(category=c, metric=key, R0=a[0, j], R1=a[0, j + 1], **r))
            if c == "macro":
                decision[key] = dict(limit=limit, passed=bool(r["upper"] <= limit), **r)
        guard.check()
    table("risk", out)
    table("counts", counts)
    save(
        R / "decision.json",
        dict(
            status="BASELINE_READY",
            risk=decision,
            draw_sha=sha(folder / "draws.npz"),
            columns=["R0_patch", "R1_patch", "R0_object", "R1_object"],
        ),
    )


def execute(role, folder, guard):
    folds = read(FOLDS)["folds"]
    if role == "fit":
        audit(folds, guard)
    name = role + "-objects.csv"
    index = read(S / "external-hashes.json")
    for source in [name, "fit.json"] + ([] if role == "fit" else ["calibration.json"]):
        require(
            sha(A / source) == index[source]["sha256"]
            and text_sha(A / source) == text_sha(S / source),
            "historical table",
        )
    history = records(S / name)
    reg = []
    objects = []
    views = []
    cuts = {}
    samples = {}
    if role == "development":
        cuts = read(R / "thresholds.json")
    for c, roles in sorted(folds.items()):
        guard.check()
        ids = roles[role]
        d, s, a, b, past, row = check_scores(role, c, ids, history)
        if role != "fit":
            old = read(S / "calibration.json")["classes"][c]
            require(old["methods"][2] == "T2", "index")
            t1 = [old["patch"][2], old["object"][2]]
            if role == "calibration":
                cuts[c] = [cut(c, "R0", d, a, ids, None), cut(c, "R1", s, b, ids, t1)]
                if c == "Cube":
                    case = cube()
                    i = ids.index(
                        read(B / "blocked.json")["diagnostic_only"]["Cube"]["identity"]
                    )
                    require(
                        b[i] == case["native"] == t1[1]
                        and not case["native_gt"]
                        and case["continuous_gt"],
                        "Cube native check",
                    )
                    save(
                        R / "cube.json",
                        dict(
                            **case,
                            identity=ids[i],
                            archived_score=b[i],
                            threshold=t1[1],
                        ),
                    )
            t0 = [cuts[c][0][key] for key in ("patch", "object")]
            m = describe(c, ids, d, s, a, b, t0, t1, objects, views)
            if role == "development":
                require(
                    np.array_equal(m[:, 1], [float(r["T2_overpatch"]) for r in past])
                    and np.array_equal(
                        m[:, 3], [int(r["T2_overobject"]) for r in past]
                    ),
                    "native decisions",
                )
                samples[c], row["weights_sha"] = draws(c, m, guard)
            row["native_regression"] = "PASS"
        reg.append(row)
        guard.check()
    table(role + "-checks", reg)
    if role != "fit":
        table(role + "-objects", objects)
        table(role + "-views", views)
    if role == "calibration":
        save(R / "thresholds.json", cuts)
    if role == "development":
        summarize(samples, objects, folder, guard)


def main(role):
    sys.addaudithook(
        lambda event, args: require(
            event not in ("socket.connect", "socket.getaddrinfo"), "offline"
        )
    )
    require(
        role in ROLES and not git("status", "--porcelain"), "role or unclean checkout"
    )
    guard = Guard()
    cfg = read(R / "frozen.json")
    require(
        platform.python_version() == cfg["python"] and np.__version__ == cfg["numpy"],
        "version",
    )
    for path, value in cfg["bindings"].items():
        require(text_sha(Path(path)) == value, path)
    for prior in ROLES[: ROLES.index(role)]:
        for path, digest in read(R / (prior + "-seal.json"))["tracked"].items():
            require(text_sha(Path(path)) == digest, path)
    folder = OUT / role
    folder.mkdir(parents=True)
    try:
        guard.check()
        execute(role, folder, guard)
        guard.check()
        files = [
            Path(__file__).resolve().relative_to(Path.cwd()),
            Path("instructions/TASK-009B2.md"),
            Path("tests/attribution/test_raw_t2.py"),
            *R.glob("*.*"),
        ]
        save(
            R / (role + "-seal.json"),
            dict(
                role=role,
                commit=git("rev-parse", "HEAD"),
                numpy=np.__version__,
                python=platform.python_version(),
                resources=guard.report(),
                tracked={p.as_posix(): text_sha(p) for p in files},
            ),
        )
        guard.check()
        print(role, guard.report())
    except Exception as exc:
        save(folder / "failure.json", dict(role=role, error=str(exc)))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
