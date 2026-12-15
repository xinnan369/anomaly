"""TASK-012A. Fixed conditional ranks on existing light distances only."""

import csv
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from tools.comprehensive.offline import enable_offline

R = Path("results/conditional_tail")
P = Path("results/decoupled_endpoints")
B = Path("results/raw_t2_baseline")
N = Path("/mnt/e/date/task-008c2-st-nrc-verified")
T = Path("/mnt/e/date/task-008c3-st-nrc")
ROOT = Path("/mnt/e/date/task-012a")
STAGES = ["fit", "calibration", "development", "test"]
KEYS = ["C0", "C1", "C2", "C3", "C4"]
KS = [1, 2, 5, 10]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda x: x.item())
        f.write("\n")


def table(p, data):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for d in data for k in d)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(data)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def textsha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args):
    return (
        subprocess.check_output(["/mnt/c/Program Files/Git/cmd/git.exe", *args])
        .decode()
        .strip()
    )


def gate(stage):
    head = git("rev-parse", "HEAD")
    cfg = read(R / "frozen.json")
    check(
        git("branch", "--show-current") == cfg["branch"]
        and not git("status", "--porcelain"),
        "branch or dirty",
    )
    check(
        git("rev-parse", f"HEAD~{1 + STAGES.index(stage)}") == cfg["parent"],
        "commit chain",
    )
    for p, h in cfg["bindings"].items():
        check(git("rev-parse", "HEAD:" + p) == h, p)
    check(
        git("rev-parse", "HEAD:" + str(R / "frozen.json"))
        == git("rev-parse", f"HEAD~{STAGES.index(stage)}:" + str(R / "frozen.json")),
        "changed config",
    )
    for i, prev in enumerate(STAGES[: STAGES.index(stage)]):
        p = R / (prev + "-seal.json")
        seal = read(p)
        check(
            git("rev-parse", "HEAD:" + str(p)) == git("hash-object", str(p))
            and seal["head"] == git("rev-parse", f"HEAD~{STAGES.index(stage) - i}")
            and seal["status"] == "PASS"
            and seal["config"] == textsha(R / "frozen.json"),
            "stage " + prev,
        )
        for k, v in seal["outputs"].items():
            check(textsha(R / k) == v, k)
        for k, v in seal["external"].items():
            check(sha(ROOT / seal["attempt"] / k) == v["sha256"], k)
    return head


class Guard:
    def __init__(self, stage):
        self.start = time.monotonic()
        self.limit = 21600 if stage == "test" else 7200
        self.calls = 0
        self.low = 2**60
        self.check(True)

    def check(self, refresh=False):
        if refresh:
            self.size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        self.calls += 1
        self.low = min(self.low, shutil.disk_usage(ROOT.parent).free)
        self.peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        self.gpu = torch.cuda.max_memory_allocated()
        self.seconds = time.monotonic() - self.start
        check(
            self.seconds < self.limit
            and max(self.peak, self.gpu) < 8 * 2**30
            and self.size < 10 * 2**30
            and self.low >= 10 * 2**30,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        self.check(True)
        return dict(
            seconds=self.seconds,
            checks=self.calls,
            peak=self.peak,
            allocated=self.gpu,
            free=self.low,
            external_bytes=self.size,
        )


def bound(p, v):
    check(p.stat().st_size == v["size"] and sha(p) == v["sha256"], str(p))
    return p


def audit(folds, g):
    prior = read(Path("results/st_nrc_mechanism/external-hashes.json"))
    bank = read(Path("results/st_nrc_real_defect/external-hashes.json"))
    normal = {v["name"]: v for v in read(B / "assets.json")}
    files = {}
    seen = set()
    for c, roles in folds.items():
        g.check()
        ids = sum([roles[k] for k in STAGES[:3]], [])
        check(
            len(ids) == len(set(ids))
            and seen.isdisjoint(ids)
            and [len(roles[k]) for k in STAGES[:3]] == [18, 6, 5 if c == "Dice" else 6],
            "role",
        )
        seen.update(ids)
        for k in STAGES[:3]:
            name = f"{k}-{c}-maps.npz"
            v = normal[name]
            check(
                v["ids_sha"] == hashlib.sha256("\n".join(roles[k]).encode()).hexdigest()
                and v["sha256"] == prior[name]["sha256"],
                name,
            )
            bound(N / name, v)
            files[name] = v
        for name in [c + "-targets.npz"] + [
            f"scores/{c}/view-{j:02d}.{ext}"
            for j in range(12)
            for ext in ["npz", "json"]
        ]:
            bound(T / name, bank[name])
            files[name] = bank[name]
        g.check()
    check(len(files) == 280 and len(seen) == 299, "assets")
    save(R / "assets.json", files)
    return files


def load(c, phase, roles, files):
    target = None
    if phase == "test":
        k = c + "-targets.npz"
        with np.load(bound(T / k, files[k])) as f:
            ids = f["objects"].tolist()
            target = f["masks"], f["labels"], f["metadata"]
        check(
            ids
            == [i["identity"] for i in rows(P / "objects.csv") if i["category"] == c]
            and len(set(ids)) == len(ids)
            and set(ids).isdisjoint(sum(roles.values(), [])),
            "test identities",
        )
        raw = []
        lamp = []
        for j in range(12):
            key = f"scores/{c}/view-{j:02d}"
            proof = read(bound(T / (key + ".json"), files[key + ".json"]))
            check(
                proof["category"] == c
                and proof["objects"] == ids
                and proof["view"] == j
                and proof["sha256"] == files[key + ".npz"]["sha256"],
                "view",
            )
            with np.load(bound(T / (key + ".npz"), files[key + ".npz"])) as f:
                raw.append(f["raw"])
                lamp.append(f["diagnostics"][..., 28:38])
        raw = np.stack(raw, 1)
        lamp = np.stack(lamp, 1)
    else:
        ids = roles[phase]
        k = f"{phase}-{c}-maps.npz"
        with np.load(bound(N / k, files[k])) as f:
            raw = f["raw"]
            lamp = f["diagnostics"][..., 28:38]
    d = raw[:, :, 2]
    check(
        raw.flags.c_contiguous
        and raw.dtype == lamp.dtype == np.float64
        and raw.shape == (len(ids), 12, 15, 256)
        and lamp.shape == d.shape + (10,)
        and np.isfinite(lamp).all()
        and lamp.min() >= 0
        and d.min() >= 0
        and np.isfinite(d).all(),
        "schema",
    )
    err = float(abs(lamp.mean(-1) - d).max())
    check(err <= 2e-6, "light mean")
    return ids, d, lamp, raw.max(-1).mean(1)[:, 2], target, err


def neighbors(p):
    y, x = divmod(p, 16)
    return [
        16 * i + j
        for i in range(max(0, y - 1), min(16, y + 2))
        for j in range(max(0, x - 1), min(16, x + 2))
    ]


def split(ids):
    check(len(ids) == len(set(ids)) == 18, "fit identities")
    return np.argsort(ids).reshape(2, 9)


def mid(ref, x):
    # [patch, sample, component]
    s = ref.transpose(1, 2).sort(-1).values.contiguous()
    q = x.transpose(1, 2).contiguous()
    lo = torch.searchsorted(s, q)
    hi = torch.searchsorted(s, q, right=True)
    return (
        ((lo + hi + 1).double() / (2 * (s.size(-1) + 1))).transpose(1, 2),
        (hi > lo).transpose(1, 2),
        (lo == s.size(-1)).transpose(1, 2),
    )


def profile(f):
    e = (-torch.log1p(-f)).sort(-1, descending=True).values.cumsum(-1)
    return torch.stack([e[..., k - 1] / k for k in KS], -1)


def shifted(b):
    # [patch,9,neighbour,10]
    ix = (
        torch.arange(9, device=b.device)[:, None] + torch.arange(10, device=b.device)
    ) % 9
    return b.gather(1, ix[None, :, None, :].expand_as(b))


def direction(a, b, q):
    other = shifted(b)
    check(torch.equal(b.sort(1).values, other.sort(1).values), "marginals")
    n = b.shape[1] * b.shape[2]
    x = torch.cat([b.flatten(1, 2), other.flatten(1, 2), q], 1)
    f, ft, fs = mid(a.flatten(1, 2), x)
    t = profile(f)
    real, tie, sat = mid(t[:, :n], t[:, 2 * n :])
    ctrl, _, _ = mid(t[:, n : 2 * n], t[:, 2 * n :])
    return real, ctrl, ft[:, 2 * n :], fs[:, 2 * n :], tie, sat


def factors(j, u):
    return torch.stack(
        [
            torch.ones_like(j[0, ..., 0]),
            0.5 + 0.5 * j[..., 3].mean(0),
            0.5 + 0.5 * j[..., 0].mean(0),
            0.5 + 0.5 * u.amax(-1).mean(0),
            0.5 + 0.5 * j.amax(-1).mean(0),
        ]
    )


def score(c, d, query, fit, g, logs):
    vals = np.empty((5, *d.shape))
    stats = {}
    counts = {}
    for j in range(12):
        g.check()
        a = torch.as_tensor(fit[:, :, j], device="cuda")
        q = torch.as_tensor(query[:, j], device="cuda")
        for size in [4, 6, 9]:
            p = [i for i in range(256) if len(neighbors(i)) == size]
            ix = [neighbors(i) for i in p]
            z = a[:, :, ix, :].permute(0, 2, 1, 3, 4)
            v = q[:, p].transpose(0, 1)
            result = [direction(z[h], z[1 - h], v) for h in range(2)]
            real, ctrl, ft, fs, tie, sat = [torch.stack(col) for col in zip(*result)]
            factor = factors(real, ctrl)
            vals[:, :, j, p] = factor.transpose(1, 2).cpu().numpy()
            stat = (
                torch.cat(
                    [real, ctrl, tie.double(), sat.double(), ft.double(), fs.double()],
                    -1,
                )
                .sum((0, 1, 2))
                .cpu()
                .numpy()
            )
            stats[size] = stats.get(size, 0) + stat
            counts[size] = counts.get(size, 0) + real.numel() // 4
        g.check()
    for size, s in stats.items():
        names = [k + str(i) for k in ["J", "ctrl", "tieG", "satG"] for i in KS] + [
            k + str(i) for k in ["tieF", "satF"] for i in range(10)
        ]
        logs["ranks"].append(
            dict(
                category=c,
                neighbors=size,
                references=9 * size,
                n=counts[size],
                **dict(zip(names, s / counts[size], strict=True)),
            )
        )
    check(
        np.isfinite(vals).all()
        and vals.min() >= 0.5
        and vals.max() <= 1
        and np.all(vals[0] == 1),
        "protection",
    )
    planes = vals * d
    for i, k in enumerate(KEYS):
        logs["scores"].append(
            dict(
                category=c,
                method=k,
                mean=planes[i].mean(),
                maximum=planes[i].max(),
                factor_min=vals[i].min(),
                factor_mean=vals[i].mean(),
                factor_max=vals[i].max(),
                same_C4=np.mean(planes[i] == planes[4]),
            )
        )
    return planes


def resize(x):
    v = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
        -1, 1, 16, 16
    )
    return (
        torch.nn.functional.interpolate(
            v, size=(224, 224), mode="bilinear", align_corners=False
        )
        .numpy()
        .reshape(len(x), 12, 224, 224)
    )


def flags(x, t):
    return x > t


def normal(c, phase, ids, planes, obj, logs, cuts, g):
    prior = [v for v in rows(B / (phase + "-objects.csv")) if v["category"] == c]
    base = read(B / "thresholds.json")[c][0]
    fire = flags(obj, base["object"])
    check(
        ids == [v["identity"] for v in prior]
        and np.array_equal(obj, [float(v["R0_score"]) for v in prior])
        and np.array_equal(fire, [int(v["R0_object"]) for v in prior]),
        "R0",
    )
    out = []
    for k, a in zip(KEYS, planes):
        g.check()
        q = np.quantile(a.reshape(len(ids), -1), 0.99, axis=1, method="higher")
        if phase == "calibration":
            cut = base["patch"] if k == "C0" else q.max()
            src = [ids[j] for j in np.flatnonzero(q == cut)]
            check(
                cut == q.max() and (k != "C0" or src == base["p99_sources"]),
                "C0 threshold",
            )
            cuts[c][k] = dict(patch=cut, sources=src, equal=int((a == cut).sum()))
        t = cuts[c][k]["patch"]
        f = flags(a, t)
        if k == "C0":
            original = f
            check(
                np.array_equal(f.sum((1, 2)), [int(v["R0_count"]) for v in prior])
                and np.array_equal(q, [float(v["R0_p99"]) for v in prior]),
                "R0 patch",
            )
        pix = flags(resize(a), t).mean((1, 2, 3))
        out.append(np.column_stack([f.mean((1, 2)), pix]))
        for j, i in enumerate(ids):
            logs["objects"].append(
                dict(
                    category=c,
                    identity=i,
                    method=k,
                    object_score=obj[j],
                    threshold=base["object"],
                    margin=obj[j] - base["object"],
                    trigger=int(fire[j]),
                    p99=q[j],
                    count=f[j].sum(),
                    patch=f[j].mean(),
                    pixel=pix[j],
                    added=(f[j] & ~original[j]).sum(),
                    cleared=(original[j] & ~f[j]).sum(),
                )
            )
        g.check()
    return np.stack(out, 1)


def rng(seed, i):
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(10)[i])


def interval(a, alpha=0.025):
    return np.quantile(a[1:], [alpha, 1 - alpha])


def normal_summary(data, phase, logs, folder, g):
    results = []
    out = []
    cats = list(data)
    for i, (c, v) in enumerate(data.items()):
        g.check(True)
        parts = [v.mean(0, keepdims=True)]
        if phase == "development":
            n = len(v)
            w = rng(420120, i).multinomial(n, [1 / n] * n, 10000).astype(np.uint8)
            np.save(folder / (c + "-weights.npy"), w)
            for j in range(0, len(w), 128):
                g.check()
                parts.append(np.einsum("ij,jkm->ikm", w[j : j + 128], v) / n)
                g.check()
        results.append(np.concatenate(parts))
        g.check(True)
    for c, a in zip(cats + ["macro"], results + [np.mean(results, 0)]):
        for i, k in enumerate(KEYS):
            sub = [
                v
                for v in logs["objects"]
                if v["method"] == k and c in (v["category"], "macro")
            ]
            for j, label in enumerate(["patch", "pixel"]):
                diff = a[:, i, j] - a[:, 0, j]
                lo, hi = interval(diff) if len(diff) > 1 else (None, None)
                out.append(
                    dict(
                        category=c,
                        method=k,
                        metric=label,
                        rate=a[0, i, j],
                        delta=diff[0],
                        lower=lo,
                        upper=hi,
                        **{
                            field: sum(v[field] for v in sub) if j == 0 else None
                            for field in ("count", "added", "cleared")
                        },
                    )
                )
    logs["risk"] = out
    if phase == "development" and out[-2]["upper"] > 0.01:
        return "STOP_NORMAL_LOCALIZATION_RISK"
    return "PASS"


def evaluation(c, ids, planes, obj, target, cuts, folder, g, logs, i):
    from tools.attribution import decoupled as de, readout as r
    from tools.attribution import ap_diagnosis as ap, p2_metrics as p2

    m, y, meta = target
    n = len(y)
    check(
        m.shape == (n, 12, 224, 224)
        and m.dtype == bool
        and y.shape == (n,)
        and meta.shape == (n, 12)
        and not m[y == 0].any(),
        "mask schema",
    )
    check(
        hashlib.sha256(m.tobytes()).hexdigest()
        == next(
            z["mask_sha256"]
            for z in read(Path("results/st_nrc_real_defect/assets.json"))["masks"]
            if z["category"] == c
        ),
        "mask SHA",
    )
    original = [z for z in rows(P / "objects.csv") if z["category"] == c]
    gatecut = read(B / "thresholds.json")[c][0]["object"]
    fire = flags(obj, gatecut)
    check(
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
    totals = de.totals(m, y, fire, regions)
    check(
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
    check(all(int(prior[k]) == v for k, v in pop.items()), "011B population")
    logs["population"].append(
        dict(
            category=c,
            **pop,
            fp=int(fire[y == 0].sum()),
            fn=int((~fire[y == 1]).sum()),
            passed_pixels=int(m[fire].sum()),
            passed_regions=int(totals["all"][:, 0].sum()),
        )
    )
    weights = p2.bootstrap_weights(y, rng(420121, i), 10000)
    np.save(folder / (c + "-weights.npy"), weights)
    w = np.vstack([np.ones(n, np.int16), weights])
    gp, dist = ap.groups(m, y)
    group = torch.as_tensor(gp, device="cuda")
    mask = group == 0
    draws = []
    for k, a in zip(KEYS, planes):
        g.check(True)
        tag = dict(category=c, method=k)
        threshold = cuts[c][k]["patch"]
        x = resize(a)
        v = torch.as_tensor(x, device="cuda")
        key, h, p, t = r.count_tables(v, group)
        z = de.aps(p, t, w, fire, g)
        check(np.isfinite(z[:, :2]).all(), "INCONCLUSIVE")
        direct = None
        if c in ("Bird", "Car"):
            ix = [0, 1, -1]
            direct = max(
                float(abs(de.independent(x, m, w[ix], active) - z[ix, j]).max())
                for j, active in enumerate([np.ones(n, bool), fire])
            )
            check(direct <= 1e-10, "direct AP")
        loss = (h * (np.diff(h[0], prepend=0) / h[0, -1] / h.sum(0))).sum(1)
        check(abs(loss.sum() - 1) < 1e-10 and abs(loss[0] - z[0, 0]) < 1e-10, "loss")
        detail = {
            f"{s}{rad}": value
            for rad in (7, 14, 28)
            for s, value in zip("ABCD", ap.project(loss, rad)[1:])
        }
        logs["fp"].extend(
            dict(**tag, **q)
            for q in ap.operating_rows(key, h, np.bincount(gp.ravel(), minlength=7))
        )
        within = r.row_ap(v.view(n * 12, -1), mask.view(n * 12, -1)).reshape(n, 12)
        del p, t, v
        pos, neg, pro = p2.region_histograms(x, m, "cuda")
        patch = (a > threshold).mean((1, 2))
        pixel = (x > threshold).mean((1, 2, 3))
        for j, ident in enumerate(ids):
            logs["objects"].append(
                dict(
                    **tag,
                    identity=ident,
                    label=y[j],
                    trigger=int(fire[j]),
                    raw_score=obj[j],
                    patch=patch[j],
                    pixel=pixel[j],
                    within=r.mean(within[j, np.isfinite(within[j])]),
                    peak=a[j].max(),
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
                    + [normal @ pixel[y == 0], normal @ patch[y == 0]]
                )
            )
            g.check()
        values = np.column_stack([z[:, 0], np.vstack(parts), z[:, 1]])
        check(
            np.isfinite(values).all() and abs(pro - values[0, 1]) < 1e-10, "fixed bins"
        )
        error = None
        if k == "C0":
            old = next(
                v
                for v in rows(P / "maps.csv")
                if v["category"] == c and v["method"] == "H5"
            )
            error = max(
                abs(float(old[key]) - values[0, j])
                for j, key in [
                    (0, "full"),
                    (1, "pro30"),
                    (2, "pro05"),
                    (5, "rejection"),
                ]
            )
            check(error <= 1e-7, "C0 regression")
        logs["diagnostics"].append(
            dict(
                **tag,
                within=np.nanmean(within),
                conditional=z[0, 2],
                direct=direct,
                error=error,
                **detail,
            )
        )
        draws.append(values)
        del x
        g.check(True)
    result = np.stack(draws, axis=1)
    np.save(folder / (c + "-draws.npy"), result)
    return result


def decision(data, logs):
    a = np.stack(list(data.values()))
    out = []
    passed = []
    for c in list(data) + ["macro", "withoutDoll"]:
        ids = [
            i
            for i, k in enumerate(data)
            if c == k or c == "macro" or (c == "withoutDoll" and k != "Doll")
        ]
        v = a[ids].mean(0)
        for j, label in enumerate(
            ["AP", "pro30", "pro05", "pixel", "patch", "rejection"]
        ):
            for i, k in enumerate(KEYS):
                lo, hi = interval(v[:, i, j])
                out.append(
                    dict(
                        category=c,
                        metric=label,
                        method=k,
                        point=v[0, i, j],
                        low=lo,
                        high=hi,
                        valid=10000,
                    )
                )
                if i == 4:
                    continue
                diff = v[:, 4, j] - v[:, i, j]
                lo, hi = interval(diff)
                left, right = interval(diff, 0.00625)
                wins = int((a[ids, 0, 4, j] > a[ids, 0, i, j]).sum())
                flag = None
                if c == "macro":
                    if j == 0:
                        flag = (
                            diff[0] >= (0.005 if i == 0 else 0.002)
                            and wins >= 7
                            and left > 0
                        )
                    elif i == 0 and j in (1, 2, 3):
                        flag = lo >= -0.01 if j != 3 else hi <= 0.01
                    if flag is not None:
                        passed.append(bool(flag))
                out.append(
                    dict(
                        category=c,
                        metric=label,
                        method="C4-" + k,
                        point=diff[0],
                        low=lo,
                        high=hi,
                        valid=10000,
                        lower9875=left,
                        upper9875=right,
                        wins=wins,
                        passed=flag,
                    )
                )
    logs["effects"] = out
    check(len(passed) == 7, "decision")
    return "GO_CTLE_EXPLORATORY" if all(passed) else "STOP_CTLE"


def main(stage, attempt):
    enable_offline()
    check(stage in STAGES and attempt.isalnum(), "arguments")
    head = gate(stage)
    folder = ROOT / attempt
    folder.mkdir(parents=True)
    g = Guard(stage)
    before = set(R.iterdir())
    try:
        folds = read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
        files = audit(folds, g) if stage == "fit" else read(R / "assets.json")
        logs = {
            k: []
            for k in (
                "ranks",
                "scores",
                "objects",
                "population",
                "diagnostics",
                "fp",
                "operating",
                "regions",
                "inputs",
            )
        }
        cuts = (
            read(R / "thresholds.json")
            if stage in STAGES[2:]
            else {c: {} for c in folds}
        )
        data = {}
        status = "PASS"
        for i, c in enumerate(sorted(folds)):
            g.check(True)
            ids, d, q, obj, target, err = load(c, stage, folds[c], files)
            if stage == "fit":
                ix = split(ids)
                fit = q[ix]
                np.save(folder / (c + ".npy"), fit)
            else:
                fit = np.load(
                    ROOT / read(R / "fit-seal.json")["attempt"] / (c + ".npy")
                )
            logs["inputs"].append(
                dict(
                    category=c,
                    n=len(ids),
                    max_error=err,
                    refs=17 if stage == "fit" else 18,
                )
            )
            planes = score(c, d, q, fit, g, logs)
            if stage == "test":
                data[c] = evaluation(
                    c, ids, planes, obj, target, cuts, folder, g, logs, i
                )
            elif stage != "fit":
                data[c] = normal(c, stage, ids, planes, obj, logs, cuts, g)
            print(stage, c, g.report(), flush=True)
        if stage == "calibration":
            save(R / "thresholds.json", cuts)
        if stage in STAGES[1:3]:
            status = normal_summary(data, stage, logs, folder, g)
        if stage == "test":
            status = decision(data, logs)
        for k, v in logs.items():
            if v:
                table(R / (stage + "-" + k + ".csv"), v)
        check(git("rev-parse", "HEAD") == head, "HEAD drift")
        seal = dict(
            head=head,
            config=textsha(R / "frozen.json"),
            stage=stage,
            attempt=attempt,
            status=status,
            outputs={p.name: textsha(p) for p in set(R.iterdir()) - before},
            external={
                p.name: dict(sha256=sha(p), bytes=p.stat().st_size)
                for p in folder.iterdir()
            },
            python=sys.version,
            numpy=np.__version__,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            resources=g.report(),
        )
        save(R / (stage + "-seal.json"), seal)
        print(status, g.report())
    except Exception as e:
        save(
            folder / "failure.json",
            dict(head=head, stage=stage, error=repr(e), resource=vars(g)),
        )
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
