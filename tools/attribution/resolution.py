"""TASK-012B: offline, hash-bound resolution comparison on seen data."""

import io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from tools.attribution.vicr_inventory import MANIFEST_SHA, ordered_groups
from tools.attribution.st_nrc_run import view_block, gamma_for
from vicad_syn.models.backbone import FrozenBackbone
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

R = Path("results/resolution_information")
P = Path("results/decoupled_endpoints")
B = Path("results/raw_t2_baseline")
N = Path("/mnt/e/date/task-008c2-st-nrc-verified")
T = Path("/mnt/e/date/task-008c3-st-nrc")
ROOT = Path("/mnt/e/date/task-012b")
STAGES = ["fit", "calibration", "development", "test"]
KEYS = ["R0", "R1", "R2"]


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
        self.limit = dict(fit=28800, calibration=14400, development=14400, test=72000)[
            stage
        ]
        if stage == "fit":
            self.start -= read(R / "inventory.json")["seconds"]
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
            and self.size < 100 * 2**30
            and self.low >= 30 * 2**30,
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


def resize(x):
    v = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
        -1, 1, *([int(np.sqrt(x.shape[-1]))] * 2)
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
            cut = base["patch"] if k == "R0" else q.max()
            src = [ids[j] for j in np.flatnonzero(q == cut)]
            check(
                cut == q.max() and (k != "R0" or src == base["p99_sources"]),
                "C0 threshold",
            )
            cuts[c][k] = dict(patch=cut, sources=src, equal=int((a == cut).sum()))
        t = cuts[c][k]["patch"]
        f = flags(a, t)
        if k == "R0":
            check(
                np.array_equal(f.sum((1, 2)), [int(v["R0_count"]) for v in prior])
                and np.array_equal(q, [float(v["R0_p99"]) for v in prior]),
                "R0 patch",
            )
        pixmap = flags(resize(a), t)
        if k == "R0":
            original_pixel = pixmap
        pix = pixmap.mean((1, 2, 3))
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
                    grid=a.shape[-1] * 12,
                    pixels=int(pixmap[j].sum()),
                    added=int((pixmap[j] & ~original_pixel[j]).sum()),
                    cleared=int((original_pixel[j] & ~pixmap[j]).sum()),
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
            w = rng(420122, i).multinomial(n, [1 / n] * n, 10000).astype(np.uint8)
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
    for c, a in zip(cats + ["macro"], results + [np.mean(results, 0)]):
        for j, label in enumerate(["patch", "pixel"]):
            diff = a[:, 2, j] - a[:, 1, j]
            lo, hi = interval(diff) if len(diff) > 1 else (None, None)
            out.append(
                dict(
                    category=c,
                    method="R2-R1",
                    metric=label,
                    delta=diff[0],
                    lower=lo,
                    upper=hi,
                )
            )
    if phase == "development" and any(
        z["upper"] > 0.01
        for z in out
        if z["category"] == "macro" and z["method"] == "R2"
    ):
        return "STOP_RESOLUTION_NORMAL_RISK"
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
    weights = p2.bootstrap_weights(y, rng(420123, i), 10000)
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
        if k == "R0":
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
            for j, met in enumerate(["AP", "pro30", "pro05"]):
                rec = next(
                    z
                    for z in rows(Path("results/conditional_tail/test-effects.csv"))
                    if z["category"] == c and z["method"] == "C0" and z["metric"] == met
                )
                error = max(error, abs(float(rec["point"]) - values[0, j]))
            check(error <= 1e-7, "R0 regression")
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
                if i == 2:
                    continue
                diff = v[:, 2, j] - v[:, i, j]
                lo, hi = interval(diff)
                left, right = interval(diff, 0.0125)
                wins = int((a[ids, 0, 2, j] > a[ids, 0, i, j]).sum())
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
                        method="R2-" + k,
                        point=diff[0],
                        low=lo,
                        high=hi,
                        valid=10000,
                        lower975=left,
                        upper975=right,
                        wins=wins,
                        passed=flag,
                    )
                )
            diff = v[:, 1, j] - v[:, 0, j]
            lo, hi = interval(diff)
            out.append(
                dict(
                    category=c,
                    metric=label,
                    method="R1-R0",
                    point=diff[0],
                    low=lo,
                    high=hi,
                    valid=10000,
                    wins=int((a[ids, 0, 1, j] > a[ids, 0, 0, j]).sum()),
                )
            )
    logs["effects"] = out
    check(len(passed) == 5, "decision")
    if all(passed):
        return "GO_RESOLUTION_INFORMATION_EXPLORATORY"
    if a[:, 0, 2, 0].mean() > a[:, 0, 0, 0].mean() and not passed[1]:
        return "STOP_INPUT_INFORMATION_CLAIM/REVISE"
    return "STOP_RESOLUTION"


E = Path("/mnt/e/date")
D = Path("/mnt/d/vicad-syn")
U = D / "task-002-stage2/inputs/upstream"
INV = ROOT / "inventory2"


def rgb_root(c):
    return E / (
        "task-002-stage2"
        if c in ["Car", "Cube", "Doll", "Ring"]
        else "task-004-bird"
        if c == "Bird"
        else "task-004-holdout"
    )


def decode(image):
    im = image.convert("RGB")
    a = TF.to_tensor(im.resize((224, 224), Image.Resampling.BILINEAR))
    h = TF.to_tensor(im.resize((448, 448), Image.Resampling.BILINEAR))
    light = F.interpolate(a[None], size=448, mode="bilinear", align_corners=False)[0]
    return a, light, h


def fetch(pair):
    root, rec = pair
    name, size, digest, w, h = rec
    b = (root / name).read_bytes()
    check(
        len(b) == size and hashlib.sha256(b).hexdigest() == digest,
        "BLOCKED_ASSET " + name,
    )
    with Image.open(io.BytesIO(b)) as im:
        check(
            im.size == (w, h) and min(w, h) > 224 and im.format == "PNG",
            "BLOCKED_ASSET RGB",
        )
        return decode(im)


def encode(net, x):
    side = x.shape[-1] // 14
    x = TF.normalize(x.cuda(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    t = net.prepare_tokens_with_masks(x)
    for j in range(8):
        t = net.blocks[j](t)
    check(
        t.shape == (len(x), 5 + side**2, 768) and net.num_register_tokens == 4, "layout"
    )
    v = F.normalize(net.norm(t)[:, 5:].float(), dim=-1).half()
    check(
        bool(v.isfinite().all()) and (v.float().norm(dim=-1) - 1).abs().max() <= 0.005,
        "norm",
    )
    return v


def unit(a):
    return F.normalize(a.float(), dim=-1)


def gamma(b):
    # input [object,light,patch,channel]
    x = b.permute(1, 2, 0, 3)
    v = (2 - 2 * (x @ x.transpose(-1, -2))).clamp_min_(0)
    s = v[..., ~torch.eye(len(b), dtype=torch.bool, device=b.device)].cpu().numpy()
    return 0.05 * max(float(np.median(s)), 1e-6)


def offsets(width, radius):
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys = slice(max(0, -dy), min(width, width - dy))
            xs = slice(max(0, -dx), min(width, width - dx))
            yield (
                (ys, xs),
                (
                    slice(ys.start + dy, ys.stop + dy),
                    slice(xs.start + dx, xs.stop + dx),
                ),
                (dx * dx + dy * dy) / radius**2,
            )


def match(query, bank, pen, loo=False, width=32, radius=2):
    # [N,L,P,D] -> [N,P]. Only one valid offset and two lights at once.
    n, light, p, d = query.shape
    check(p == width**2 and (not loo or (n == len(bank) and n > 1)), "shape")
    out = []
    for start in range(0, light, 2):

        def grid(t):
            return (
                t[:, start : start + 2]
                .reshape(len(t), -1, width, width, d)
                .permute(1, 2, 3, 0, 4)
            )

        q, b = grid(query), grid(bank)
        best = q.new_full(q.shape[:-1], torch.inf)
        for src, dst, factor in offsets(width, radius):
            v = 2 - 2 * (q[:, *src] @ b[:, *dst].transpose(-1, -2))
            if loo:
                v.diagonal(dim1=-1, dim2=-2).fill_(torch.inf)
            best[:, *src] = torch.minimum(
                best[:, *src], v.amin(-1).clamp_min_(0) + pen * factor
            )
        out.append(best)
    a = torch.cat(out).mean(0).reshape(p, n).T
    check(bool(a.isfinite().all()), "matching")
    return a.double().cpu().numpy()


def inventory(c, roles, stage, ids, manifest):
    receipt = read(R / "inventory.json")["files"][c]
    f = bound(INV / (c + ".jsonl"), receipt)
    meta = {a[0]: a for a in map(json.loads, f.read_text().splitlines())}
    audit = read(Path("results/baselines/data_audit/verified-archives.json")).get(
        c
    ) or read(Path("results/vicad_refinement/evidence") / (c + ".json"))
    check(
        len(meta) == receipt["n"] == audit["images"]
        and receipt["dimensions"] == [[1024, 1024]]
        and audit["split_crc_size_overlap"] == 0
        and audit["release_revision"] == "05abc5d03167354a7ef98541236b5c0bd00abadf",
        "BLOCKED_ASSET source",
    )
    idx, order = ordered_groups(manifest["test" if stage == "test" else "train"][c], c)
    check(
        set(ids).issubset(idx)
        and (
            idx == set(ids) if stage == "test" else idx == set(sum(roles.values(), []))
        ),
        "roles",
    )
    pos = {v: j for j, v in enumerate(sorted(idx))}
    samples = [[meta[z] for z in order[pos[v] * 120 : (pos[v] + 1) * 120]] for v in ids]
    return samples, pos, order, audit


def historical(c, roles, pos, order):
    v = next(
        z
        for z in rows(Path("results/vicr_audit/feature-cache-inventory.csv"))
        if z["category"] == c and z["split"] == "train"
    )
    cache = D / "task-004" / v["registered_path"]
    check(
        hashlib.sha256("".join(x + "\n" for x in order).encode()).hexdigest()
        == v["order_sha256"]
        and sha(cache / "features.json") == v["metadata_sha256"],
        "BLOCKED_ASSET cache metadata",
    )
    path = bound(
        cache / "features.npy",
        dict(size=int(v["file_bytes"]), sha256=v["array_historical_sha256"]),
    )
    mem = np.load(path, mmap_mode="r")
    bank, _ = view_block(mem, pos, roles["fit"], 0)
    return (
        torch.from_numpy(bank.transpose(2, 1, 0, 3).copy()).cuda(),
        gamma_for(bank),
        v["array_historical_sha256"],
    )


def timed(fn):
    torch.cuda.synchronize()
    t = time.monotonic()
    a = fn()
    torch.cuda.synchronize()
    return a, time.monotonic() - t


def regression(q, b, pen, old):
    ref = b[1:]
    raw = match(b[:1], ref, pen, width=16, radius=1)[0]
    new = match(q[None], ref, pen, width=16, radius=1)[0]
    return dict(
        feature_max=float((q - b[0]).abs().max()),
        cosine=float((1 - (q * b[0]).sum(-1)).abs().max()),
        cache_t2=float(abs(raw - old).max()),
        new_t2=float(abs(new - old).max()),
        exact=bool(torch.equal(q, b[0])),
    )


def batches(samples, view, pool, c):
    for i in range(0, len(samples), 2):
        paths = [
            (rgb_root(c), r)
            for obj in samples[i : i + 2]
            for r in obj[view * 10 : view * 10 + 10]
        ]
        yield [torch.stack(z) for z in zip(*pool.map(fetch, paths))]


def probe(c, net, samples, pool, bank, pen, old):
    (a, light, h), io_time = timed(lambda: next(batches(samples[:1], 0, pool, c)))
    orig = unit(encode(net, a[torch.arange(24) % 10])[:10])
    rec = regression(orig, bank, pen, old)
    rec.update(
        category=c,
        read_s=io_time,
        delta=float((light - h).abs().mean()),
        input_shape=list(light.shape),
        source_shape=samples[0][0][-2:],
    )
    for name, x in zip(KEYS[1:], [light, h]):
        v, secs = timed(lambda: encode(net, x))
        rec[name + "_s"] = secs
        rec[name + "_shape"] = list(v.shape)
        rec[name + "_norm_error"] = float((v.float().norm(dim=-1) - 1).abs().max())
        rec[name + "_fps"] = 10 / secs
    return rec


def analyze_view(c, j, net, samples, pool, folder, stage, fitfolder, g, logs):
    g.check(True)
    data = [[], []]
    wall = [0.0, 0.0]
    delta = 0
    total = 0
    start = time.monotonic()
    iterator = batches(samples, j, pool, c)
    for _ in range(0, len(samples), 2):
        g.check()
        _, light, h = next(iterator)
        g.check()
        delta += float((h - light).abs().sum())
        total += light.numel()
        for k, x in enumerate([light, h]):
            val, elapsed = timed(lambda: encode(net, x))
            data[k].append(val)
            wall[k] += elapsed
        g.check()
    rt = time.monotonic() - start
    result = []
    for k, name in enumerate(KEYS[1:]):
        g.check(True)
        buf = torch.cat(data[k]).view(-1, 10, 1024, 768)
        data[k].clear()
        path = fitfolder / f"{c}-{j}-{name}.npy"
        if stage == "fit":
            np.save(path, buf.cpu().numpy())
            ref = unit(buf)
            pen = gamma(ref)
            query = ref
        else:
            ref = unit(torch.from_numpy(np.load(path)).cuda())
            query = unit(buf)
            pen = float(
                next(
                    v["gamma"]
                    for v in rows(R / "fit-views.csv")
                    if v["category"] == c
                    and v["method"] == name
                    and int(v["view"]) == j
                )
            )
        scores, seconds = timed(lambda q=query, b=ref: match(q, b, pen, stage == "fit"))
        logs["views"].append(
            dict(
                category=c,
                view=j,
                method=name,
                gamma=pen,
                features=buf.numel(),
                images=len(buf) * 10,
                read_and_both_s=rt,
                encode_s=wall[k],
                match_s=seconds,
                mean_input_delta=delta / total,
                mean_score=scores.mean(),
                maximum=scores.max(),
            )
        )
        result.append(scores)
        del ref, query, buf
        g.check(True)
    return result


@torch.inference_mode()
def main(stage, attempt):
    enable_offline()
    check(stage in STAGES and attempt.isalnum(), "arguments")
    started = time.monotonic()
    head = gate(stage)
    folder = ROOT / attempt
    folder.mkdir(parents=True)
    before = set(R.iterdir())
    g = Guard(stage)
    g.start -= time.monotonic() - started
    try:
        cfg = read(R / "frozen.json")
        check(
            read(R / "inventory.json")["source_sha256"]
            == textsha(Path("tools/attribution/resolution_inventory.py")),
            "inventory",
        )
        torch.manual_seed(420122)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(4)
        sys.path.insert(0, str(U))
        check(
            subprocess.check_output(["git", "-C", str(U), "rev-parse", "HEAD"])
            .decode()
            .strip()
            == cfg["upstream"],
            "upstream",
        )
        check(textsha(R / "inventory.json") == cfg["inventory"], "inventory digest")
        for path, h in cfg["source"].items():
            check(sha(U / path) == h, "source " + path)
        weights = U.parent / "weights" / cfg["backbone"]
        net = FrozenBackbone(weights, cfg).cuda().encoder.eval()
        check(
            not any(p.requires_grad for p in net.parameters())
            and len(net.blocks) == 12
            and not net.interpolate_antialias
            and net.interpolate_offset == 0.1,
            "encoder",
        )
        manifest_path = E / "task-002-stage2/jsons/meta_unsupervised.json"
        check(sha(manifest_path) == MANIFEST_SHA, "release")
        manifest = read(manifest_path)
        folds = read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
        files = read(Path("results/conditional_tail/assets.json"))
        logs = {
            k: []
            for k in [
                "views",
                "inputs",
                "geometry",
                "objects",
                "population",
                "diagnostics",
                "fp",
                "operating",
                "regions",
            ]
        }
        cuts = (
            read(R / "thresholds.json")
            if stage in STAGES[2:]
            else {c: {} for c in folds}
        )
        fitfolder = (
            folder if stage == "fit" else ROOT / read(R / "fit-seal.json")["attempt"]
        )
        data = {}
        status = "PASS"
        cats = sorted(folds)
        with ThreadPoolExecutor(6) as pool:
            if stage == "fit":
                probes = []
                for c in cats:
                    g.check(True)
                    roles = folds[c]
                    samples, pos, order, audit = inventory(
                        c, roles, stage, roles["fit"], manifest
                    )
                    bank, pen, cachehash = historical(c, roles, pos, order)
                    old = load(c, stage, roles, files)[1][0, 0]
                    rec = probe(c, net, samples, pool, bank, pen, old)
                    rec.update(
                        identity=roles["fit"][0],
                        archive=audit["archive_sha256"],
                        cache=cachehash,
                        weights=sha(weights),
                    )
                    probes.append(rec)
                    save(folder / (c + "-probe.json"), rec)
                    print(c, rec, g.report(), flush=True)
                    del bank
                table(R / "probes.csv", probes)
                seconds = sum(x["read_s"] + x["R1_s"] + x["R2_s"] for x in probes) / 10
                budget = dict(
                    per_view_pair=seconds,
                    projected_seconds={
                        s: seconds * n * 12 * 1.5 + extra
                        for s, n, extra in zip(
                            STAGES,
                            [180, 60, 59, 699],
                            [g.seconds + 1800, 1800, 1800, 3600],
                        )
                    },
                    external_estimate=2 * 180 * 120 * 1024 * 768 * 2
                    + 2 * 998 * 12 * 1024 * 8
                    + 2**30,
                )
                save(R / "budget.json", budget)
                check(
                    all(
                        z["delta"] > 0
                        and z["feature_max"] <= 0.001
                        and z["cosine"] <= 2e-6
                        and max(z["new_t2"], z["cache_t2"]) <= 2e-6
                        for z in probes
                    ),
                    "BLOCKED_ASSET regression",
                )
                check(
                    all(
                        n < t
                        for n, t in zip(
                            budget["projected_seconds"].values(),
                            [28800, 14400, 14400, 72000],
                        )
                    )
                    and budget["external_estimate"]
                    < min(100 * 2**30, g.low - 30 * 2**30),
                    "BLOCKED_RESOURCE projection",
                )
            for i, c in enumerate(cats):
                g.check(True)
                roles = folds[c]
                ids, d, _, obj, target, err = load(c, stage, roles, files)
                samples, _, _, audit = inventory(c, roles, stage, ids, manifest)
                check(
                    (ids == roles["fit"])
                    if stage == "fit"
                    else set(ids).isdisjoint(roles["fit"]),
                    "LOO",
                )
                check(
                    len(ids)
                    == (
                        len(roles[stage])
                        if stage != "test"
                        else (69 if c == "Holder" else 70)
                    ),
                    "population",
                )
                pair = np.stack(
                    [
                        analyze_view(
                            c, j, net, samples, pool, folder, stage, fitfolder, g, logs
                        )
                        for j in range(12)
                    ],
                    axis=2,
                )
                check(pair.shape == (2, len(ids), 12, 1024), "layout")
                np.save(folder / (c + "-scores.npy"), pair)
                planes = [d, *pair]
                logs["inputs"].append(
                    dict(
                        category=c,
                        n=len(ids),
                        error=err,
                        images=len(ids) * 120,
                        refs=17 if stage == "fit" else 18,
                        source=audit["archive_sha256"],
                        ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                    )
                )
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
