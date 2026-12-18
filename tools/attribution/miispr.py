"""TASK-013. Offline inference and staged, paired endpoints."""

import io
import sys
import time
import resource
import shutil
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import torch
import numpy as np
from torchvision.transforms import functional as TF
from tools.attribution import resolution as old, miispr_math as mm
from tools.attribution.miispr_math import KEYS, pixels as resize
from tools.attribution.resolution import (
    read,
    rows,
    save,
    table,
    git,
    check,
    sha,
    textsha,
    rng,
    interval,
    flags,
    unit,
    timed,
    P,
    B,
    U,
    E,
)
from tools.attribution.vicr_inventory import MANIFEST_SHA
from tools.comprehensive.offline import enable_offline
from vicad_syn.models.backbone import FrozenBackbone

R = Path("results/multi_illumination_residual")
ROOT = E / "task-013"
STAGES = ["probe", "fit", "calibration", "development", "test"]


def gate(stage):
    head = git("rev-parse", "HEAD")
    cfg = read(R / "frozen.json")
    check(
        git("branch", "--show-current") == cfg["branch"]
        and not git("status", "--porcelain"),
        "branch or dirty",
    )
    check(
        git("rev-parse", f"HEAD~{3 + STAGES.index(stage)}") == cfg["initial_freeze"]
        and git("rev-parse", cfg["initial_freeze"] + "^") == cfg["parent"],
        "commit chain",
    )
    patch = read(R / "fit-binding.json")
    check(
        git("rev-parse", f"HEAD~{1 + STAGES.index(stage)}") == patch["parent"]
        and git("rev-parse", "HEAD:" + str(R / "fit-binding.json"))
        == git(
            "rev-parse",
            f"HEAD~{STAGES.index(stage)}:" + str(R / "fit-binding.json"),
        ),
        "fit binding",
    )
    repair = read(R / "recovery.json")
    check(
        git("rev-parse", f"HEAD~{STAGES.index(stage) - 2}") == repair["parent"]
        and git("rev-parse", "HEAD:" + str(R / "recovery.json"))
        == git(
            "rev-parse", f"HEAD~{STAGES.index(stage) - 3}:" + str(R / "recovery.json")
        ),
        "recovery",
    )
    for p, h in (cfg["bindings"] | patch["bindings"] | repair["bindings"]).items():
        check(git("rev-parse", "HEAD:" + p) == h, p)
    check(
        git("rev-parse", "HEAD:" + str(R / "frozen.json"))
        == git(
            "rev-parse", f"HEAD~{1 + STAGES.index(stage)}:" + str(R / "frozen.json")
        ),
        "changed config",
    )
    for i, prev in enumerate(STAGES[: STAGES.index(stage)]):
        p = R / (prev + "-seal.json")
        seal = read(p)
        check(
            git("rev-parse", "HEAD:" + str(p)) == git("hash-object", str(p))
            and seal["head"]
            == git(
                "rev-parse",
                f"HEAD~{STAGES.index(stage) - i + int(i == 0) + int(i < 3)}",
            )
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
        self.limit = dict(
            probe=28800, fit=28800, calibration=14400, development=14400, test=72000
        )[stage]
        if stage == "fit":
            self.start -= 120 + read(R / "probe-seal.json")["resources"]["seconds"]
        if stage == "probe":
            self.start -= 120  # conservative allowance for failed timing probe
        if stage == "development":
            self.start -= 9200  # includes failed attempt and USB stalls
        self.calls = 0
        self.low = 2**60
        self.check(True)

    def check(self, refresh=False):
        if refresh:
            self.size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        self.calls += 1
        self.low = min(self.low, shutil.disk_usage(ROOT.parent).free)
        self.peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        self.gpu = max(getattr(self, "earlier", 0), torch.cuda.max_memory_allocated())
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


def decode(pair):
    root, (name, size, h, w, height), side = pair
    b = (root / name).read_bytes()
    check(len(b) == size and hashlib.sha256(b).hexdigest() == h, "BLOCKED_ASSET RGB")
    with Image.open(io.BytesIO(b)) as im:
        check(im.size == (w, height) == (1024, 1024), "BLOCKED_ASSET size")
        x = im.convert("RGB")
        return tuple(
            TF.to_tensor(x.resize((d, d), Image.Resampling.BILINEAR))
            for d in ((448, side) if side else (448,))
        )


def images(pool, c, items, j, side):
    jobs = [
        (old.rgb_root(c), r, side) for row in items for r in row[10 * j : 10 * j + 10]
    ]
    return [torch.stack(z) for z in zip(*pool.map(decode, jobs))]


def encode(net, x, s, side=32):
    # Only tokens whose entire patch embedding window lies in the original frame.
    dx, dy = mm.PHASES[s]
    batch = 20 if side == 32 else 4
    v = torch.cat([old.encode(net, mm.shift(t, s)) for t in x.split(batch)])
    return v.view(-1, 10, side, side, 768)[:, :, : side - dy, : side - dx].contiguous()


def match(q, b, pen, loo=False, scale=1.0):
    n, lights, height, width, d = q.shape
    check(
        q.shape[1:] == b.shape[1:] and (not loo or (n == len(b) and n > 1)),
        "phase or role",
    )
    parts = []
    for start in range(0, lights, 2):
        left = q[:, start : start + 2].permute(1, 2, 3, 0, 4)
        right = b[:, start : start + 2].permute(1, 2, 3, 0, 4)
        best = left.new_full(left.shape[:-1], torch.inf)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                y = slice(max(0, -dy), min(height, height - dy))
                x = slice(max(0, -dx), min(width, width - dx))
                v = 2 - 2 * (
                    left[:, y, x]
                    @ right[
                        :, y.start + dy : y.stop + dy, x.start + dx : x.stop + dx
                    ].transpose(-1, -2)
                )
                if loo:
                    v.diagonal(dim1=-1, dim2=-2).fill_(torch.inf)
                best[:, y, x] = torch.minimum(
                    best[:, y, x],
                    v.amin(-1).clamp_min_(0) + pen * (dy * dy + dx * dx) / 4 * scale**2,
                )
        parts.append(best)
    lamps = torch.cat(parts)
    check(bool(lamps.isfinite().all()), "distance")
    return lamps.permute(3, 0, 1, 2).cpu().numpy(), lamps.mean(0).permute(
        2, 0, 1
    ).cpu().numpy()


def cache(c, j):
    k = f"{c}-{j}-R2.npy"
    seal = read(old.R / "fit-seal.json")
    v = seal["external"][k]
    data = (old.ROOT / seal["attempt"] / k).read_bytes()
    check(
        len(data) == v["bytes"] and hashlib.sha256(data).hexdigest() == v["sha256"],
        "BLOCKED_ASSET R2",
    )
    a = np.load(io.BytesIO(data))
    check(a.shape == (18, 10, 1024, 768) and a.dtype == np.float16, "cache")
    return torch.from_numpy(a).cuda().view(18, 10, 32, 32, 768)


def digest_tensor(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()


def penalty(x):
    return old.gamma(x.flatten(2, 3))


def stream_images(pool, c, items, j, side):
    check(side in (38, 40, 42), "token width")
    return images(pool, c, items, j, side * 14)


def stream(net, pool, c, j, refs, queries, side, stage, recipe, g, logs):
    fit = stage == "fit"
    t = time.monotonic()
    if stage == "development" and c in ("Bird", "Car", "Cube", "Dice", "Doll"):
        path = ROOT / "development3" / f"{c}-{j}-lights.npz"
        check(
            sha(path) == read(R / "recovery.json")["sealed"][path.name], "partial hash"
        )
        with np.load(path) as f:
            lamps = [f[str(k)] for k in range(5)]
        return [
            (
                x,
                torch.from_numpy(x)
                .cuda()
                .permute(1, 2, 3, 0)
                .contiguous()
                .mean(0)
                .permute(2, 0, 1)
                .cpu()
                .numpy(),
            )
            for x in lamps
        ]
    refimgs = stream_images(pool, c, refs, j, side)
    banks = []
    records = []
    for s in range(5):
        g.check()

        def build():
            if s == 0:
                return (
                    encode(net, refimgs[0], 0)
                    if stage in ("development", "test")
                    else cache(c, j)
                )
            if s == 4:
                return encode(net, refimgs[1], 0, side)
            return encode(net, refimgs[0], s)

        buf, secs = timed(build)
        digest = digest_tensor(buf)
        if fit:
            pen = penalty(unit(buf))
            if s == 0:
                prior = next(
                    float(z["gamma"])
                    for z in rows(old.R / "fit-views.csv")
                    if z["method"] == "R2"
                    and z["category"] == c
                    and int(z["view"]) == j
                )
                check(abs(pen - prior) < 1e-7, "gamma")
                pen = prior
            recipe["bank"].append(dict(sha256=digest, gamma=pen))
        else:
            check(
                digest == recipe["bank"][s]["sha256"], "BLOCKED_ASSET regenerated bank"
            )
            pen = recipe["bank"][s]["gamma"]
        banks.append(buf.cpu())
        del buf
        records.append(
            dict(
                category=c,
                view=j,
                phase=s,
                gamma=pen,
                reference_s=secs,
                reference_bytes=banks[-1].numel() * 2,
                ref_hash=digest,
                forward_s=0.0,
                match_s=0.0,
            )
        )
    refimgs = None
    ref_s = time.monotonic() - t
    t = time.monotonic()
    results = [[] for _ in range(5)]
    for a in range(0, len(queries), 18 if fit else 2):
        g.check()
        if not fit:
            imgs = stream_images(pool, c, queries[a : a + 2], j, side)
        for s, bank in enumerate(banks):
            b = unit(bank.cuda())
            if fit:
                q = b
            else:
                query, secs = timed(
                    lambda: encode(
                        net, imgs[1 if s == 4 else 0], s % 4, side if s == 4 else 32
                    )
                )
                records[s]["forward_s"] += secs
                q = unit(query)
                del query
            pair, secs = timed(
                lambda left=q, right=b: match(
                    left, right, records[s]["gamma"], fit, 32 / side if s == 4 else 1
                )
            )
            results[s].append(pair)
            records[s]["match_s"] += secs
            del b, q
            g.check()
    for row in records:
        row.update(view_ref_wall_s=ref_s, view_query_wall_s=time.monotonic() - t)
    logs["cost"].extend(records)
    return [
        (np.concatenate([u[0] for u in parts]), np.concatenate([u[1] for u in parts]))
        for parts in results
    ]


def subset_run(net, x, bank, pen, group):
    base, avg = match(unit(encode(net, x, 0)), unit(bank[0]), pen[0])
    out = mm.lift(avg)
    pred = mm.lift(base)
    for s, r in enumerate(group, 1):
        q = unit(
            old.encode(net, mm.shift(x[r], s)).view(1, len(r), 32, 32, 768)[
                :, :, : bank[s].shape[2], : bank[s].shape[3]
            ]
        )
        lamps, _ = match(q, unit(bank[s]), pen[s])
        out[..., *mm.slot(s)] += (lamps - pred[:, r, *mm.slot(s)]).mean(1)
    return resize(out.reshape(1, 1, -1))


def probe(net, pool, c, refs, g):
    # First fit object queried against the other 17. No query in the bank.
    x, io_s = timed(lambda: images(pool, c, refs, 0, 560)[0])
    bank0, cache_s = timed(lambda: cache(c, 0))
    b, avg = match(unit(bank0), unit(bank0), penalty(unit(bank0)), True)
    chosen = mm.validate(mm.design(b, 0, 0))[1]
    del b, avg, bank0
    stats = dict(io_s=io_s, cache_s=cache_s, large={})

    def bankset():
        z = [encode(net, x[10:], 0)]
        for s, r in enumerate(chosen, 1):
            dx, dy = mm.PHASES[s]
            v = mm.shift(x[10:].view(17, 10, 3, 448, 448)[:, r].flatten(0, 1), s)
            f = torch.cat([old.encode(net, t) for t in v.split(20)])
            z.append(
                f.view(17, len(r), 32, 32, 768)[:, :, : 32 - dy, : 32 - dx].contiguous()
            )
        return z

    bank, stats["m5_ref_s"] = timed(bankset)
    # Reference-only timing uses 17. Lock the operational scales on the complete 18.
    bank_hold = [a.cpu() for a in bank]
    bank = None
    pen = [penalty(unit(encode(net, x, s))) for s in range(4)]
    bank = [a.cuda() for a in bank_hold]
    del bank_hold

    def deploy():
        # Includes hash, decode, preprocess, both forwards and interpolation.
        query = torch.stack(
            list(
                pool.map(
                    lambda pair: decode(pair)[0],
                    [(old.rgb_root(c), item, 0) for item in refs[0][:10]],
                )
            )
        )
        return subset_run(net, query, bank, pen, chosen)

    earlier = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _, stats["m5_wall_s"] = timed(deploy)
    stats["m5_peak"] = torch.cuda.max_memory_allocated()
    g.earlier = earlier
    _, stats["m5_query_s"] = timed(lambda: subset_run(net, x[:10], bank, pen, chosen))
    stats["m5_bytes"] = sum(a.numel() * 2 for a in bank)
    bank = None
    g.check(True)
    for side in [38, 40, 42]:
        z = images(pool, c, refs, 0, side * 14)[1]
        bank, secs = timed(lambda: encode(net, z[10:], 0, side))
        pen0 = penalty(unit(bank))
        _, qtime = timed(
            lambda: match(
                unit(encode(net, z[:10], 0, side)), unit(bank), pen0, scale=32 / side
            )
        )
        stats["large"][side] = dict(ref=secs, query=qtime)
        bank = z = None
        g.check()
    side = min(
        stats["large"],
        key=lambda a: (abs(stats["large"][a]["query"] - stats["m5_query_s"]), a),
    )
    stats["side"] = side
    ref = 0
    query = 0
    for s in range(4):
        bank, secs = timed(lambda: encode(net, x[10:], s))
        pen0 = penalty(unit(bank))
        _, qs = timed(lambda: match(unit(encode(net, x[:10], s)), unit(bank), pen0))
        bank = None
        ref += secs
        query += qs
        g.check()

    def wall(full):
        query = torch.stack(
            [
                a[0]
                for a in pool.map(
                    decode, [(old.rgb_root(c), item, 0) for item in refs[0][:10]]
                )
            ]
        )
        parts = [
            match(unit(encode(net, query, u)), unit(buf), pen[u])[1]
            for u, buf in enumerate(banks)
        ]
        if not full:
            return resize(parts[0].reshape(1, 1, -1))
        v = np.empty((1, 63, 63), np.float32)
        for u, a in enumerate(parts):
            v[..., *mm.slot(u)] = a
        return resize(v.reshape(1, 1, -1))

    banks = []
    for phase in range(4):
        banks.append(encode(net, x[10:], phase))
        if phase in (0, 3):
            name = "m0" if phase == 0 else "m1"
            g.check()
            g.earlier = g.gpu
            torch.cuda.reset_peak_memory_stats()
            _, stats[name + "_wall_s"] = timed(lambda: wall(bool(phase)))
            stats[name + "_peak"] = torch.cuda.max_memory_allocated()
    stats["m1_bytes"] = 17 * 10 * 3969 * 768 * 2
    stats.update(m1_ref_s=ref, m1_query_s=query, peak=g.report())
    common = (io_s + cache_s + ref + stats["large"][side]["ref"]) * 120
    query_s = io_s / 18 + query + stats["large"][side]["query"]
    stats["estimates"] = {
        k: common * 1.25 + query_s * n * 12 * 1.25 + extra
        for k, n, extra in zip(STAGES[1:], [0, 60, 59, 699], [1800, 900, 900, 3000])
    }
    return stats


def diagnostics(c, j, ids, pair, recipe, folder, logs):
    base, avg = pair[0]
    rnd, bal, cyc = mm.validate(recipe["design"])
    ys = [a[0] for a in pair[1:4]]
    maps = mm.reconstruct(base, avg, ys, recipe["design"]) + [pair[4][1]]
    b = mm.lift(base)
    for s, y in enumerate(ys, 1):
        z = b[..., *mm.slot(s)]
        res = y - z
        stats = mm.stats(y, z, cyc[s - 1], rnd[s - 1], bal[s - 1])
        np.save(
            folder / f"{c}-{j}-{s}-node.npy",
            np.stack(list(stats.values())).astype(np.float32),
        )
        for k, ident in enumerate(ids):
            logs["variance"].append(
                dict(
                    category=c,
                    identity=ident,
                    view=j,
                    phase=s,
                    **{name: a[k].mean() for name, a in stats.items()},
                )
            )
        for k in range(10):
            v = res[:, k]
            logs["lamp"].append(
                dict(
                    category=c,
                    view=j,
                    phase=s,
                    lamp=k + 1,
                    mean=v.mean(),
                    sd=v.std(),
                    p05=np.quantile(v, 0.05),
                    p95=np.quantile(v, 0.95),
                    rmse=np.sqrt((v**2).mean()),
                )
            )
        for row in mm.sparse(y, recipe["high"], cyc[s - 1], rnd[s - 1], bal[s - 1]):
            logs["sparse"].append(dict(category=c, view=j, phase=s, **row))
    return [v.reshape(len(ids), -1) for v in maps]


def variances(logs, stage):
    raw = logs.pop("variance")
    keys = list(raw[0])[4:]
    ids = {}
    for v in raw:
        ids.setdefault((v["category"], v["phase"], v["identity"]), []).append(
            [v[k] for k in keys]
        )
    objects = []
    by = {}
    for (c, s, i), parts in ids.items():
        v = np.mean(parts, 0)
        objects.append(dict(category=c, phase=s, identity=i, **dict(zip(keys, v))))
        by.setdefault(c, {}).setdefault(i, []).append(v)
    logs["var-objects"] = objects
    blocks = []
    for i, (c, vals) in enumerate(by.items()):
        a = np.array(list(vals.values()))
        gen = rng(420131, i)
        if stage == "test":
            labels = np.array(
                [
                    int(v["label"])
                    for v in logs["objects"]
                    if v["category"] == c and v["method"] == "M0"
                ]
            )
            from tools.attribution.p2_metrics import bootstrap_weights

            w = bootstrap_weights(labels, gen, 10000)
        else:
            w = gen.multinomial(len(a), [1 / len(a)] * len(a), 10000)
        draws = (
            np.vstack([np.ones(len(a)), w]) @ a.reshape(len(a), -1) / len(a)
        ).reshape(-1, 3, len(keys))
        blocks.append(draws)
    result = []
    for c, v in zip([*by, "macro"], blocks + [np.mean(blocks, 0)]):
        for s in [1, 2, 3, 0]:
            x = v[:, s - 1] if s else v.mean(1)
            for name, num, den in [
                ("M4/M3", "cv", "direct"),
                ("M5/M3", "balanced_cv", "direct"),
                ("M5/M4", "balanced_cv", "cv"),
                ("M5/within", "balanced_cv", "balanced_direct"),
                ("realized", "m5", "m3"),
            ]:
                ratio = x[:, keys.index(num)] / x[:, keys.index(den)]
                lo, hi = interval(ratio)
                result.append(
                    dict(
                        category=c,
                        phase=s,
                        comparison=name,
                        ratio=ratio[0],
                        low=lo,
                        high=hi,
                        **dict(zip(keys, x[0])),
                    )
                )
    logs["variance"] = result
    return {
        z["comparison"]: z
        for z in result
        if z["category"] == "macro" and not z["phase"]
    }


def normal(c, phase, ids, planes, obj, logs, cuts, g):
    prior = [
        z
        for z in rows(old.R / (phase + "-objects.csv"))
        if z["category"] == c and z["method"] == "R2"
    ]
    cut = read(B / "thresholds.json")[c][0]["object"]
    check(
        ids == [z["identity"] for z in prior]
        and np.array_equal(obj, [float(z["object_score"]) for z in prior])
        and np.array_equal(obj > cut, [int(z["trigger"]) for z in prior]),
        "R0",
    )
    data = []
    for k, x in zip(KEYS, planes):
        g.check()
        q = np.quantile(x.reshape(len(x), -1), 0.99, axis=1, method="higher")
        if phase == "calibration":
            cuts[c][k] = dict(
                patch=q.max(),
                sources=[ids[i] for i in np.where(q == q.max())[0]],
                equal=int((x == q.max()).sum()),
            )
        t = cuts[c][k]["patch"]
        if k == "M0":
            check(
                t == read(old.R / "thresholds.json")[c]["R2"]["patch"], "R2 threshold"
            )
        f = x > t
        pix = resize(x) > t
        if k == "M0":
            base = pix
        for u, ident in enumerate(ids):
            logs["objects"].append(
                dict(
                    category=c,
                    method=k,
                    identity=ident,
                    trigger=int(obj[u] > cut),
                    score=obj[u],
                    cut=cut,
                    threshold=t,
                    p99=q[u],
                    cells=f[u].size,
                    count=int(f[u].sum()),
                    pixels=int(pix[u].sum()),
                    added=int((pix[u] & ~base[u]).sum()),
                    cleared=int((base[u] & ~pix[u]).sum()),
                )
            )
        data.append(np.column_stack([f.mean((1, 2)), pix.mean((1, 2, 3)), obj > cut]))
        g.check()
    return np.stack(data, 1)


def normal_summary(data, stage, logs, folder):
    blocks = []
    for i, (c, v) in enumerate(data.items()):
        n = len(v)
        w = (
            rng(420122, i).multinomial(n, [1 / n] * n, 10000)
            if stage == "development"
            else np.empty((0, n))
        )
        if len(w):
            np.save(folder / (c + "-weights.npy"), w)
        blocks.append(
            (np.vstack([np.ones(n), w]) @ v.reshape(n, -1) / n).reshape(
                -1, len(KEYS), 3
            )
        )
    out = []
    for c, a in zip([*data, "macro"], blocks + [np.mean(blocks, 0)]):
        for i, k in enumerate(KEYS):
            for j, metric in enumerate(["patch", "pixel", "object"]):
                diff = a[:, i, j] - a[:, 0, j]
                lo, hi = interval(diff) if len(diff) > 1 else (None, None)
                out.append(
                    dict(
                        category=c,
                        method=k,
                        metric=metric,
                        point=a[0, i, j],
                        delta=diff[0],
                        low=lo,
                        high=hi,
                    )
                )
    logs["risk"] = out
    if stage == "development" and any(
        z["category"] == "macro"
        and z["method"] in ("M1", "M5")
        and z["metric"] == "pixel"
        and z["high"] > 0.001
        for z in out
    ):
        return "STOP_MIISPR_NORMAL_RISK"
    return "PASS"


def decision(data, logs, var):
    a = np.stack(list(data.values()))
    out = []
    for c, arr in zip([*data, "macro"], [*a, a.mean(0)]):
        for j, metric in enumerate(
            ["AP", "pro30", "pro05", "pixel", "patch", "rejection"]
        ):
            for k, h in [(i, None) for i in range(len(KEYS))] + [
                (1, 0),
                (5, 0),
                (5, 2),
                (4, 3),
                (5, 4),
                (5, 1),
                (5, 6),
                (2, 0),
            ]:
                diff = arr[:, k, j] if h is None else arr[:, k, j] - arr[:, h, j]
                lo, hi = interval(diff)
                low, high = interval(diff, 0.0125)
                wins = (
                    None
                    if h is None or c != "macro"
                    else int((a[:, 0, k, j] > a[:, 0, h, j]).sum())
                )
                out.append(
                    dict(
                        category=c,
                        metric=metric,
                        method=KEYS[k] if h is None else KEYS[k] + "-" + KEYS[h],
                        point=diff[0],
                        low=lo,
                        high=hi,
                        lower975=low,
                        upper975=high,
                        wins=wins,
                    )
                )
    logs["effects"] = out
    z = {(v["method"], v["metric"]): v for v in out if v["category"] == "macro"}
    if z["M1-M0", "AP"]["point"] < 0.005:
        return "STOP_MIISPR_PHASE"
    for k, t in [("M5-M0", 0.005), ("M5-M2", 0.002)]:
        v = z[k, "AP"]
        if v["point"] < t or v["wins"] < 7 or v["lower975"] <= 0:
            return "STOP_MIISPR_AP"
    if (
        any(z["M5-M0", m]["low"] < -0.01 for m in ("pro30", "pro05"))
        or z["M5-M0", "pixel"]["high"] > 0.001
    ):
        return "STOP_MIISPR_GUARDRAIL"
    if (
        any(var[k]["high"] >= 1 for k in ["M4/M3", "M5/M3", "M5/M4", "M5/within"])
        or var["realized"]["ratio"] >= 1
    ):
        return "STOP_MIISPR_MECHANISM"
    return "GO_MIISPR_EXPLORATORY"


def evaluation(c, ids, planes, obj, target, cuts, folder, g, logs, i):
    from tools.attribution import decoupled as de, readout as r
    from tools.attribution import ap_diagnosis as ap, p2_metrics as p2

    from sklearn.metrics import roc_auc_score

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
            oauc=roc_auc_score(y, obj),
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
                        empty=int(vals[2]),
                        empty_rate=vals[2] / sizes[2],
                    )
                )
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
        patch = (a > threshold).mean((1, 2))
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
        if k == "M0":
            rec = rows(old.R / "test-effects.csv")
            error = abs(
                float(
                    next(
                        a["point"]
                        for a in rec
                        if a["category"] == c
                        and a["method"] == "R2"
                        and a["metric"] == "AP"
                    )
                )
                - values[0, 0]
            )
            check(error <= 1e-7, "BLOCKED_BASELINE_REGRESSION")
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


@torch.inference_mode()
def main(stage, attempt):
    enable_offline()
    check(stage in STAGES and attempt.isalnum(), "arguments")
    folder = ROOT / attempt
    folder.mkdir(parents=True)
    before = set(R.iterdir())
    g = Guard(stage)
    head = git("rev-parse", "HEAD")
    try:
        check(head == gate(stage), "head")
        cfg = read(old.R / "frozen.json")
        torch.manual_seed(mm.SEED)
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
            "BLOCKED_ASSET upstream",
        )
        for p, h in cfg["source"].items():
            check(sha(U / p) == h, p)
        net = (
            FrozenBackbone(U.parent / "weights" / cfg["backbone"], cfg)
            .cuda()
            .encoder.eval()
        )
        conv = net.patch_embed.proj
        check(
            conv.kernel_size == conv.stride == (14, 14)
            and conv.padding == (0, 0)
            and not net.interpolate_antialias
            and net.interpolate_offset == 0.1
            and not any(z.requires_grad for z in net.parameters()),
            "BLOCKED_PHASE_GEOMETRY",
        )
        m = E / "task-002-stage2/jsons/meta_unsupervised.json"
        check(sha(m) == MANIFEST_SHA, "BLOCKED_ASSET manifest")
        manifest = read(m)
        folds = read(Path("results/mechanism_audit/frozen-splits.json"))["folds"]
        files = read(Path("results/conditional_tail/assets.json"))
        logs = {
            k: []
            for k in [
                "objects",
                "cost",
                "geometry",
                "population",
                "diagnostics",
                "near",
                "fp",
                "operating",
                "regions",
                "border",
                "lamp",
                "variance",
                "sparse",
                "binding",
            ]
        }
        cuts = (
            read(R / "thresholds.json")
            if stage in ("test", "development")
            else {c: {} for c in folds}
        )
        data = {}
        status = "PASS"
        fit = stage == "fit"
        with ThreadPoolExecutor(6) as pool:
            if stage == "probe":
                c = "Bird"
                refs = old.inventory(c, folds[c], "fit", folds[c]["fit"], manifest)[0]
                budget = probe(net, pool, c, refs, g)
                save(R / "budget.json", budget)
                if (
                    any(
                        n > t
                        for n, t in zip(
                            budget["estimates"].values(),
                            [28800 - g.seconds, 14400, 14400, 72000],
                        )
                    )
                    or g.low < 40 * 2**30
                ):
                    status = "BLOCKED_RESOURCE"
            else:
                side = read(R / "budget.json")["side"]
                for i, c in enumerate(sorted(folds)):
                    g.check(True)
                    roles = folds[c]
                    refs = old.inventory(c, roles, "fit", roles["fit"], manifest)[0]
                    ids, _, _, obj, target, err = old.load(c, stage, roles, files)
                    check(
                        len(refs) == 18
                        and (
                            ids == roles["fit"]
                            if fit
                            else set(roles["fit"]).isdisjoint(ids)
                        ),
                        "LOO",
                    )
                    query = old.inventory(c, roles, stage, ids, manifest)[0]
                    prior = read(old.R / (stage + "-seal.json"))
                    key = c + "-scores.npy"
                    src = old.ROOT / prior["attempt"] / key
                    check(sha(src) == prior["external"][key]["sha256"], "prior scores")
                    expected = np.load(src)[1]
                    plans = [] if fit else read(R / (c + "-design.json"))
                    views = []
                    for j in range(12):
                        g.check(True)
                        recipe = dict(bank=[]) if fit else plans[j]
                        pair = stream(
                            net, pool, c, j, refs, query, side, stage, recipe, g, logs
                        )
                        base, avg = pair[0]
                        delta = abs(avg.reshape(len(ids), -1) - expected[:, j]).max()
                        check(delta <= 2e-6, "BLOCKED_BASELINE_REGRESSION scores")
                        if fit:
                            recipe.update(
                                design=mm.design(base, i, j),
                                high=float(np.quantile(base, 0.99, method="higher")),
                            )
                            plans.append(recipe)
                        np.savez(
                            folder / f"{c}-{j}-lights.npz",
                            **{str(u): v[0] for u, v in enumerate(pair)},
                        )
                        views.append(diagnostics(c, j, ids, pair, recipe, folder, logs))
                        logs["binding"].append(
                            dict(
                                category=c,
                                view=j,
                                n=len(ids),
                                error=delta,
                                ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                                source=recipe["bank"][0]["sha256"],
                            )
                        )
                        print(stage, c, j, g.report(), flush=True)
                    if fit:
                        save(R / (c + "-design.json"), plans)
                    planes = [np.stack(a, 1) for a in zip(*views)]
                    check(all(np.isfinite(a).all() for a in planes), "nonfinite")
                    np.savez(folder / (c + "-native.npz"), **dict(zip(KEYS, planes)))
                    if stage == "development" and c in (
                        "Bird",
                        "Car",
                        "Cube",
                        "Dice",
                        "Doll",
                    ):
                        path = ROOT / "development3" / (c + "-native.npz")
                        check(
                            sha(path) == read(R / "recovery.json")["sealed"][path.name],
                            "prior",
                        )
                        with np.load(path) as partial:
                            for k, a in zip(KEYS, planes):
                                check(np.array_equal(a, partial[k]), "recovery " + k)
                    if stage == "test":
                        data[c] = evaluation(
                            c, ids, planes, obj, target, cuts, folder, g, logs, i
                        )
                    elif not fit:
                        data[c] = normal(c, stage, ids, planes, obj, logs, cuts, g)
                    del views, planes, target
                    g.check(True)
                var = variances(logs, stage)
                if stage == "calibration":
                    save(R / "thresholds.json", cuts)
                if stage in ("calibration", "development"):
                    status = normal_summary(data, stage, logs, folder)
                    if (
                        stage == "development"
                        and status == "PASS"
                        and min(var["M4/M3"]["ratio"], var["M5/M3"]["ratio"]) >= 1
                    ):
                        status = "STOP_MIISPR_MECHANISM"
                if stage == "test":
                    status = decision(data, logs, var)
        for k, v in logs.items():
            if v:
                if len(v) > 2500:
                    for c in folds:
                        table(
                            R / f"{stage}-{k}-{c}.csv",
                            [z for z in v if z["category"] == c],
                        )
                else:
                    table(R / f"{stage}-{k}.csv", v)
        check(git("rev-parse", "HEAD") == head, "drift")
        seal = dict(
            head=head,
            attempt=attempt,
            config=textsha(R / "frozen.json"),
            stage=stage,
            status=status,
            outputs={p.name: textsha(p) for p in set(R.iterdir()) - before},
            external={
                p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                for p in folder.iterdir()
            },
            resources=g.report(),
            gpu=torch.cuda.get_device_name(),
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
        )
        save(R / (stage + "-seal.json"), seal)
        print(status, g.report())
    except Exception as e:
        save(
            folder / "failure.json",
            dict(head=head, stage=stage, error=repr(e), resources=vars(g)),
        )
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
