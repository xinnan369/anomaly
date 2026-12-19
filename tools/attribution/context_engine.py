"""Stage-local archive replay and matching. Never consumes labels or thresholds."""

from collections import defaultdict
from time import perf_counter

import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from . import resolution as old, miispr as prev, miispr_math as mm
from . import connected_reconstruction as f, context_math as cm
from .resolution import read, rows, sha, unit
from .fixed_area_math import require, average
from .connected_reconstruction import ASSET, REG, ERR, H
from .vicr_inventory import MANIFEST_SHA
from vicad_syn.models.backbone import FrozenBackbone

DIAG = ("m", "g", "hard_gap", "zero", "nearzero", "identity", "shift")
GROUPS = [list(range(10))]


def timer():
    torch.cuda.synchronize()
    return perf_counter()


def initialize(cfg, logs):
    torch.manual_seed(420180)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    conf = read(old.R / "frozen.json")
    up = cfg.upstream.resolve()
    sys.path.insert(0, str(up))
    require(
        subprocess.check_output([cfg.source_git, "-C", str(up), "rev-parse", "HEAD"])
        .decode()
        .strip()
        == conf["upstream"],
        ASSET + " upstream",
    )
    for name, d in conf["source"].items():
        require(sha(up / name) == d, ASSET + " source")
    weights = cfg.weights / conf["backbone"]
    for role, p, h in [
        ("backbone", weights, conf["backbone_sha256"]),
        ("manifest", cfg.meta, MANIFEST_SHA),
    ]:
        require(sha(p) == h, ASSET + " " + role)
        logs["assets"].append(
            dict(role=role, name=p.name, bytes=p.stat().st_size, sha256=h)
        )
    net = FrozenBackbone(weights, conf).cuda().encoder.eval()
    conv = net.patch_embed.proj
    require(
        conf["block"] == 8
        and conv.kernel_size == conv.stride == (14, 14)
        and conv.padding == (0, 0)
        and not net.interpolate_antialias
        and net.interpolate_offset == 0.1
        and not any(p.requires_grad for p in net.parameters()),
        ASSET,
    )
    old.INV = cfg.inventory
    return net, read(cfg.meta)


def validate_groups(design, assigned, c, j):
    groups = mm.validate(design)[0]
    lines = [
        z
        for z in assigned
        if z["category"] == c and int(z["view_index"]) == j and z["method"] == "M234"
    ]
    require(
        [z["phase"] for z in lines] == list("hvd")
        and all(
            np.array_equal(np.array(r["lamps"].split(), int) - 1, g)
            for r, g in zip(lines, groups)
        ),
        ASSET + " lamp order",
    )
    return [np.arange(10), *groups]


def id_check(ids, expected):
    require(
        len(ids) == len(set(ids))
        and hashlib.sha256("\n".join(ids).encode()).hexdigest() == expected,
        ASSET + " identity",
    )


def pictures(root, items, j, pool):
    jobs = [(root, x, 0) for r in items for x in r[j * 10 : j * 10 + 10]]
    out = torch.empty(len(jobs), 3, 448, 448)
    for a in range(0, len(jobs), 32):
        for b, (image,) in enumerate(pool.map(prev.decode, jobs[a : a + 32])):
            out[a + b].copy_(image)
    return out.view(len(items), 10, 3, 448, 448)


def encode(net, imgs, s, group, record):
    dx, dy = mm.PHASES[s]
    x = imgs.flatten(0, 1) if len(group) == 10 else imgs[:, group].flatten(0, 1)
    pieces = []
    for batch in x.split(20):
        record["calls"] += 1
        record["images"] += len(batch)
        pieces.append(old.encode(net, mm.shift(batch, s)))
    return (
        torch.cat(pieces)
        .view(len(imgs), len(group), 32, 32, 768)[:, :, : 32 - dy, : 32 - dx]
        .contiguous()
    )


def reference(c, j, imgs, net, plan, groups, cost, cfg, stage, logs):
    result = []
    for s, group in enumerate(groups):
        t = timer()
        rec = defaultdict(int)
        if stage == "fit" and s == 0:
            seal = read(old.R / "fit-seal.json")
            key = f"{c}-{j}-R2.npy"
            path = f.verified(
                cfg.cache, Path(seal["attempt"]) / key, seal["external"][key], logs
            )
            logs["inputs"][-1]["logical_root"] = "cache"
            b = torch.from_numpy(np.load(path)).cuda().view(18, 10, 32, 32, 768)
        else:
            b = encode(net, imgs, s, np.arange(10), rec)
        h = prev.digest_tensor(b)
        gamma = plan["bank"][s]["gamma"]
        require(
            h == plan["bank"][s]["sha256"] and b.dtype == torch.float16,
            ASSET + " reference",
        )
        actual = prev.penalty(unit(b))
        require(abs(actual - gamma) < 1e-7, REG + " gamma")
        result.append(b[:, group].contiguous())
        cost["reference_s"] += timer() - t
        cost["ref_images"] += rec["images"]
        cost["ref_calls"] += rec["calls"]
        logs["bank"].append(
            dict(
                category=c,
                view=j,
                phase=s,
                sha256=h,
                gamma=gamma,
                actual=actual,
                lamps=" ".join(str(x + 1) for x in group),
            )
        )
        del b
    return result


def metric(probe, bank, gamma, s, offset, fit, cost, baseline=False):
    t = timer()
    query = unit(probe)
    ref = unit(bank)
    d = cm.distances(query, ref)
    cost["match_s"] += timer() - t
    t = timer()
    results = []
    for i, vol in enumerate(d):
        z = cm.eligible(vol, offset + i if fit else None)
        if baseline:
            valid, _ = cm.geometry(*z.shape[1:3], z.device)
            pen = z.new_tensor([gamma * (dy * dy + dx * dx) / 4 for dy, dx in cm.OFF])
            x = (z + pen).masked_fill_(~valid, torch.inf).flatten(-2).amin(-1)
            results.append(x)
        else:
            results.append(cm.reduce_one(z, gamma, full=baseline is None))
    if baseline is None:
        result = {
            k: torch.stack([z[k] for z in results]).cpu().numpy() for k in results[0]
        }
    else:
        result = torch.stack(results).cpu().numpy()
    cost["reduce_s" if baseline else "context_s"] += timer() - t
    return result


def benchmark(c, j, img, banks, plan, groups, net, logs, bench, g):
    # Cold reference construction and file reads excluded. One warm-up per method.
    for repeat in range(-1, 10):
        for baseline in [True, False] if repeat % 2 == 0 else [False, True]:
            g.check()
            method = "Pn" if baseline else "X"
            cost = defaultdict(float)
            start = timer()
            result = []
            anchor = None
            for s, group in enumerate(groups):
                t = timer()
                buf = encode(net, img, s, group, cost)
                cost["encode_s"] += timer() - t
                if baseline:
                    part = metric(
                        buf, banks[s], plan["bank"][s]["gamma"], s, 0, True, cost, True
                    )
                    if s == 0:
                        anchor = mm.pixels(part.mean(1).reshape(1, -1))
                else:
                    # X needs m on the base phase. Compute both from one distance volume.
                    t = timer()
                    vol = cm.eligible(cm.distances(unit(buf), unit(banks[s]))[0], 0)
                    cost["match_s"] += timer() - t
                    t = timer()
                    gamma = plan["bank"][s]["gamma"]
                    D, C, _, _, valid, _ = cm.costs(vol, gamma)
                    m = cm.lexmin(D)[0]
                    gap = cm.conflict(D.double() - m[..., None, None], C, valid)[0]
                    part = (m + gap).float()[None].cpu().numpy()
                    if s == 0:
                        anchor = mm.pixels(m.cpu().numpy().mean(0).reshape(1, -1))
                    cost["context_s"] += timer() - t
                    del D, C, vol
                result.append(part)
            t = timer()
            raw = cm.readout(result, groups[1:])[1]
            cost["readout_s"] += timer() - t
            if repeat >= 0:
                bench[repeat, method].append((anchor[0], raw[0]))
                sort = 0
                if j == 11:
                    t = timer()
                    a, b = map(np.stack, zip(*bench[repeat, method]))
                    cm.transfer(a, b)
                    sort = timer() - t
                require(cost["images"] == 20, ERR)
                logs["timing"].append(
                    dict(
                        category=c,
                        view=j,
                        repeat=repeat,
                        method=method,
                        seconds=timer() - start,
                        transfer=sort,
                        **cost,
                    )
                )


def diagnostic(c, j, s, v, hist, logs):
    n, l, h, w = v["m"].shape
    valid, num = cm.geometry(h, w, torch.device("cpu"))
    support = num[valid].numpy().astype(int)
    v.update(zero=v["g"] == 0, nearzero=v["g"] <= 1e-8)
    edge = np.ones((h, w), bool)
    edge[3:-3, 3:-3] = False
    for mode, sel in [("border", edge), ("inner", ~edge)]:
        mask = sel[None, :, :, None, None]
        counts = np.bincount(num.numpy()[valid.numpy() & mask].astype(int), minlength=9)
        logs["support"].append(
            dict(
                category=c,
                view=j,
                phase=s,
                zone=mode,
                lamps=l,
                positions=int(sel.sum() * n * l),
                support=" ".join(map(str, counts)),
                **{k: float(a[..., sel].mean()) for k, a in v.items()},
            )
        )
    require(support.min() > 0, ERR)
    error = abs(hist - v["m"])
    logs["error"].append(
        dict(
            category=c,
            view=j,
            phase=s,
            n=error.size,
            maximum=float(error.max()),
            mean=float(error.mean(dtype=float)),
            p50=float(np.median(error)),
            p99=float(np.quantile(error, 0.99)),
        )
    )
    require(error.max() <= 2e-4, REG + " lamp")
    return float(v["g"].max())


def process(c, j, net, banks, imgs, plan, groups, stage, raw, seal, logs, g, ids):
    fit = stage == "fit"
    n = len(ids)
    cost = defaultdict(float)
    t = timer()
    with np.load(f.source(seal, f"{c}-{j}-lights.npz", logs)) as z:
        require(z.files == list("01234"), ASSET)
        hist = [z[str(s)] for s in range(4)]
    if fit:
        require(
            float(np.quantile(hist[0], 0.99, method="higher")) == plan["high"],
            REG + " P99",
        )
    avg = raw["A"][:, j].reshape(n, 32, 32)
    b = average(avg, hist[1:], groups[1:])
    e0 = float(abs(avg - hist[0].mean(1)).max())
    e1 = float(abs(b.reshape(n, -1) - raw["B"][:, j]).max())
    require(max(e0, e1) <= 2e-6, REG + " native")
    e2 = 0.0
    historical = mm.pixels(raw["B"][:, j])
    for i in range(n):
        x, y = f.q.paired_readout(hist[0][i], tuple(z[i] for z in hist[1:]), groups[1:])
        e2 = max(
            e2,
            float(
                abs(
                    (x.sum(0, dtype=float) + y.sum(0, dtype=float)) / 20 - historical[i]
                ).max()
            ),
        )
    require(e2 <= 1e-5, REG + " 20-image readout")
    cost["replay_s"] = timer() - t
    phases = []
    peak = 0.0
    for s, group in enumerate(groups):
        g.check()
        t = timer()
        q = banks[s] if fit else encode(net, imgs, s, group, cost)
        cost["encoding_s"] += timer() - t
        gamma = plan["bank"][s]["gamma"]
        pieces = []
        for i in range(0, n, 2):
            g.check()
            part = metric(q[i : i + 2], banks[s], gamma, s, i, fit, cost, None)
            pieces.append(part)
        v = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
        t = timer()
        historical_match = np.concatenate(
            [
                prev.match(unit(piece), unit(banks[s]), gamma, fit)[0]
                for piece in q.split(n if fit else 2)
            ]
        )
        diff = float(abs(historical_match - v["m"]).max())
        cost["independent_match_s"] += timer() - t
        require(diff <= 2e-6, REG + " same features")
        peak = max(peak, diagnostic(c, j, s, v, hist[s][:, group], logs))
        logs["error"][-1]["same_features"] = diff
        phases.append(v)
        del pieces, q
    require(fit or cost["images"] == n * 20, ERR)
    t = timer()
    out = {}
    for k in (*cm.KEYS, *DIAG[2:]):
        # Means of diagnostic indicators are fractions, not new scores.
        parts = [p[k].astype(np.float32, copy=False) for p in phases]
        base, score = cm.readout(parts, groups[1:])
        if k == "m":
            out["An"] = base
        out[k] = score
    err = float(abs(out["X"] - out["m"] - out["g"]).max())
    require(err <= 1e-5, ERR + " linearity")
    cost["readout_s"] = timer() - t
    logs["replay"].append(
        dict(category=c, view=j, base=e0, native=e1, interpolation=e2, linear=err)
    )
    return out, np.stack([f.q.high_count(x, plan["high"]) for x in hist[0]]), peak, cost


def infer(c, stage, ids, raw, seal, logs, g, cfg, net, manifest, pool, probe=False):
    folds = read(f.fa.FOLDS)["folds"][c]
    require(len(folds["fit"]) == 18, ASSET)
    root = (
        cfg.main_rgb
        if c in ("Car", "Cube", "Doll", "Ring")
        else cfg.bird_rgb if c == "Bird" else cfg.other_rgb
    )
    samples = old.inventory(c, folds, "fit", folds["fit"], manifest)[0]
    query = old.inventory(c, folds, stage, ids, manifest)[0]
    receipt = read(old.R / "inventory.json")["files"][c]
    logs["assets"].append(
        dict(role="PNG ledger", name=c, bytes=receipt["size"], sha256=receipt["sha256"])
    )
    for role, items, keys in [("bank", samples, folds["fit"]), ("query", query, ids)]:
        for u, item in zip(keys, items, strict=True):
            require(len(item) == 120, ASSET)
            logs["objects"].append(
                dict(
                    category=c,
                    role=role,
                    identity=u,
                    digest=hashlib.sha256(
                        json.dumps(item, separators=(",", ":")).encode()
                    ).hexdigest(),
                )
            )
    assigned = rows(H / "assignments.csv")
    plans = read(H / f"{c}-design.json")
    order = [z for z in rows(H / (stage + "-binding.csv")) if z["category"] == c]
    bench = defaultdict(list)
    peak = 0.0
    data = {}
    high = np.empty((len(ids), 12, 224, 224), np.uint8)
    for j in range(1 if probe else 12):
        g.check(True)
        start = timer()
        plan = plans[j]
        groups = validate_groups(plan["design"], assigned, c, j)
        id_check(ids, order[j]["ids"])
        cost = defaultdict(float)
        t = timer()
        ref = pictures(root, samples, j, pool)
        imgs = None if stage == "fit" else pictures(root, query, j, pool)
        cost["png_s"] = timer() - t
        banks = reference(c, j, ref, net, plan, groups, cost, cfg, stage, logs)
        out, h, signal, part = process(
            c, j, net, banks, imgs, plan, groups, stage, raw, seal, logs, g, ids
        )
        peak = max(signal, peak)
        for k, v in part.items():
            cost[k] += v
        if not probe:
            high[:, j] = h
            for k, v in out.items():
                if k not in data:
                    data[k] = np.empty_like(high, dtype=np.float32)
                data[k][:, j] = v
        wall = timer() - start
        logs["cost"].append(dict(category=c, view=j, n=len(ids), wall=wall, **cost))
        if stage == "fit" and c == "Bird" and not probe:
            benchmark(c, j, ref[:1], banks, plan, groups, net, logs, bench, g)
        del banks, ref, imgs, out
        g.check(True)
        print(c, j, wall, g.cost, flush=True)
    if probe:
        return {}, None, peak
    t = timer()
    for k in ["A", "B"]:
        data[k] = mm.pixels(raw[k])
    data["P"] = cm.assign(data["A"], data["B"])
    data["Bn"] = data["m"]
    data["F"] = data["X"]
    for k in ["X", "L", "Z", "U", "H", "Pn"]:
        data[k] = cm.assign(data["An"], data["Bn" if k == "Pn" else k])
    logs["transfer"].append(dict(category=c, seconds=timer() - t))
    return data, high, peak


def predict_file(folder, c, data):
    # Predictions fixed before target access. Only essential arrays retained externally.
    path = folder / (c + "-predictions.npz")
    with path.open("xb") as stream:
        np.savez(
            stream,
            **{
                k: data[k]
                for k in ("An", "Bn", "Pn", "X", "F", "L", "Z", "U", "H", "g")
            },
        )
    return sha(path)
