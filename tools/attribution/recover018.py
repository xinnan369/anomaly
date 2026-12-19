"""TASK-018. Run once per stage from the worktree root."""

import shutil, resource, argparse, sys, signal, traceback, uuid
from time import perf_counter
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from . import (
    context_stats as st,
    context_evaluation as ev,
    context_engine as engine,
    connected_reconstruction as f,
)

from .connected_reconstruction import ASSET, REG, CONFLICT, LIMIT, ERR, H, F, git
from .resolution import save, read, sha, textsha
from .fixed_area_math import require

PARENT = "c1a785377a2ceee47d6f9c8f97ed7f5fd9b20f35"
BRANCH = "research/task-018-context-matching"
STAGES = ["fit", "calibration", "development", "test"]
ROLES = "cache inventory upstream weights meta targets history main_rgb bird_rgb other_rgb output".split()


def now():
    return datetime.now(timezone.utc).isoformat()


import hashlib, json, os
from contextlib import suppress
from .context_engine import (
    old,
    prev,
    mm,
    cm,
    rows,
    unit,
    average,
    validate_groups,
    id_check,
    pictures,
    reference,
    diagnostic,
    encode,
    timer,
    benchmark,
    DIAG,
)
from .context_matching import dump, evaluate, bindings, history

R = st.R / "recovery"
CHAIN = [
    "9925e11da2ca3483d87b05a816944d327e669444",
    "e7aa570df76d1ee4bf0dc4045d4ad30b9cb75c40",
    "a4de11de5d77fcfeac84275fd1be9dd3595a27f4",
    PARENT,
]
FILES = [
    "instructions/TASK-018-RECOVERY.md",
    "tools/attribution/recover018.py",
    "tests/attribution/test_recover018.py",
]


def journal(folder, **item):
    with (folder / "events.jsonl").open("a") as file:
        print(
            json.dumps(
                dict(utc=now(), **item), allow_nan=False, default=lambda x: x.item()
            ),
            file=file,
            flush=True,
        )
        os.fsync(file.fileno())


def minima(d, gamma, fit):
    valid, _ = cm.geometry(*d.shape[2:4], d.device)
    pen = d.new_tensor([gamma * (y * y + x * x) / 4 for y, x in cm.OFF])
    raw = (d + pen).masked_fill_(~valid, torch.inf)
    if fit:
        require(len(raw) == 18, ERR)
        raw.diagonal(dim1=0, dim2=-2).fill_(torch.inf)
    return cm.lexmin(raw)


def compare(a, b):
    finite = np.isfinite(a) & np.isfinite(b)
    err = np.where(finite, abs(a - b), np.inf)
    bad = err > 2e-6
    v = err[finite].astype(float)
    return (
        dict(
            finite=bool(finite.all()),
            nonfinite=int((~finite).sum()),
            n=int(a.size),
            over=int(bad.sum()),
            mean=float(v.mean()) if len(v) else None,
            p50=float(np.median(v)) if len(v) else None,
            p99=float(np.quantile(v, 0.99)) if len(v) else None,
            maximum=float(v.max()) if len(v) else None,
        ),
        bad,
        err,
    )


def site(index, a, b, ia, ib, q, bank, group, gamma, fit, ids, refs):
    i, l, y, x = map(int, index)

    def sample(arr, ix):
        val = float(arr[i, l, y, x])
        r, u = divmod(int(ix[i, l, y, x]), 25)
        dy, dx = cm.OFF[u]
        if not np.isfinite(val):
            return dict(value=str(val), choice=None)
        p = gamma * (dy * dy + dx * dx) / 4
        left = q[i, l, y, x].double()
        right = bank[r, l, y + dy, x + dx].double()
        return dict(
            value=val,
            r=r,
            id=refs[r],
            dy=dy,
            dx=dx,
            penalty=p,
            fp64=max(0.0, 2 - 2 * float(left @ right)) + p,
        )

    return dict(
        query=i,
        identity=ids[i],
        lamp=int(group[l]) + 1,
        y=y,
        x=x,
        loo=fit,
        production=sample(a, ia),
        comparison=sample(b, ib),
    )


def phase(q, b, gamma, group, fit, ids, refs, folder, tag, cost, logs, synthetic=False):
    require(
        len(refs) == len(set(refs)) == 18
        and len(ids) == len(q)
        and (ids == refs if fit else set(ids).isdisjoint(refs)),
        ASSET + " identity",
    )
    require(q.dtype == b.dtype == torch.float16 and q.shape[-1] == 768, ERR)
    journal(
        folder,
        event="phase",
        **tag,
        query=list(q.shape),
        bank=list(b.shape),
        storage=str(q.dtype),
        dot="float32",
        qhash=tensor_hash(q),
        bhash=tensor_hash(b),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        device=str(q.device),
        gpu=torch.cuda.get_device_name(q.device),
        lamps=(group + 1).tolist(),
        gamma=gamma,
        finite=bool(q.isfinite().all() and b.isfinite().all()),
    )
    for key, tensor in [("query", q), ("reference", b)]:
        if not bool(tensor.isfinite().all()):
            where = (~tensor.isfinite()).flatten().int().argmax().item()
            journal(
                folder,
                event="nonfinite",
                source=key,
                coordinate=list(np.unravel_index(where, tensor.shape)),
                result=None,
            )
            raise ValueError(ERR + " nonfinite")
    pieces = []
    independent = []
    full = []
    winners = []
    chosen = []
    t = timer()
    ref = unit(b)
    for start in range(0, len(q), 18 if fit else 2):
        query = unit(q[start : start + (18 if fit else 2)])
        d = cm.distances(query, ref)
        t1 = timer()
        cost["match_s"] += t1 - t
        independent.append(prev.match(query, ref, gamma, fit)[0])
        low, ix = minima(d, gamma, fit)
        full.append(low.cpu().numpy())
        winners.append(ix.cpu().numpy())
        cost["independent_match_s"] += timer() - t1
        t = timer()
        for i, vol in enumerate(d):
            z = cm.eligible(vol, i if fit else None)
            if synthetic and fit:
                keep = torch.arange(18, device=z.device) != i
                require(torch.equal(z, vol[..., keep, :]), ERR)
            D = cm.costs(z, gamma)[0]
            idx = cm.lexmin(D)[1]
            if fit:
                idx = idx + 25 * (idx // 25 >= i)
            chosen.append(idx.cpu().numpy())
            del D
            v = cm.reduce_one(z, gamma)
            pieces.append({k: a.cpu().numpy() for k, a in v.items()})
        del d, vol, z
        cost["context_s"] += timer() - t
        t = timer()
    v = {k: np.stack([p[k] for p in pieces]) for k in pieces[0]}
    a = v["m"]
    bval = np.concatenate(independent)
    shared = np.concatenate(full)
    ia = np.stack(chosen)
    ib = np.concatenate(winners)
    report, bad, err = compare(a, bval)
    counts = dict(
        **tag,
        **report,
        shape=str(tuple(a.shape)),
        diagonal_equal=np.array_equal(a, shared),
        choice_changes=int((ia != ib).sum()),
        comparison_bound=np.array_equal(shared, bval),
    )
    logs["regression"].append(counts)

    def detail(pos):
        return site(
            np.unravel_index(pos, a.shape),
            a,
            bval,
            ia,
            ib,
            unit(q),
            ref,
            group,
            gamma,
            fit,
            ids,
            refs,
        )

    journal(
        folder,
        event="regression",
        **counts,
        first=detail(bad.argmax()) if bad.any() else None,
        worst=detail(err.argmax()),
    )
    require(report["over"] == 0, REG + " same features")
    require(counts["diagonal_equal"] and not counts["choice_changes"], ERR + " LOO")
    if synthetic and fit:
        two = [
            minima(
                cm.distances(unit(q[j : j + 2]), ref).masked_fill(
                    (
                        torch.arange(18, device=q.device)[None, :]
                        == torch.arange(j, j + 2, device=q.device)[:, None]
                    )[:, None, None, None, :, None],
                    torch.inf,
                ),
                gamma,
                False,
            )
            for j in range(0, 18, 2)
        ]
        small, which = [torch.cat(z).cpu().numpy() for z in zip(*two)]
        obs, mask, delta = compare(a, small)
        point = site(
            np.unravel_index(delta.argmax(), a.shape),
            a,
            small,
            ia,
            which,
            unit(q),
            ref,
            group,
            gamma,
            True,
            ids,
            refs,
        )
        logs["batch"].append(
            dict(
                **tag, **obs, changes=int((ia != which).sum()), sample=json.dumps(point)
            )
        )
    return v, report["maximum"]


def tensor_hash(t):
    h = hashlib.sha256()
    for chunk in t.split(2):
        h.update(chunk.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def process(c, j, net, banks, imgs, plan, groups, stage, raw, seal, logs, g, ids, refs):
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
        g.phase = s
        g.phase_cost = cost
        tag = dict(category=c, view=j, phase=s)
        v, diff = phase(
            q, banks[s], gamma, group, fit, ids, refs, g.folder, tag, cost, logs
        )
        archive = compare(v["m"], hist[s][:, group])[0]
        journal(g.folder, event="archive", **tag, **archive)
        peak = max(peak, diagnostic(c, j, s, v, hist[s][:, group], logs))
        logs["error"][-1]["same_features"] = diff
        phases.append(v)
        del q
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
        g.view = j
        g.phase = None
        g.phase_cost = {}
        start = timer()
        plan = plans[j]
        groups = validate_groups(plan["design"], assigned, c, j)
        id_check(ids, order[j]["ids"])
        cost = defaultdict(float)
        t = timer()
        g.view_cost = cost
        ref = pictures(root, samples, j, pool)
        imgs = None if stage == "fit" else pictures(root, query, j, pool)
        cost["png_s"] = timer() - t
        banks = reference(c, j, ref, net, plan, groups, cost, cfg, stage, logs)
        out, h, signal, part = process(
            c,
            j,
            net,
            banks,
            imgs,
            plan,
            groups,
            stage,
            raw,
            seal,
            logs,
            g,
            ids,
            folds["fit"],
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
        journal(g.folder, event="view", category=c, view=j, wall=wall, cost=g.cost)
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


class Guard(f.Guard):
    def __init__(self, s, cfg):
        self.folder = cfg.output / s
        self.probe = defaultdict(list)
        self.completed = []
        self.category = None
        self.test_access = False
        f.ROOT = cfg.output
        f.DEVICE = self.device = torch.device(cfg.device)
        self.start = perf_counter()
        self.limit = read(R / "freeze.json")["hours"][STAGES.index(s)] * 3600
        if s == "fit":
            self.limit -= read(R / "freeze.json")["charged_seconds"]
        self.low = 2**63
        self.calls = 0
        self.cost = {}
        signal.signal(signal.SIGALRM, self.timeout)
        signal.alarm(max(1, int(self.limit)))
        torch.cuda.set_device(self.device)
        torch.cuda.set_per_process_memory_fraction(
            min(
                1,
                8 * 2**30 / torch.cuda.get_device_properties(self.device).total_memory,
            ),
            self.device,
        )
        self.check(True)

    def timeout(self, *_):
        raise RuntimeError(LIMIT)

    def check(self, refresh=False):
        self.calls += 1
        if refresh:
            self.bytes = sum(p.stat().st_size for p in f.ROOT.rglob("*") if p.is_file())
        if refresh or self.calls % 100 == 0:
            self.low = min(self.low, shutil.disk_usage(f.ROOT).free)
        self.cost = dict(
            seconds=perf_counter() - self.start,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            gpu=(
                torch.cuda.max_memory_allocated(f.DEVICE)
                if f.DEVICE.type == "cuda"
                else 0
            ),
            free=self.low,
            bytes=self.bytes,
        )
        require(
            self.cost["seconds"] < self.limit
            and max(self.cost["rss"], self.cost["gpu"]) <= 8 * 2**30
            and self.low >= 30 * 2**30
            and self.bytes <= 100 * 2**30,
            LIMIT,
        )


def execute(s, cfg, folder, logs, g):
    net, manifest = engine.initialize(cfg, logs)
    hist = read(H / (s + "-seal.json"))
    cuts = read(F / "thresholds.json")
    blocks = {}
    maximum = 0.0
    with ThreadPoolExecutor(6) as pool, torch.no_grad():
        for i, c in enumerate(sorted(read(f.fa.FOLDS)["folds"])):
            t = perf_counter()
            g.category = c
            g.test_access = s == "test"
            journal(folder, event="input", category=c, test_access=g.test_access)
            ids, raw, target, w = f.inputs(c, i, s, hist, logs)
            archive = perf_counter() - t
            if s == "fit" and i == 0:
                require(c == "Bird", ASSET)
                probe = g.probe
                infer(c, s, ids, raw, hist, probe, g, cfg, net, manifest, pool, True)
                projection = probe["cost"][0]["wall"] * 120 + 2400
                save(folder / "probe.json", probe)
                logs["probe"].append(
                    dict(
                        seconds=probe["cost"][0]["wall"],
                        estimate=projection,
                        **{k: v for k, v in g.cost.items() if k != "seconds"},
                    )
                )
                require(projection < g.limit and g.low > 55 * 2**30, LIMIT)
            data, high, peak = infer(
                c, s, ids, raw, hist, logs, g, cfg, net, manifest, pool
            )
            maximum = max(peak, maximum)
            sig = engine.predict_file(folder, c, data) if s == "test" else ""
            t = perf_counter()
            if s == "calibration":
                for k in ("A", "B"):
                    old = read(H / "thresholds.json")[c]["M0" if k == "A" else "M2"]
                    qq = np.quantile(
                        raw[k].reshape(6, -1), 0.99, axis=1, method="higher"
                    )
                    require(
                        qq.max() == old["patch"] == cuts[c][k]
                        and [u for u, v in zip(ids, qq) if v == qq.max()]
                        == old["sources"],
                        REG,
                    )
            evaluate(c, i, s, ids, data, high, target, w, cuts[c], logs, g, blocks)
            logs["summary"].append(
                dict(
                    category=c,
                    n=len(ids),
                    peak=peak,
                    archive=archive,
                    prediction_sha256=sig,
                    scoring=perf_counter() - t,
                )
            )
            g.completed.append(c)
            journal(folder, event="complete", category=c)
            del data, high, raw, target, w
            g.check(True)
    require(
        sum(z["n"] for z in logs["summary"])
        == dict(fit=180, calibration=60, development=59, test=699)[s],
        ASSET,
    )
    e = logs["error"]
    require(
        sum(z["n"] * z["mean"] for z in e) <= 2e-6 * sum(z["n"] for z in e),
        REG + " mean",
    )
    status, total = (
        ("PASS", {}) if s == "fit" else ev.summarize(s, blocks, logs, maximum)
    )
    for c, b in blocks.items():
        np.savez(
            folder / (c + "-draws.npz"), **{k + "_" + m: v for (k, m), v in b.items()}
        )
    return status, total, maximum


def bound():
    return {
        p: textsha(Path(p))
        for p in FILES + [str(p) for p in sorted(R.glob("virtual-*"))]
    }


def ancestry():
    require(
        git("branch", "--show-current") == BRANCH
        and git("log", "-4", "--format=%H", CHAIN[0]).splitlines() == CHAIN,
        CONFLICT,
    )
    require(
        textsha(st.R / "freeze.json")
        == "684ed8a4e9045657780b07c97610cfd4420a28827f2d4b1805e8c6b5caf2d973"
        and bindings() == read(st.R / "freeze.json")["binding"],
        ASSET,
    )
    require(
        not git(
            "diff",
            "--name-only",
            CHAIN[0],
            "HEAD",
            "--",
            ".",
            *[":!" + p for p in FILES],
            ":!" + str(R),
        ),
        CONFLICT,
    )


def previous(root, output, s, expected):
    path = root / (s + "-seal.json")
    z = read(path)
    require(
        z["head"] == expected
        and z["status"] == "PASS"
        and z["config"] == textsha(root / "freeze.json"),
        ASSET,
    )
    receipt = read(output / s / "exit.json")
    require(
        receipt["exit"] == 0
        and receipt["seal"] == textsha(path)
        and receipt == read(root / (s + "-exit.json")),
        ASSET,
    )
    for name, d in z["external"].items():
        p = output / s / name
        require(p.stat().st_size == d["bytes"] and sha(p) == d["sha256"], ASSET)
    st.audit(s, root)


def gate(s, cfg):
    ancestry()
    n = STAGES.index(s)
    require(
        not git("status", "--porcelain")
        and git("rev-parse", f"HEAD~{n+1}") == CHAIN[0],
        CONFLICT,
    )
    cfgfile = read(R / "freeze.json")
    require(
        cfgfile["binding"] == bound()
        and cfgfile["start"] == CHAIN[0]
        and read(R / "virtual-result.json")["status"] == "PASS",
        ASSET,
    )
    for j, k in enumerate(STAGES[:n]):
        previous(R, cfg.output, k, git("rev-parse", f"HEAD~{n-j}"))
    require(not list(R.glob(s + "-*")) and not (cfg.output / s).exists(), CONFLICT)
    require(
        cfg.output.name == "task-018-recovery" and (n or not cfg.output.exists()),
        CONFLICT,
    )
    return git("rev-parse", "HEAD")


def attempt(folder, event):
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "attempt.json", event)


def receipt(g):
    return dict(
        test_access=getattr(g, "test_access", False),
        completed=getattr(g, "completed", []),
        category=getattr(g, "category", None),
        view=getattr(g, "view", None),
        phase=getattr(g, "phase", None),
        view_cost=dict(getattr(g, "view_cost", {})),
        phase_cost=dict(getattr(g, "phase_cost", {})),
    )


def fail(root, folder, event, g, logs, ex, msg):
    state = next(
        (k for k in (LIMIT, ASSET, REG, ERR, CONFLICT) if k in msg),
        (
            LIMIT
            if isinstance(ex, (MemoryError, torch.cuda.OutOfMemoryError))
            else (
                ASSET if isinstance(ex, FileNotFoundError) else "BLOCKED_IMPLEMENTATION"
            )
        ),
    )
    s = event["stage"]
    end = dict(exit=1, status=state, error=msg[:350], utc=now(), **receipt(g))
    save(folder / "exit.json", end)
    with suppress(Exception):
        g.check(True)
    with suppress(Exception):
        dump(folder, s, logs)
    with suppress(Exception):
        dump(folder, "probe", g.probe)
    with suppress(Exception):
        save(folder / "partial.json", dict(logs=logs, probe=g.probe))
    save(
        root / (s + "-failure.json"),
        dict(
            **event,
            end=end,
            cost=getattr(g, "cost", {}),
            frames=[(x.name, x.lineno) for x in traceback.extract_tb(ex.__traceback__)],
            external={
                p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                for p in folder.iterdir()
                if p.is_file()
            },
        ),
    )


def run(s, cfg):
    head = gate(s, cfg)
    folder = cfg.output / s

    logs = defaultdict(list)
    g = None
    event = dict(
        head=head,
        stage=s,
        config=textsha(R / "freeze.json"),
        utc=now(),
        permit=uuid.uuid4().hex,
    )
    attempt(folder, event)
    try:
        g = Guard(s, cfg)
        status, total, peak = execute(s, cfg, folder, logs, g)
        require(
            head == git("rev-parse", "HEAD")
            and bound() == read(R / "freeze.json")["binding"],
            CONFLICT,
        )
        outputs = dump(R, s, logs)
        ext = {
            p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in folder.iterdir()
            if p.is_file()
        }
        g.check(True)
        path = R / (s + "-seal.json")
        save(
            path,
            dict(
                **event,
                outputs=outputs,
                external=ext,
                status=status,
                cost=g.cost,
                summary=total,
                max_g=peak,
                python=sys.version,
                numpy=np.__version__,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(g.device),
            ),
        )
        st.audit(s, R)
        g.check(True)
        end = dict(exit=0, seal=st.digest(path), utc=now(), **receipt(g))
        save(folder / "exit.json", end)
        save(R / (s + "-exit.json"), end)
        print(s, status, g.cost, flush=True)

    except BaseException as ex:
        signal.alarm(0)
        msg = str(ex)
        for k in ROLES:
            msg = msg.replace(str(getattr(cfg, k)), "<" + k + ">")
        with suppress(Exception):
            fail(R, folder, event, g, logs, ex, msg)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES + ["freeze"])
    parser.add_argument("--git", default="git")
    parser.add_argument("--source-git", default="git")
    parser.add_argument("--device", default="cuda:0")
    for name in ROLES:
        parser.add_argument("--" + name, type=Path)
    cfg = f.CFG = parser.parse_args()
    engine.prev.enable_offline()
    if cfg.stage == "freeze":
        ancestry()
        require(
            git("rev-parse", "HEAD") == CHAIN[0]
            and read(R / "virtual-result.json")["status"] == "PASS",
            CONFLICT,
        )
        history()
        save(
            R / "freeze.json",
            dict(
                start=CHAIN[0],
                chain=CHAIN,
                binding=bound(),
                attempt=2,
                original=textsha(st.R / "freeze.json"),
                hours=[8, 4, 4, 20],
                charged_seconds=3340.20,
                batch_fit=18,
                batch_other=2,
                threshold=2e-6,
                seed=420180,
            ),
        )
    else:
        require(all(getattr(cfg, k) is not None for k in ROLES), ASSET)
        run(cfg.stage, cfg)
