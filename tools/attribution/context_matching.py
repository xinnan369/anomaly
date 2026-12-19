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
from .context_stats import R, D
from .connected_reconstruction import ASSET, REG, CONFLICT, LIMIT, ERR, H, F, git
from .resolution import save, table, read, sha, textsha
from .fixed_area_math import require

PARENT = "c1a785377a2ceee47d6f9c8f97ed7f5fd9b20f35"
BRANCH = "research/task-018-context-matching"
STAGES = ["fit", "calibration", "development", "test"]
ROLES = "cache inventory upstream weights meta targets history main_rgb bird_rgb other_rgb output".split()


def now():
    return datetime.now(timezone.utc).isoformat()


def bindings():
    paths = [
        Path("instructions/TASK-018.md"),
        Path("tests/attribution/test_context_matching.py"),
        *Path("tools/attribution").glob("context_*.py"),
        D / "test-seal.json",
        F / "thresholds.json",
        engine.old.R / "frozen.json",
        engine.old.R / "inventory.json",
        H / "frozen.json",
        f.fa.FOLDS,
        *[root / (s + "-seal.json") for root in (engine.old.R, H) for s in STAGES],
    ]
    return {str(p): textsha(p) for p in sorted(paths)}


def history():
    info = f.historical()
    z = read(D / "test-seal.json")
    require(z["status"] == "STOP_CONNECTED_AP", ASSET)
    for name, h in z["outputs"].items():
        require(textsha(D / name) == h, ASSET + " " + name)
    for s in STAGES:
        z = read(H / (s + "-seal.json"))
        require(
            z["stage"] == s
            and z["status"] == ("STOP_MIISPR_AP" if s == "test" else "PASS"),
            ASSET,
        )
        for name, h in z["outputs"].items():
            require(textsha(H / name) == h, ASSET + " " + name)
    return dict(
        parent=PARENT,
        issue=60,
        branch=BRANCH,
        prior=info,
        positive=st.previous(),
        binding=bindings(),
        methods=st.METHODS,
        contrasts=st.PAIRS,
        seed=[420180, 420122, 420123],
        draws=10000,
        roles=ROLES,
        phase_groups=[10, 3, 3, 4],
        neighbors=8,
        exclude_center=True,
        radius=2,
        phases=engine.mm.PHASES,
        epsilon=1e-8,
        batch=2,
        hours=[8, 4, 4, 20],
        GiB=[8, 8, 100, 30],
    )


def gate(s, cfg):
    n = STAGES.index(s)
    head = git("rev-parse", "HEAD")
    require(
        git("branch", "--show-current") == BRANCH and not git("status", "--porcelain"),
        CONFLICT,
    )
    require(git("rev-parse", f"HEAD~{n+1}") == PARENT, CONFLICT)
    require(
        not git(
            "diff",
            "--name-only",
            PARENT,
            "HEAD",
            "--",
            ".",
            ":!tools/attribution/context_*.py",
            ":!tests/attribution/test_context_matching.py",
            ":!instructions/TASK-018.md",
            ":!results/context_matching",
        ),
        CONFLICT,
    )
    conf = R / "freeze.json"
    require(
        read(conf)["binding"] == bindings() and read(R / "e0.json")["status"] == "PASS",
        ASSET,
    )
    for j, t in enumerate(STAGES[:n]):
        z = read(R / (t + "-seal.json"))
        require(
            z["status"] == "PASS"
            and z["head"] == git("rev-parse", f"HEAD~{n-j}")
            and read(cfg.output / t / "exit.json")
            == dict(exit=0, seal=st.digest(R / (t + "-seal.json"))),
            ASSET,
        )
        st.audit(t)
    require(not list(R.glob(s + "-*")), CONFLICT)
    return head


class Guard(f.Guard):
    def __init__(self, s, cfg):
        f.ROOT = cfg.output
        f.DEVICE = self.device = torch.device(cfg.device)
        self.start = perf_counter()
        self.limit = read(R / "freeze.json")["hours"][STAGES.index(s)] * 3600
        if s == "fit":
            self.limit -= read(R / "e0.json")["seconds"]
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


def dump(root, s, logs):
    for k, v in logs.items():
        if k in ("effects", "views", "area", "bands", "paired", "support"):
            parts = defaultdict(list)
            for z in v:
                parts[z["category"]].append(z)
            for c, lines in sorted(parts.items()):
                table(root / f"{s}-{k}-{c}.csv", lines)
        elif v:
            table(root / f"{s}-{k}.csv", v)
    return {p.name: textsha(p) for p in sorted(root.glob(s + "-*.csv"))}


def evaluate(c, i, s, ids, data, high, target, w, cut, logs, g, blocks):
    if s == "test":
        blocks[c] = ev.score(c, i, ids, data, high, target, cut, w, logs, g)
    if s in ("development", "calibration"):
        vals = ev.fixed(c, ids, data, cut, logs, s)
        if s == "development":
            blocks[c] = f.pl.ba.stats_draws(vals, np.vstack([np.ones(len(ids)), w]))


def execute(s, cfg, folder, logs, g):
    net, manifest = engine.initialize(cfg, logs)
    hist = read(H / (s + "-seal.json"))
    cuts = read(F / "thresholds.json")
    blocks = {}
    maximum = 0.0
    with ThreadPoolExecutor(6) as pool, torch.no_grad():
        for i, c in enumerate(sorted(read(f.fa.FOLDS)["folds"])):
            t = perf_counter()
            ids, raw, target, w = f.inputs(c, i, s, hist, logs)
            archive = perf_counter() - t
            if s == "fit" and i == 0:
                require(c == "Bird", ASSET)
                probe = defaultdict(list)
                engine.infer(
                    c, s, ids, raw, hist, probe, g, cfg, net, manifest, pool, True
                )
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
            data, high, peak = engine.infer(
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


def run(s, cfg):
    head = gate(s, cfg)
    folder = cfg.output / s
    folder.mkdir(parents=True, exist_ok=False)
    logs = defaultdict(list)
    g = None
    event = dict(
        head=head,
        stage=s,
        config=textsha(R / "freeze.json"),
        utc=now(),
        permit=uuid.uuid4().hex,
    )
    save(folder / "attempt.json", event)
    try:
        g = Guard(s, cfg)
        status, total, peak = execute(s, cfg, folder, logs, g)
        require(
            head == git("rev-parse", "HEAD")
            and bindings() == read(R / "freeze.json")["binding"],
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
        st.audit(s)
        g.check(True)
        save(folder / "exit.json", dict(exit=0, seal=st.digest(path)))
        print(s, status, g.cost, flush=True)
    except BaseException as ex:
        signal.alarm(0)
        state = next(
            (k for k in (LIMIT, ASSET, REG, ERR, CONFLICT) if k in str(ex)),
            (
                LIMIT
                if isinstance(ex, (MemoryError, torch.cuda.OutOfMemoryError))
                else (
                    ASSET
                    if isinstance(ex, FileNotFoundError)
                    else "BLOCKED_IMPLEMENTATION"
                )
            ),
        )
        msg = str(ex)
        for key in ROLES:
            msg = msg.replace(str(getattr(cfg, key)), "<" + key + ">")
        save(folder / "exit.json", dict(exit=1, error=msg, status=state))
        dump(folder, s, logs)
        save(
            R / (s + "-failure.json"),
            dict(
                **event,
                status=state,
                error=msg[:300],
                kind=type(ex).__name__,
                frames=[
                    (z.name, z.lineno) for z in traceback.extract_tb(ex.__traceback__)
                ],
                cost=getattr(g, "cost", {}),
                external={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
            ),
        )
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
        require(
            git("rev-parse", "HEAD") == PARENT
            and git("branch", "--show-current") == BRANCH,
            CONFLICT,
        )
        save(R / "freeze.json", history())
    else:
        require(all(getattr(cfg, k) is not None for k in ROLES), ASSET)
        run(cfg.stage, cfg)
