"""Independent, single-use TASK-017 recovery. No fallback or resume."""

import argparse
import contextlib
import secrets
import signal
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import connected_reconstruction as f
from .resolution import read, rows, save, table, textsha, sha
from .fixed_area_math import require

BASE = "1a7a1ef3e67f1cb0edbb4325d1facd638b031d6f"
FIRST = "0fbfadd8d03b9d72a530e442e496430569c616fa"
FREEZE = "ffec7b99f2f1726a956c377060558bb8e10395066cf74b5a77a992747c18be60"
FAIL = "0523a38784946a45e1c4898f1140c4287da3654b8b4581552f01bac5d008e77f"
R = f.R / "recovery"
MANIFEST = R / "manifest.json"
START = R / "launch.json"
PRE = [
    Path("instructions/TASK-017-RECOVERY.md"),
    Path("tools/attribution/recover017.py"),
    Path("tests/attribution/test_recover017.py"),
    Path("tools/attribution/audit017.py"),
    R / "preflight.json",
]
CHAIN = [
    f.PARENT,
    "fa149214bd3dfc6fa0a45a9c7fd74f85d8b391da",
    "823e7056276222dd7837a7d1ccfe794c4b81077b",
    "4b652b76f2c0026c20657963a269f71ea3350591",
    "42d552fd9e6947bb0dce5293a01dde4a5bd5c298",
    FIRST,
    BASE,
]


def thresholds(raw):
    require(
        all(k in raw and np.isfinite(raw[k]) for k in ("A", "B", "P"))
        and raw["P"] == raw["A"],
        f.ASSET,
    )
    return {k: raw["B" if k == "B" else "A"] for k in f.METHODS}


def audit(logdir):
    require(
        f.git("rev-list", "--max-count=7", BASE).splitlines() == CHAIN[::-1], f.CONFLICT
    )
    config = f.R / "freeze.json"
    failure = f.R / "test-attempt-failure.json"
    binding = f.bind()
    require(
        textsha(config) == FREEZE
        and textsha(failure) == FAIL
        and read(config)["binding"] == binding
        and len(binding) == 70,
        f.ASSET,
    )
    prior = read(failure)
    require(
        prior["input_head"] == FIRST
        and prior["labels_read"]
        and not prior["completed_classes"]
        and not (f.R / "test-seal.json").exists(),
        f.CONFLICT,
    )
    records = {}
    for key, v in prior["logs"].items():
        p = logdir / v["relative"]
        if not p.is_file():
            records[key] = "UNAVAILABLE"
        else:
            require(p.stat().st_size == v["bytes"] and sha(p) == v["sha256"], f.ASSET)
            records[key] = v
    seals = {}
    n = 0
    for s, head in zip(f.STAGES[:4], CHAIN[1:5], strict=True):
        p = f.R / (s + "-seal.json")
        z = read(p)
        require(
            z["head"] == head and z["config"] == FREEZE and z["status"] == "PASS",
            f.ASSET,
        )
        for k, d in z["outputs"].items():
            require(textsha(f.R / k) == d, f.ASSET)
            n += 1
        seals[s] = textsha(p)
    require(n == 82, f.ASSET)
    return dict(
        chain=CHAIN,
        freeze=FREEZE,
        failure=FAIL,
        bindings=len(binding),
        outputs=n,
        seals=seals,
        logs=records,
        stats=textsha(Path("tools/attribution/connected_reconstruction_stats.py")),
    )


def manifest(logdir):
    return dict(
        attempt=2, original=audit(logdir), binding={str(p): textsha(p) for p in PRE}
    )


def gate(logdir):
    require(
        not START.exists()
        and f.git("branch", "--show-current") == f.BRANCH
        and not f.git("status", "--porcelain"),
        f.CONFLICT,
    )
    head = f.git("rev-parse", "HEAD")
    require(
        f.git("show", "-s", "--format=%P", head) == BASE
        and read(MANIFEST) == manifest(logdir),
        f.CONFLICT,
    )
    require(
        set(f.git("diff", "--name-only", BASE, head).splitlines())
        == set(map(str, PRE + [MANIFEST])),
        f.CONFLICT,
    )
    require(
        read(R / "preflight.json")["status"] == "PASS"
        and read(R / "preflight.json")["device"] == str(f.DEVICE),
        f.CONFLICT,
    )
    return head


def remote():
    row = f.git("ls-remote", "--exit-code", "origin", "refs/heads/" + f.BRANCH)
    return row.split()[0]


def claim(head, folder):
    # A unique child can only win an ordinary fast-forward push once.
    require(remote() == head and not folder.exists() and not START.exists(), f.CONFLICT)
    folder.mkdir(parents=True, exist_ok=False)
    save(
        START,
        dict(
            attempt=2,
            input=head,
            manifest=textsha(MANIFEST),
            nonce=secrets.token_hex(16),
            utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    f.git("add", "--", str(START))
    require(f.git("diff", "--cached", "--name-only") == str(START), f.CONFLICT)
    f.git(
        "-c",
        "user.name=" + f.CFG.author,
        "-c",
        "user.email=" + f.CFG.email,
        "commit",
        "-m",
        "TASK-017 claim sole E3 attempt 2",
        "--",
        str(START),
    )
    launch = f.git("rev-parse", "HEAD")
    require(
        f.git("rev-parse", "HEAD~1") == head and not f.git("status", "--porcelain"),
        f.CONFLICT,
    )
    f.git("push", "origin", launch + ":refs/heads/" + f.BRANCH)
    require(
        remote() == launch
        and f.git("rev-parse", "HEAD") == launch
        and read(MANIFEST) == manifest(f.CFG.logs)
        and not f.git("status", "--porcelain"),
        f.CONFLICT,
    )
    return launch


def classify(e):
    if isinstance(e, (FileNotFoundError, PermissionError)):
        return f.ASSET
    if isinstance(e, (MemoryError, torch.cuda.OutOfMemoryError)):
        return f.LIMIT
    return next(
        (
            k
            for k in [f.ASSET, f.ERR, f.REG, f.LIMIT, f.CONFLICT]
            if str(e).startswith(k)
        ),
        "BLOCKED_IMPLEMENTATION",
    )


def receipt(folder, info, error, g):
    frames = traceback.extract_tb(error.__traceback__)
    last = frames[-1]
    return dict(
        **info,
        status=classify(error),
        error=type(error).__name__,
        location=f"{Path(last.filename).name}:{last.lineno}:{last.name}",
        cost=getattr(g, "cost", None),
        log={
            p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in folder.glob("*.log")
        },
    )


def persist(folder, info, error, g):
    try:
        save(folder / "failure.json", receipt(folder, info, error, g))
    except BaseException as secondary:
        print("receipt unavailable", type(secondary).__name__, file=sys.stderr)


def dump(path, logs):
    for k, v in logs.items():
        if k in ("effects", "views", "area", "components"):
            chunks = defaultdict(list)
            for z in v:
                chunks[z["category"]].append(z)
            for c, lines in sorted(chunks.items()):
                table(path / f"test-{k}-{c}.csv", lines)
        elif v:
            table(path / f"test-{k}.csv", v)


@torch.inference_mode()
def execute(cfg):
    f.CFG = cfg
    f.DEVICE = torch.device(cfg.device)
    f.ROOT = cfg.output.resolve()
    require(f.DEVICE.type == "cuda" and torch.cuda.is_available(), f.LIMIT)
    torch.cuda.set_device(f.DEVICE)
    require(
        not any(
            f.ROOT.is_relative_to(p.resolve()) or p.resolve().is_relative_to(f.ROOT)
            for p in (Path.cwd(), cfg.history, cfg.targets, cfg.previous)
        ),
        f.CONFLICT,
    )
    require((cfg.previous / "test").is_dir() and not f.ROOT.exists(), f.CONFLICT)
    head = gate(cfg.logs)
    cuts = {c: thresholds(z) for c, z in read(f.F / "thresholds.json").items()}
    require(len(cuts) == 10 and shutil_free(f.ROOT.parent) >= 30 * 2**30, f.LIMIT)
    folder = f.ROOT / "test"
    launch = claim(head, folder)
    info = dict(
        attempt=2,
        input=head,
        launch=launch,
        stage="test",
        targets_read=False,
        labels_opened=False,
        completed_classes=0,
    )
    g = None
    before = set(R.iterdir())
    try:
        with (folder / "run.log").open(
            "x", buffering=1
        ) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                g = f.Guard("test")
                hist = read(f.H / "test-seal.json")
                require(
                    hist["stage"] == "test" and hist["status"] == "STOP_MIISPR_AP",
                    f.ASSET,
                )
                assigned = [
                    z for z in rows(f.H / "assignments.csv") if z["method"] == "M234"
                ]
                logs = defaultdict(list)
                blocks = {}
                for i, c in enumerate(sorted(read(f.fa.FOLDS)["folds"])):
                    info.update(category=c, phase="archive")
                    g.check(True)
                    t = perf_counter()
                    ids, raw, target, w = f.inputs(c, i, "test", hist, logs)
                    info.update(targets_read=True, phase="inference")
                    archive = perf_counter() - t
                    data, high, times = f.inference(
                        c, "test", raw, hist, assigned, g, logs
                    )
                    torch.cuda.synchronize()
                    t = perf_counter()
                    info.update(labels_opened=True, phase="scoring")
                    blocks[c] = f.test_score(
                        c, i, ids, data, high, target, cuts[c], w, logs, g
                    )
                    torch.cuda.synchronize()
                    logs["cost"].append(
                        dict(
                            category=c,
                            n=len(ids),
                            archive=archive + times.pop("archive"),
                            **times,
                            statistics=perf_counter() - t,
                        )
                    )
                    del data, high, raw, target, w
                    g.check(True)
                    info["completed_classes"] += 1
                    print(c, logs["cost"][-1], g.cost)
                info.update(phase="summary")
                require(
                    len(blocks) == 10 and sum(z["n"] for z in logs["cost"]) == 699,
                    f.ASSET,
                )
                status = f.output("test", blocks, logs, folder)
                info.update(phase="archive")
                dump(R, logs)
                require(
                    f.git("rev-parse", "HEAD") == launch
                    and read(MANIFEST) == manifest(cfg.logs),
                    f.CONFLICT,
                )
                print(status, flush=True)
            except BaseException:
                traceback.print_exc()
                raise
        ext = {
            p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in folder.iterdir()
        }
        g.check(True)
        save(
            R / "test-seal.json",
            dict(
                **info,
                status=status,
                config=textsha(MANIFEST),
                outputs={p.name: textsha(p) for p in sorted(set(R.iterdir()) - before)},
                external=ext,
                cost=g.cost,
                python=sys.version,
                torch=torch.__version__,
                numpy=np.__version__,
                gpu=torch.cuda.get_device_name(f.DEVICE),
            ),
        )
        signal.alarm(0)
        print(status, g.cost)
    except BaseException as error:
        signal.alarm(0)
        persist(folder, info, error, g)
        raise


def shutil_free(path):
    import shutil

    return shutil.disk_usage(path).free


def preflight(cfg):
    import subprocess
    import os

    f.CFG = cfg
    require(
        f.git("rev-parse", "HEAD") == BASE and remote() == BASE and not START.exists(),
        f.CONFLICT,
    )
    old = audit(cfg.logs)
    require(not cfg.output.exists() and (cfg.previous / "test").is_dir(), f.CONFLICT)
    for k, item in read(f.R / "development-seal.json")["external"].items():
        f.verified(cfg.previous, Path("development") / k, item, defaultdict(list))
    for c, raw in read(f.F / "thresholds.json").items():
        thresholds(raw)
    runs = []
    for args in [
        [
            "unittest",
            "-v",
            "tests.attribution.test_connected_reconstruction",
            "tests.attribution.test_recover017",
        ],
        ["tools.attribution.connected_reconstruction_verify", "development"],
    ]:
        res = subprocess.run(
            [sys.executable, "-B", "-m", *args],
            env=dict(os.environ, RECOVERY_DEVICE=cfg.device),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(res.stdout.decode(), flush=True)
        res.check_returncode()
        runs.append(
            dict(
                args=args, exit=res.returncode, output=res.stdout.decode().splitlines()
            )
        )
    save(
        R / "preflight.json",
        dict(
            status="PASS",
            device=cfg.device,
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version,
            original=old,
            tests=runs,
            threshold_checks=5400,
            band_rows=2700,
            dev_draw_files=10,
        ),
    )
    save(MANIFEST, manifest(cfg.logs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("history", "targets", "previous", "output", "logs"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("device", "git", "author", "email"):
        p.add_argument("--" + k, required=True)
    p.add_argument("action", choices=["preflight", "launch"])
    args = p.parse_args()
    if args.action == "preflight":
        preflight(args)
    else:
        execute(args)
