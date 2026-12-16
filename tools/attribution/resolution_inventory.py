"""Offline Windows preflight. Hash bytes and inspect PNG IHDR only."""

import json, struct, time, hashlib, shutil, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ctypes import windll, byref, c_ulong, c_size_t, Structure

base = Path("E:/date")
folder = base / "task-012b/inventory2"
start = time.monotonic()


class PM(Structure):
    _fields_ = [("cb", c_ulong), ("faults", c_ulong)] + [
        (f"v{i}", c_size_t) for i in range(8)
    ]


def guard():
    p = PM()
    if not windll.psapi.GetProcessMemoryInfo(c_size_t(-1), byref(p), len(bytes(p))):
        raise OSError("RSS")
    if (
        p.v0 > 8 * 2**30
        or shutil.disk_usage(base).free < 30 * 2**30
        or time.monotonic() - start > 28800
    ):
        raise RuntimeError("BLOCKED_RESOURCE")
    return p.v0


def digest(b):
    return hashlib.sha256(b).hexdigest()


def row(path):
    c = path.split("/")[0]
    root = (
        "task-002-stage2"
        if c in ("Car", "Cube", "Doll", "Ring")
        else "task-004-bird"
        if c == "Bird"
        else "task-004-holdout"
    )
    b = (base / root / path).read_bytes()
    if b[:8] != bytes.fromhex("89504e470d0a1a0a") or b[12:16] != b"IHDR":
        raise ValueError(path)
    return [path, len(b), digest(b), *struct.unpack(">II", b[16:24])]


def run():
    manifest = (base / "task-002-stage2/jsons/meta_unsupervised.json").read_bytes()
    if (
        digest(manifest)
        != "7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43"
    ):
        raise ValueError("manifest")
    d = json.loads(manifest)
    receipt = {}
    with ThreadPoolExecutor(6) as pool:
        for c in sorted(d["train"]):
            names = sorted(
                {v["img_path"] for role in ("train", "test") for v in d[role][c]}
            )
            out = folder / (c + ".jsonl")
            sizes = set()
            with out.open("xb") as f:
                for j in range(0, len(names), 120):
                    guard()
                    for v in pool.map(row, names[j : j + 120]):
                        sizes.add(tuple(v[-2:]))
                        f.write((json.dumps(v) + "\n").encode())
                    guard()
            receipt[c] = dict(
                size=out.stat().st_size,
                sha256=digest(out.read_bytes()),
                dimensions=sorted(sizes),
                n=len(names),
            )
            print(c, receipt[c], flush=True)
    return dict(
        files=receipt,
        seconds=time.monotonic() - start,
        peak=guard(),
        parent=subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        source_sha256=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
    )


if __name__ == "__main__":
    folder.mkdir(parents=True)
    try:
        report = run()
        with (folder / "receipt.json").open("x") as f:
            json.dump(report, f, indent=2)
    except Exception as e:
        with (folder / "failure.json").open("x") as f:
            json.dump(dict(error=repr(e), seconds=time.monotonic() - start), f)
        raise
