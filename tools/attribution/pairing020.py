"""TASK-020 readonly Git-blob study: freeze, run, and independent archive audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

PARENT = "ec782275edfc92e64a13e619aecb1ea378333828"
NORMAL = "results/complementary_phases/normal-v1/"
E3 = "results/complementary_phases/e3-v1/"
CLASSES = ("Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube")
ARCH = Path("results/pairing_attribution")
MODULE = "tools.attribution.pairing020"
FREEZE = ARCH / "freeze.json"
CHAIN = ("059c2ebc73d8b331e98b311c71ce1a210c4ac55e", "0374d09654f73d2872afce1188ab69456bceab6a",
         "0d8d1bf515cdcb5253a83b15c7477101106684a7", "3ea7538da28fcdeecec63043afa411105f0f0324")
METHODS = set(("A", "B", "P", "B40", "C20", "R20", "D20", "H20", "V20", "Cflip"))
OUTPUTS = set(("design", "transfer", "false_positive"))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args):
    return subprocess.check_output(["git", *args])


def sha(value):
    return hashlib.sha256(value).hexdigest()


def meta(value):
    return {"bytes": len(value), "sha256": sha(value)}


def pairs(p):
    out = {}
    for k, v in p:
        need(k not in out, f"duplicate JSON key {k}")
        out[k] = v
    return out


def parse(value):
    def invalid(v):
        raise ValueError(f"invalid JSON constant {v}")
    return json.loads(value, object_pairs_hook=pairs, parse_constant=invalid)


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True)
                    + "\n", encoding="utf-8", newline="\n")


def allowed():
    out = {NORMAL + "freeze.json"}
    normal_files = {
        "bridge": ("seal.json",),  # hashes only; synthetic archive not recomputed
        "fit": ("seal.json", "slices.json"),
        "calibration": ("seal.json", "thresholds.json", "budgets.json"),
        "development": ("seal.json", "errors.json", "risk.json", "summary.json", "views.csv"),
    }
    out.update(NORMAL + s + "/" + f for s, files in normal_files.items() for f in files)
    out.update(NORMAL + "fit/" + c + f for c in CLASSES for f in (".json", "-errors.csv"))
    out.update(E3 + f for f in ("receipt.json", "audit.json", "summary.json", "macro.json",
                                "points.csv", "fixed.csv", "mse.csv", "groups.csv"))
    out.update(E3 + c + "-" + f for c in CLASSES for f in (
        "score.json", "diagnostics.json", "objects.csv", "views.csv", "near.csv",
        "errors.csv", "lamps.csv", "seal.json"))
    return set(out)


def blob(path, commit=PARENT):
    return git("cat-file", "blob", f"{commit}:{path}")


class Source:
    """No arbitrary files: always exact parent blobs, exact static allowlist."""
    def __init__(self, manifest):
        need(set(manifest) == allowed(), "input allowlist mismatch")
        self.manifest = manifest
        self.used = {}
        self._cache = {}

    def bytes(self, path):
        need(isinstance(path, str) and path in self.manifest, f"input outside allowlist: {path}")
        if path not in self._cache:
            x = blob(path)
            actual = meta(x)
            need(actual == self.manifest[path], "raw Git blob checksum mismatch: " + path)
            self._cache[path] = x
            self.used[path] = actual
        return self._cache[path]

    def json(self, path):
        return parse(self.bytes(path))


def sealed(src):
    """Independently authenticate every allowed class table that carries measurements."""
    normal_freeze = src.bytes(NORMAL + "freeze.json")
    normal_shas = {}
    previous = None
    for stage, parent in zip(("bridge", "fit", "calibration", "development"), CHAIN, strict=True):
        s_path = NORMAL + stage + "/seal.json"
        raw = src.bytes(s_path)
        s = parse(raw)
        need(s["producer"] == CHAIN[0] and s["config"] == sha(normal_freeze)
             and s["parent"] == parent and s["previous"] == previous
             and s["stage"] == stage and s["verdict"] == "PASS" and s["exit"] == 0
             and s["issue"] == 7887891872 and s["synthetic"] is (stage == "bridge")
             and s["E3"] == "NOT_RUN" and s["release_authorized"] is False
             and s["e3_authorized"] is False, "normal stage seal: " + stage)
        for name, value in s["outputs"].items():
            normal_shas[NORMAL + stage + "/" + name] = value
        previous = sha(raw)
    need(len(normal_shas) == 38, "normal seals incomplete")
    need(src.json(NORMAL + "development/risk.json")["development"] == "PASS", "development verdict")
    raw = src.bytes(E3 + "receipt.json")
    r = parse(raw)
    a = src.json(E3 + "audit.json")
    need(r["attempts"] == a["attempts"] == 1 and r["completed"] == r["predicted"] == list(CLASSES)
         and not r["not_scored"] and r["exit"] == a["cli_exit"] == a["public_exit"] == 0
         and r["verdict"] == "GO_PHASE_EFFICIENCY_EXPLORATORY"
         and a["status"] == "PASS" and sha(raw) == a["receipt_sha256"]
         and a["all_ten_sealed_before_first_target_or_weight"] is True,
         "E3 one-shot receipt and audit")
    need(len(r["outputs"]) == 110 and set(a["additional_tables"]) ==
         {"fixed.csv", "groups.csv", "mse.csv", "points.csv"}, "E3 checksum declarations")
    # Reference hashes are not permissions. Unneeded archived files, including
    # private-hash records and access logs, are never opened.
    e3_shas = {E3 + k: v for k, v in {**r["outputs"], **a["additional_tables"]}.items()}
    slices = src.json(NORMAL + "fit/slices.json")
    need(len(slices) == 10 and all(sorted(map(int, s)) == list(range(12))
        for s in slices.values()), "frozen 120-category/view schedule")
    checked = {"normal": 0, "e3": 0}
    for path in sorted(allowed() & (set(normal_shas) | set(e3_shas))):
        expected = (normal_shas | e3_shas)[path]
        need(sha(src.bytes(path)) == expected, "parent seal payload mismatch: " + path)
        checked["normal" if path.startswith(NORMAL) else "e3"] += 1
    for c in CLASSES:
        s = src.json(E3 + c + "-seal.json")
        h = s.pop("sha256")
        need(sha(json.dumps(s, sort_keys=True).encode()) == h
             and s["category"] == c and set(s["files"]) == METHODS
             and s["inputs"]["C20"]["slices"] == [slices[c][str(j)]["C20"] for j in range(12)],
             "E3 category prediction seal metadata: " + c)
    return {"declared_normal_outputs": len(normal_shas), "declared_e3_outputs": len(r["outputs"]),
            "verified_allowlisted_normal_outputs": checked["normal"],
            "verified_allowlisted_e3_outputs_and_supplements": checked["e3"],
            "verified_category_seal_metadata": len(CLASSES), "historical_e3_attempts": 1,
            "historical_verdict": r["verdict"], "historical_receipt_sha256": sha(raw),
            "new_historical_attempts": 0, "raw_or_private_prediction_access": False}


def prepare_freeze():
    need(git("rev-parse", "HEAD").decode().strip() == PARENT, "unexpected preparation parent")
    code = sorted([*Path("tools/attribution").glob("pairing020*.py"),
                   *Path("tests/attribution").glob("test_pairing020*.py"),
                   Path("instructions/TASK-020.md")])
    need(all(x.exists() for x in code) and len(code) >= 10, "incomplete implementation freeze")
    p = {"version": 1, "task": "TASK-020", "parent": PARENT,
         "issue": "https://github.com/xinnan369/anomaly/issues/66",
         "stage": "retrospective_public_tables", "historical_e3_replay_authorized": False,
         "seeds": {"synthetic": 420200, "historical_bootstrap": 420123}, "draws": 10000,
         "tolerance": 1e-10, "threads": 1, "inputs": {k: meta(blob(k)) for k in sorted(allowed())},
         "implementation": {x.as_posix(): meta(x.read_bytes()) for x in code}}
    need(not FREEZE.exists(), "freeze already written")
    save(FREEZE, p)


def freeze(producer):
    f = parse(blob(FREEZE.as_posix(), producer))
    need(f["parent"] == PARENT and f["version"] == 1 and f["task"] == "TASK-020"
         and f["historical_e3_replay_authorized"] is False
         and git("rev-parse", producer + "^").decode().strip() == PARENT,
         "invalid frozen producer / parent")
    for name, expected in f["implementation"].items():
        need(meta(blob(name, producer)) == expected == meta(Path(name).read_bytes()),
             "frozen source drift: " + name)
    return f


def fingerprint(producer):
    from importlib.metadata import version
    resources = {"logical_cpu_count": os.cpu_count(), "cwd_volume_available_bytes": shutil.disk_usage(".").free}
    try:
        resources["affinity_cpu_count"] = len(os.sched_getaffinity(0))
        resources["host_ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    return {"environment_type": "Dot cloud CPU" if os.environ.get("TASK020_EXECUTOR") == "Dot-cloud" else
            os.environ.get("TASK020_EXECUTOR", "unspecified"),
            "git_producer": producer, "git_dirty_at_start": False, "runtime": platform.python_version(),
            "os": platform.system(), "kernel": platform.release(), "architecture": platform.machine(),
            "libraries": {n: version(n) for n in ("numpy", "matplotlib")},
            "seeds": {"synthetic": 420200, "paired": 420123},
            "threads": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "device": "cpu", "dtype": "float64 where numerics, integers for counts", "resources": resources}



def windows_peak_rss():
    """Get Windows PeakWorkingSetSize in bytes (process working set only)."""
    if sys.platform != "win32":
        return None
    import ctypes as ct
    from ctypes import wintypes as wt
    class Counters(ct.Structure):
        _fields_ = [("cb", wt.DWORD), ("page_fault_count", wt.DWORD)] + [
            (name, ct.c_size_t) for name in ("peak_working_set", "working_set", "quota_peak_paged_pool",
                                            "quota_paged_pool", "quota_peak_non_paged_pool",
                                            "quota_non_paged_pool", "pagefile", "peak_pagefile")]
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wt.HANDLE
    psapi = ct.WinDLL("psapi", use_last_error=True)
    read = psapi.GetProcessMemoryInfo
    read.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
    read.restype = wt.BOOL
    stats = Counters()
    stats.cb = ct.sizeof(stats)
    return int(stats.peak_working_set) if read(kernel.GetCurrentProcess(), ct.byref(stats), stats.cb) else None


def run(out, executor):
    start = perf_counter()
    need(not git("status", "--porcelain"), "run from the clean producer")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["TASK020_EXECUTOR"] = executor
    os.environ["SOURCE_DATE_EPOCH"] = "0"  # deterministic SVG metadata
    producer = git("rev-parse", "HEAD").decode().strip()
    f = freeze(producer)
    src = Source(f["inputs"])
    out = out.resolve()
    need(out != Path.cwd() and Path.cwd() not in out.parents, "out must be outside the checkout")
    out.mkdir(parents=False, exist_ok=False)
    stage = "authenticate sealed public input"
    try:
        seals = sealed(src)
        from . import pairing020_design as design, pairing020_transfer as transfer, pairing020_fp as fp
        findings = {}
        for section, module in (("design", design), ("transfer", transfer), ("false_positive", fp)):
            stage = section
            findings[section] = module.run(src, out)
        save(out / "analysis.json", findings)
        stage = "figures"
        with tempfile.TemporaryDirectory(prefix="task020-mpl-") as cache:
            os.environ["MPLCONFIGDIR"] = cache
            from . import pairing020_figures as figures
            figures.run(out)
        save(out / "inputs.json", {"parent": PARENT, "actual_read": src.used, "seal_audit": seals})
        env = fingerprint(producer)
        try:
            import resource
            env["resources"]["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        except ImportError:
            env["resources"]["peak_rss_bytes"] = windows_peak_rss()
        save(out / "receipt.json", {"status": "COMPLETE_RETROSPECTIVE", "command": f"python -B -m {MODULE} run OUT --executor {executor}",
                                    "environment": env, "wall_seconds": perf_counter() - start,
                                    "versions_bound": str(FREEZE), "new_historical_attempts": 0,
                                    "decision_override": False, "metric_rescoring": False,
                                    "external_experimental_download_bytes": 0})
        save(out / "outputs.json", {x.name: meta(x.read_bytes()) for x in sorted(out.iterdir())})
    except Exception as e:
        save(out / "failure.json", {"status": "BLOCKED", "section": stage, "exception": type(e).__name__,
                                   "message": str(e), "producer": producer,
                                   "new_historical_attempts": 0,
                                   "elapsed_seconds": perf_counter() - start})
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="command", required=True)
    sp.add_parser("freeze-inputs")
    r = sp.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--executor", choices=("Dot-cloud", "Dot-native-Windows"), default="Dot-cloud")
    a = sp.add_parser("audit")
    a.add_argument("archive", type=Path)
    args = p.parse_args(argv)
    if args.command == "freeze-inputs":
        prepare_freeze()
    elif args.command == "run":
        run(args.out, args.executor)
    else:
        from .pairing020_audit import audit
        print(json.dumps(audit(args.archive), sort_keys=True))


if __name__ == "__main__":
    main()
