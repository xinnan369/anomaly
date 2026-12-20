"""TASK-019 supplemental E0 only. Run from the repository root in WSL.
Read normal archive bytes for digests and ZIP member names only. No real stage entry.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
from pathlib import Path
import resource
import shutil
import time
import warnings
from zipfile import ZipFile

# Historical normal-archive CLI is disabled before any dependency import.
if __name__ == "__main__":
    raise SystemExit("BLOCKED_UNAUTHORIZED: original archive validator is disabled; synthetic E0 only")

import adeval
import numpy as np
import scipy
import torch
from adeval.iterative_cuda import EvalAccumulator

from tools.attribution import miispr_math as mm
from tools.attribution import phase_run as r
from tools.attribution.p2_metrics import region_histograms
from tools.attribution.phase_evaluation import evaluate_class, region_integral

FROZEN = "7c845f9f14f750fe74a3aecac249a7f0539aced0adb24c530430663380056b09"
ROLES = {"fit": "fit3", "calibration": "calibration3", "development": "development4"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def stage_files(root, stage):
    r.reject_real()
    # The private allow-list comes entirely from fixed role, category and view constants.
    attempt = ROLES[stage]
    directory = root / attempt
    check(not directory.is_symlink() and directory.resolve() == directory, "role path")
    sealed = r.read(r.HIST / (stage + "-seal.json"))
    old = r.read(r.FA / (stage + "-seal.json"))
    check(sealed["attempt"] == attempt, "attempt")
    for base, seal in ((r.HIST, sealed), (r.FA, old)):
        check(seal["stage"] == stage and seal["status"] == "PASS", "seal status")
        for name, digest in seal["outputs"].items():
            check(
                Path(name).name == name and not name.startswith("test"),
                "normal manifest",
            )
            check(r.digest(base / name, True) == digest, "normal seal hash")
    prior = r.rows(r.FA / (stage + "-inputs.csv"))
    inputs = {Path(row["path"]).name: row for row in prior}
    check(len(inputs) == len(prior), "duplicate registration")
    replay = r.rows(r.FA / (stage + "-replay.csv"))
    # Archive constructor and ids only process public normal registrations.
    meta = r.Archive(stage, None, None, None)
    check(len(meta.bind) == len(replay) == 120, "normal bindings")
    seen = set()
    for a, b in zip(
        sorted(meta.bind, key=lambda v: (v["category"], v["view"])),
        sorted(replay, key=lambda v: (v["category"], v["view"])),
        strict=True,
    ):
        check(
            all(a[k] == b[k] for k in ("category", "view", "ids", "n")), "014 identity"
        )
        c, j = a["category"], int(a["view"])
        check(a["source"] == meta.bank[c][j]["bank"][0]["sha256"], "reference")
        seen.add((c, j))
    check(seen == {(c, j) for c in r.CLASSES for j in range(12)}, "views")
    count = sum(len(meta.ids(c)) for c in r.CLASSES)
    check(count == {"fit": 180, "calibration": 60, "development": 59}[stage], "roles")
    out = dict(
        attempt=attempt,
        objects=count,
        view_bindings=len(seen),
        lights=0,
        native=0,
        bytes=0,
        public_output_hashes=len(sealed["outputs"]) + len(old["outputs"]),
        errors={},
    )
    receipt = hashlib.sha256()
    for c in r.CLASSES:
        for j in [None, *range(12)]:
            if j is None:
                name, keys, role = c + "-native.npz", r.NATIVE_KEYS, "native"
            else:
                name, keys, role = f"{c}-{j}-lights.npz", list("01234"), "lights"
            try:
                expected = sealed["external"][name]
                row = inputs[name]
                check(Path(row["path"]).parent.name == attempt, "014 path")
                check(
                    int(row["bytes"]) == expected["bytes"]
                    and row["sha256"] == expected["sha256"],
                    "014 digest",
                )
                path = directory / name
                check(
                    not path.is_symlink() and path.is_file() and path.resolve() == path,
                    "file",
                )
                with path.open("rb") as f:
                    size = os.fstat(f.fileno()).st_size
                    check(size == expected["bytes"], "bytes")
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                    check(h == expected["sha256"], "sha256")
                    f.seek(0)
                    with ZipFile(f, "r") as z:
                        check(
                            z.namelist() == [k + ".npy" for k in keys], "member order"
                        )
                receipt.update(f"{stage}/{name} {size} {h}\n".encode())
                out["bytes"] += size
                out[role] += 1
            except (OSError, ValueError, KeyError) as exc:
                code = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    and str(exc)
                    in {
                        "014 path",
                        "014 digest",
                        "file",
                        "bytes",
                        "sha256",
                        "member order",
                    }
                    else type(exc).__name__
                )
                out["errors"][code] = out["errors"].get(code, 0) + 1
    out["manifest_sha256"] = receipt.hexdigest()
    return out


def assignments():
    matches = r.rows(r.HIST / "assignments.csv")
    check(len(matches) == 720, "lamp rows")
    for c in r.CLASSES:
        design = r.read(r.HIST / (c + "-design.json"))
        check(len(design) == 12, "lamp views")
        for j, d in enumerate(design):
            for key, groups in zip(
                ("M234", "M5"), mm.validate(d["design"])[:2], strict=True
            ):
                rows = [
                    x
                    for x in matches
                    if x["category"] == c
                    and int(x["view_index"]) == j
                    and x["method"] == key
                ]
                check([x["phase"] for x in rows] == list("hvd"), "phase order")
                for row, group in zip(rows, groups, strict=True):
                    check(
                        np.array_equal(np.array(row["lamps"].split(), int) - 1, group),
                        "lamp assignment",
                    )
    bank = r.read(r.HIST / "thresholds.json")
    cuts = r.read(r.FA / "thresholds.json")
    budgets = r.rows(r.FA / "calibration-budget.csv")
    check(
        len(budgets) == 10 and {row["category"] for row in budgets} == set(r.CLASSES),
        "budgets",
    )
    for row in budgets:
        c = row["category"]
        for k in ("A", "B", "Bcal", "P", "U", "V", "Q"):
            check(float(row[k]) == cuts[c][k], "014 threshold")
        for k, m in (("A", "M0"), ("B", "M2")):
            check(cuts[c][k] == bank[c][m]["patch"], "013 threshold")
    check(sum(int(x["K"]) for x in budgets) == 103456, "area")
    return dict(
        assignment_rows=len(matches), calibration_budget=103456, threshold_categories=10
    )


def runtime():
    """E0 synthetic controls. No access to private files or model inference."""
    torch.set_num_threads(1)
    versions = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        adeval=importlib.metadata.version("adeval"),
        scipy=scipy.__version__,
        numpy=np.__version__,
    )
    lock = Path("tools/environment/requirements-wsl2.lock").read_text().splitlines()
    check(
        "ADEval==" + versions["adeval"] in lock
        and "torch==" + versions["torch"].split("+")[0] in lock,
        "version",
    )
    for stage in ROLES:
        seal = r.read(r.HIST / (stage + "-seal.json"))
        check(
            seal["python"].split()[0] == versions["python"]
            and all(seal[k] == versions[k] for k in ["numpy", "torch"]),
            "historical environment",
        )
    for n in (32, 63):
        a = r.readout(np.ones((1, n * n), np.float32), False)
        check(a.shape == (1, 224, 224) and np.max(np.abs(a - 1.0)) < 1e-6, "readout")
    default = inspect.signature(evaluate_class).parameters["device"].default
    result = dict(
        versions=versions,
        default_device=default,
        torch_constant_readout="PASS",
        adeval_cuda=bool(adeval.HAS_CUDA),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cases=[],
    )
    for side in (16, 224):
        x = np.arange(2 * 12 * side * side, dtype=np.float32).reshape(2, 12, side, side)
        x /= np.float32(x.size)
        m = np.zeros_like(x, dtype=bool)
        m[1, 4, 3:9, 2:7] = True
        for kind, z in (("ramp", x), ("strong", x + np.float32(0.35) * m)):
            for dev in ("cpu", "cuda"):
                case = dict(side=side, fixture=kind, device=dev)
                result["cases"].append(case)
                if dev == "cuda" and not torch.cuda.is_available():
                    case["status"] = "UNAVAILABLE"
                    continue
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always")
                    try:
                        p, n, v = region_histograms(z, m, dev)
                        diff = abs(float(region_integral(p.sum(0), n.sum(0), 0.30)) - v)
                        check(np.isfinite(diff) and diff <= 1e-10, "parity")
                        case.update(status="PASS", abs_difference=diff)
                    except RuntimeError as exc:
                        if "input float and hist double" not in str(exc):
                            raise
                        case.update(
                            status="FAIL", reason="HISTOGRAM_INPUT_FLOAT_HIST_DOUBLE"
                        )
                    except ValueError as exc:
                        if "ADEval curve integral mismatch" not in str(exc):
                            raise
                        # Diagnose the nonfinite case, never replace the official metric.
                        acc = EvalAccumulator(
                            0.0,
                            1.0,
                            float(z.min()) - 1e-9,
                            float(z.max()) + 1e-9,
                            nstrips=50,
                        )
                        for arr, y in zip(z, m, strict=True):
                            acc.add_anomap_batch(
                                torch.as_tensor(arr, device=dev),
                                torch.as_tensor(y, device=dev, dtype=torch.uint8),
                            )
                        case.update(
                            status="FAIL",
                            reason="ADEVAL_CURVE_INTEGRAL_MISMATCH",
                            official_finite=bool(np.isfinite(acc._aupro())),
                        )
                    case["invalid_divide_warning"] = any(
                        "invalid value encountered in scalar divide" in str(w.message)
                        for w in ws
                    )
    result["peak_cuda_allocated_bytes"] = (
        torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    )
    return result


def main():
    r.reject_real()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-root", type=Path, required=True)
    parser.add_argument("--e0-root", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    root = args.normal_root.absolute()
    out = args.e0_root.resolve(strict=True)
    check(root.name == "task-013" and root.resolve() == root, "normal root")
    check(
        not out.is_relative_to(root) and not out.is_relative_to(Path.cwd()),
        "isolated output",
    )
    free = shutil.disk_usage(out).free
    check(free >= 30 * r.GIB, "disk")
    cfg = r.ART / "freeze.json"
    check(r.digest(cfg, True) == FROZEN and r.read(cfg) == r.frozen(), "frozen inputs")
    e0 = r.read(r.ART / "e0.json")
    check(
        e0 == r.read(out / "e0/exit.json")
        and e0["config"] == FROZEN
        and e0["status"] == "PASS",
        "receipt",
    )
    check(r.digest(out / "e0/tests.log") == e0["log_sha256"], "log hash")
    start_record = r.read(out / "e0/attempt.json")
    check(
        start_record["head"] == e0["head"] and start_record["stage"] == "e0", "attempt"
    )
    check(
        all(
            not (out / s).exists() and not (r.ART / (s + "-seal.json")).exists()
            for s in r.STAGES
        ),
        "real stage exists",
    )
    roles = {s: stage_files(root, s) for s in ROLES}
    registry = assignments()
    probes = runtime()
    after = shutil.disk_usage(out).free
    status = "PASS"
    if any(
        z["errors"] or z["lights"] != 120 or z["native"] != 10 for z in roles.values()
    ):
        status = "BLOCKED_ASSET"
    elif any(z["status"] != "PASS" for z in probes["cases"]):
        status = "BLOCKED_IMPLEMENTATION"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if after < 30 * r.GIB or max(peak, probes["peak_cuda_allocated_bytes"]) > 8 * r.GIB:
        status = "BLOCKED_RESOURCE"
    receipt = dict(
        scope="E0_ONLY",
        started_utc=stamp,
        registered=e0,
        registered_start=start_record["utc"],
        bindings=len(r.read(cfg)["bindings"]),
        supplementary_readiness=status,
        normal_archives=roles,
        normal_registry=registry,
        synthetic_runtime=probes,
        peak_rss_bytes=peak,
        required_free_bytes=30 * r.GIB,
        free_before=free,
        free_after=after,
        supplemental_seconds=round(time.monotonic() - start, 3),
        private_access="normal NPZ byte streams and ZIP directories only",
        private_test_open_count=0,
        score_arrays_decoded=0,
        experiment_download_bytes=0,
        physical_stages={s: "NOT_RUN" for s in r.STAGES},
        release_authorized=False,
    )
    print(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False))
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
