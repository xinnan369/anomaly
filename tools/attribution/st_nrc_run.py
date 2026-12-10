"""Execute the normal-only ST-NRC stages in separate, hash-bound commits."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from tools.attribution import st_nrc_math as math
from tools.attribution.vicr_inventory import (
    REPO,
    P0,
    MANIFEST_SHA,
    csv_rows,
    csv_write,
    ensure,
    header,
    ordered_groups,
    read_json,
)
from tools.comprehensive.offline import enable_offline

RESULTS = REPO / "results/st_nrc_mechanism"
FIT_SPLIT = REPO / "results/mechanism_audit/frozen-splits.json"
INVENTORY = REPO / "results/vicr_audit/feature-cache-inventory.csv"
CONFIG = RESULTS / "frozen.json"
ROLES = ("fit", "calibration", "development")
COMPARISONS = (
    ("H1", "T1", "T2", -1, 0.05),
    ("H2-id", "T3", "T6_E_id", 1, 0.02),
    ("H2-spatial", "T4", "T7_E_joint", 1, 0.02),
    ("ring_control", "T4", "T7_ring_joint", 1, 0.0),
)
WALL_LIMIT = 5400
WORKING_SET_LIMIT = 8 * (1024**3)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode().strip()


def committed(path, expected):
    phase = json.loads(git("show", f"HEAD:results/st_nrc_mechanism/{expected}"))
    ensure(
        phase["sha256"] == digest(path),
        f"unfrozen or modified stage input: {path.name}",
    )


def resource():
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (field, ctypes.c_size_t)
            for field in (
                "peak_ws",
                "ws",
                "quota_peak_paged",
                "quota_paged",
                "quota_peak_nonpaged",
                "quota_nonpaged",
                "pagefile",
                "peak_private",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    get_memory.restype = ctypes.c_int
    ensure(
        get_memory(handle(), ctypes.byref(counters), counters.cb),
        "could not query process memory",
    )
    return counters.peak_ws


def gate(start):
    if time.monotonic() - start > WALL_LIMIT or resource() > WORKING_SET_LIMIT:
        raise RuntimeError("BLOCKED_RESOURCE: per-stage Windows CPU budget exceeded")


def inputs(args):
    cfg = read_json(CONFIG)
    for key, path in (
        ("splits", FIT_SPLIT),
        ("inventory", INVENTORY),
        ("p0_ledger", P0 / "object-history.csv"),
    ):
        ensure(digest(path) == cfg["bindings"][key], f"historical {key} changed")
    ensure(digest(args.manifest) == MANIFEST_SHA, "fixed manifest changed")
    folds = read_json(FIT_SPLIT)["folds"]
    train = read_json(args.manifest)["train"]
    inventory = {
        row["category"]: row for row in csv_rows(INVENTORY) if row["split"] == "train"
    }
    ledger = defaultdict(set)
    for row in csv_rows(P0 / "object-history.csv"):
        if row["official_group"] == "train_good":
            ledger[row["category"]].add(row["object_sha256"])
    for category, roles in sorted(folds.items()):
        ids, paths = ordered_groups(train[category], category)
        frozen = [ident for role in ROLES for ident in roles[role]]
        ensure(
            len(ids) == len(frozen) == len(set(frozen))
            and ids == set(frozen) == ledger[category],
            f"{category}: identities, splits and P0 differ",
        )
        ensure(
            len(roles["fit"]) == 18
            and len(roles["calibration"]) == 6
            and all(
                not r["object_anomaly"] and not r["image_anomaly"]
                for r in train[category]
            ),
            f"{category}: invalid role counts or abnormal record",
        )
        row = inventory[category]
        folder = args.stage004 / row["registered_path"]
        ensure(folder.name == "train-features", "normal-only cache policy")
        array = folder / "features.npy"
        meta = folder / "features.json"
        seal_path = args.stage004 / "run-v2/freeze.json"
        ensure(
            digest(seal_path) == cfg["bindings"]["upstream_freeze"],
            "historical upstream seal changed",
        )
        seal = read_json(seal_path)
        meta_record = read_json(meta)
        order = hashlib.sha256("".join(p + "\n" for p in paths).encode()).hexdigest()
        with array.open("rb") as stream:
            info, offset = header(stream)
        shape = (len(paths), 3, 256, 768)
        binding = meta_record["binding"]
        source = binding["source"]
        ensure(
            seal["git_sha"] == row["run_seal_commit"]
            and digest(meta) == row["metadata_sha256"]
            and info == {"descr": "<f2", "shape": shape, "fortran_order": False}
            and array.stat().st_size
            == int(row["file_bytes"])
            == offset + np.prod(shape) * 2
            and meta_record["status"] == "PASS"
            and meta_record["position"] == len(paths)
            and meta_record["sha256"] == row["array_historical_sha256"]
            and binding["layers"] == [4, 8, 12]
            and binding["dtype"] == "float16"
            and binding["shape"] == list(shape)
            and binding["order_sha256"] == row["order_sha256"] == order
            and source["weights"] == row["weight_historical_sha256"]
            and source["encoder"] == row["encoder_sha256"]
            and source["revision"] == row["release"],
            f"{category}: historical file, order, header or weight binding differs",
        )
        yield (
            category,
            roles,
            {ident: i for i, ident in enumerate(sorted(ids))},
            array,
            row,
        )


def view_block(mem, index, ids, view):
    rows = np.array([index[ident] * 120 + view * 10 for ident in ids])[
        :, None
    ] + np.arange(10)
    raw = mem[rows, 1]
    normed, norms = math.normalize(raw)
    ensure(np.max(np.abs(norms - 1)) <= 0.005, "original FP16 norm exceeded 0.005")
    return normed.transpose(2, 1, 0, 3).copy(), {
        "min": float(norms.min()),
        "max": float(norms.max()),
        "mean": float(norms.mean()),
    }


def duplicate_screen(mem, index, ids):
    left, right = np.triu_indices(len(ids), 1)
    pair_totals = np.zeros(len(left))
    near = np.zeros(len(left), dtype=np.int64)
    minima = np.ones(len(left))
    for view in range(12):
        bank, _ = view_block(mem, index, ids, view)
        for start in range(0, 256, 32):
            batch = bank[start : start + 32]
            similarity = batch @ batch.swapaxes(-1, -2)
            paired = similarity[..., left, right].astype(np.float64)
            pair_totals += paired.sum(axis=(0, 1))
            near += (paired >= 0.9995).sum(axis=(0, 1))
            minima = np.minimum(minima, paired.min(axis=(0, 1)))
    count = 12 * 10 * 256
    rows = [
        {
            "fit_a": ids[a],
            "fit_b": ids[b],
            "aligned_mean_cosine": float(pair_totals[i] / count),
            "near_patch_fraction": float(near[i] / count),
            "minimum_cosine": float(minima[i]),
            "suspect": bool(pair_totals[i] / count >= 0.999 or near[i] / count >= 0.9),
        }
        for i, (a, b) in enumerate(zip(left, right, strict=True))
    ]
    # Exact frame reuse is checked separately on all three cached layers.
    frame_lookup = {}
    exact = []
    for ident in ids:
        origin = index[ident] * 120
        for frame in range(120):
            token = hashlib.sha256(mem[origin + frame].tobytes()).hexdigest()
            previous = frame_lookup.setdefault(token, (ident, frame))
            if previous[0] != ident:
                exact.append((previous[0], previous[1], ident, frame, token))
    return rows, exact


def audit(args, start):
    records, duplicates = [], []
    for category, roles, index, array, row in inputs(args):
        before = time.monotonic()
        actual = digest(array)
        ensure(
            actual == row["array_historical_sha256"],
            f"{category}: full cache SHA mismatch",
        )
        hash_seconds = time.monotonic() - before
        mem = np.load(array, mmap_mode="r", allow_pickle=False)
        pairs, exact = duplicate_screen(mem, index, roles["fit"])
        duplicates.extend({"category": category, **pair} for pair in pairs)
        record = {
            "category": category,
            "sha256": actual,
            "bytes": array.stat().st_size,
            "shape": list(mem.shape),
            "order_sha256": row["order_sha256"],
            "metadata_sha256": row["metadata_sha256"],
            "weights_sha256": row["weight_historical_sha256"],
            "encoder_sha256": row["encoder_sha256"],
            "release": row["release"],
            "roles": {key: len(roles[key]) for key in ROLES},
            "hash_seconds": hash_seconds,
            "scan_seconds": time.monotonic() - before,
            "suspect_pairs": sum(item["suspect"] for item in pairs),
            "exact_cross_object": exact,
        }
        records.append(record)
        print(category, "verified", f"{record['scan_seconds']:.2f}s", flush=True)
        gate(start)
    csv_write(args.output / "fit-identity-pairs.csv", duplicates)
    blocked = any(r["suspect_pairs"] or r["exact_cross_object"] for r in records)
    write(
        args.output / "audit.json",
        {
            "status": "BLOCKED_IDENTITY" if blocked else "PASS",
            "caches": records,
            "read_test_arrays": 0,
            "peak_rss_bytes": resource(),
            "seconds": time.monotonic() - start,
            "value_validation": "Block8 fit scanned; cal/dev value checks deferred until authorized phase",
        },
    )
    ensure(
        not blocked, "BLOCKED_IDENTITY: inspect preserved suspects before any fitting"
    )


def gamma_for(bank):
    count = bank.shape[2]
    distances = np.empty((256, 10, count, count), dtype=np.float32)
    chunk = 64
    for start in range(0, 256, chunk):
        x = bank[start : start + chunk]
        distances[start : start + chunk] = np.maximum(
            2 - 2 * (x @ x.swapaxes(-1, -2)), 0
        )
    return float(
        0.05 * max(np.median(distances[..., ~np.eye(count, dtype=bool)]), 1e-6)
    )


def standardized(raw, scale):
    return (raw[:8] - np.array(scale["median"])[:, None]) / np.array(scale["mad"])[
        :, None
    ]


def maps(raw, scale):
    z = standardized(raw, scale)

    def adjust(raw_map, j):
        return (raw_map - scale["median"][j]) / scale["mad"][j]

    return np.vstack(
        (
            z,
            z[[2, 6, 7]].mean(axis=0),
            z[[2, 7]].mean(axis=0),
            z[[2, 6]].mean(axis=0),
            (z[2] + adjust(raw[10], 6) + adjust(raw[11], 7)) / 3,
            (z[2] + z[6] + adjust(raw[13], 7)) / 3,
        )
    )


def quantiles(salience):
    return np.quantile(
        salience.reshape(len(salience), -1), 0.99, axis=1, method="higher"
    )


def score_stage(args, start):
    stage = args.stage
    committed(args.output / "audit.json", "audit-seal.json")
    ensure(read_json(args.output / "audit.json")["status"] == "PASS", "E0 not passed")
    perm_path = RESULTS / "permutations.json.gz"
    ensure(
        digest(perm_path) == digest_bytes_from_git(perm_path),
        "permutations changed after freeze",
    )
    perm = json.loads(gzip.decompress(perm_path.read_bytes()))
    previous = {}
    if stage != "fit":
        committed(args.output / "fit.json", "fit-seal.json")
        previous = read_json(args.output / "fit.json")["classes"]
    thresholds = {}
    if stage == "development":
        committed(args.output / "calibration.json", "calibration-seal.json")
        thresholds = read_json(args.output / "calibration.json")["classes"]
    summaries, norms, patch_rows, by_class, classes = [], [], [], {}, {}
    boot_readouts = {}
    lamp_rows = []
    query_number = 0
    for category, roles, index, array, _ in inputs(args):
        category_start = time.monotonic()
        fit_ids = roles["fit"]
        query_ids = roles[stage]
        fit = stage == "fit"
        raw_maps = np.empty(
            (len(query_ids), 12, len(math.METHODS), 256), dtype=np.float64
        )
        calibrated_maps = np.zeros((len(query_ids), 12, 13, 256))
        diagnostics = np.zeros((len(query_ids), 12, 256, 38))
        views = []
        mmap = np.load(array, mmap_mode="r", allow_pickle=False)
        for view in range(12):
            read_start = time.monotonic()
            ref, ref_norm = view_block(mmap, index, fit_ids, view)
            query, q_norm = (
                (ref, ref_norm) if fit else view_block(mmap, index, query_ids, view)
            )
            norms.append(
                {
                    "category": category,
                    "view": view,
                    "role": stage,
                    "read_seconds": time.monotonic() - read_start,
                    **q_norm,
                }
            )
            if fit:
                gamma = gamma_for(ref)
            else:
                gamma = previous[category][view]["gamma"]
            for number, ident in enumerate(query_ids):
                indices = math.reference_indices(fit_ids, ident, fit)
                identity = perm["identity"][category][ident if fit else "full"]
                probe_start = time.monotonic()
                raw, diag = math.score(
                    query[:, :, number],
                    ref[:, :, indices],
                    gamma,
                    identity,
                    perm["spatial"],
                )
                raw_maps[number, view] = raw
                diagnostics[number, view] = diag
                if query_number == 0:
                    print(
                        "first full view-query kernel seconds",
                        time.monotonic() - probe_start,
                        "peak RSS bytes",
                        resource(),
                        flush=True,
                    )
                query_number += 1
                gate(start)
            if fit:
                object_means = raw_maps[:, view, :8].mean(axis=-1)
                median = np.median(object_means, axis=0)
                mad = np.median(np.abs(object_means - median), axis=0)
                scale = {
                    "median": median.tolist(),
                    "raw_mad": mad.tolist(),
                    "mad": np.maximum(mad, 1e-6).tolist(),
                    "gamma": gamma,
                }
            else:
                scale = previous[category][view]
            views.append(scale)
            for number, raw in enumerate(raw_maps[:, view]):
                calibrated_maps[number, view] = maps(raw, scale)
        per_object = raw_maps.mean(axis=(1, 3))
        by_class[category] = per_object
        scores = calibrated_maps.max(axis=-1).mean(axis=1)
        cal_names = math.CALIBRATED + math.FUSED
        if fit:
            classes[category] = views
        elif stage == "calibration":
            classes[category] = {
                "patch": np.stack(
                    [quantiles(value.transpose(1, 0, 2)) for value in calibrated_maps]
                )
                .max(axis=0)
                .tolist(),
                "object": scores.max(axis=0).tolist(),
                "methods": cal_names,
            }
        else:
            t = thresholds[category]
            ensure(t["methods"] == list(cal_names), "threshold ordering changed")
            raw_boundary = math.offsets(np.arange(256))[1].sum(axis=1) < 9
            for location, mask in (
                ("boundary", raw_boundary),
                ("interior", ~raw_boundary),
            ):
                for view in range(12):
                    for name, vec in zip(
                        (
                            "ind_center",
                            "ind_shift",
                            "legal_candidates",
                            "id_zero",
                            "spatial_zero",
                            "ring_singleton",
                            "joint_center",
                            "off_center_lamps",
                        ),
                        diagnostics[:, view, mask, :8].mean(axis=(0, 1)),
                        strict=True,
                    ):
                        patch_rows.append(
                            {
                                "category": category,
                                "view_degrees": view * 30,
                                "region": location,
                                "quantity": name,
                                "mean": float(vec),
                            }
                        )
                    lamp_values = (
                        diagnostics[:, view, mask, 8:].mean(axis=(0, 1)).reshape(3, 10)
                    )
                    for light, (center, shift, distance) in enumerate(lamp_values.T, 1):
                        lamp_rows.append(
                            {
                                "category": category,
                                "view_degrees": view * 30,
                                "region": location,
                                "lamp": light,
                                "center_fraction": float(center),
                                "mean_displacement_patches": float(shift),
                                "mean_ind_penalized_distance": float(distance),
                            }
                        )
        for j, ident in enumerate(query_ids):
            record = {"category": category, "object_sha256": ident}
            record.update(zip(math.METHODS, map(float, per_object[j]), strict=True))
            for k, name in enumerate(cal_names):
                record[f"{name}_normal_object_score"] = float(scores[j, k])
                if stage == "development":
                    record[f"{name}_overpatch"] = float(
                        (
                            calibrated_maps[j, :, k] > thresholds[category]["patch"][k]
                        ).mean()
                    )
                    record[f"{name}_overobject"] = int(
                        scores[j, k] > thresholds[category]["object"][k]
                    )
            summaries.append(record)
        np.savez_compressed(
            args.output / f"{stage}-{category}-maps.npz",
            raw=raw_maps,
            standardized=calibrated_maps,
            diagnostics=diagnostics,
        )
        print(category, stage, f"{time.monotonic() - category_start:.2f}s", flush=True)
        gate(start)
    if stage == "development":
        comparisons = [
            (n, math.METHODS.index(b), math.METHODS.index(a), s, t)
            for n, b, a, s, t in COMPARISONS
        ]
        boot_readouts = math.effects(by_class, comparisons)
        all_pass = all(x["decision"] == "PASS" for x in boot_readouts.values())
        mad_floors = sum(
            value < 1e-6
            for views in previous.values()
            for scale in views
            for value in scale["raw_mad"]
        )
        classes = {
            "effects": boot_readouts,
            "decision": "GO_NORMAL_MECHANISM"
            if all_pass and not mad_floors
            else "REVISE",
            "scale_floors": mad_floors,
        }
        csv_write(args.output / "development-patch-diagnostics.csv", patch_rows)
        csv_write(args.output / "development-lamp-diagnostics.csv", lamp_rows)
    csv_write(args.output / f"{stage}-objects.csv", summaries)
    csv_write(args.output / f"{stage}-norms.csv", norms)
    write(
        args.output / f"{stage}.json",
        {
            "classes": classes,
            "seconds": time.monotonic() - start,
            "peak_rss_bytes": resource(),
            "observations": len(summaries),
            "seed": math.SEED,
        },
    )


def digest_bytes_from_git(path):
    blob = subprocess.check_output(
        ["git", "show", f"HEAD:{path.relative_to(REPO).as_posix()}"], cwd=REPO
    )
    return hashlib.sha256(blob).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", *ROLES))
    for name in ("manifest", "stage004", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    ensure(
        os.name == "nt" and os.environ.get("OPENBLAS_NUM_THREADS") == "4",
        "use frozen Windows CPU environment",
    )
    ensure(
        not args.output.resolve().is_relative_to(REPO),
        "results must be stored outside Git",
    )
    ensure(
        digest(CONFIG) == digest_bytes_from_git(CONFIG),
        "configuration must be committed",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.stage}.claim").open("x", encoding="utf-8") as lock:
        lock.write(git("rev-parse", "HEAD") + "\n")
    start = time.monotonic()
    if args.stage == "audit":
        audit(args, start)
    else:
        score_stage(args, start)


if __name__ == "__main__":
    main()
