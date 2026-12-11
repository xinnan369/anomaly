"""Score registered test caches with the accepted normal-only ST-NRC function and scales."""

import argparse
import gzip
import json
import shutil
from pathlib import Path
import time

import numpy as np

from tools.attribution import st_nrc_run as normal
from tools.attribution import st_nrc_math as math
from tools.attribution.vicr_inventory import csv_rows, ensure, ordered_groups, read_json
from tools.comprehensive.offline import enable_offline

ROOT = normal.REPO / "results/st_nrc_real_defect"
RAW = math.METHODS
ST = normal.RESULTS
ALIASES = (
    "T0",
    "T1",
    "T2",
    "T3",
    "T4",
    "r0_shared",
    "T8",
    "T9",
    "T5",
    "T11",
    "T10",
    "T6",
    "T7",
)


def binding():
    cfg = read_json(ROOT / "frozen.json")
    for path, digest in cfg["inherited_sha256"].items():
        ensure(
            normal.digest_bytes_from_git(normal.REPO / path) == digest,
            f"parent blob changed: {path}",
        )
        work = (normal.REPO / path).read_bytes()
        if path.endswith((".py", ".json", ".csv")):
            work = work.replace(b"\r\n", b"\n")
        ensure(
            __import__("hashlib").sha256(work).hexdigest() == digest,
            f"dirty inherited input: {path}",
        )
    ensure(
        normal.digest_bytes_from_git(ROOT / "frozen.json")
        == normal.digest(ROOT / "frozen.json"),
        "unfrozen evaluation settings",
    )
    return cfg


def bank_for(args, cat, inv, split):
    return np.load(
        args.stage004 / inv[cat, split]["registered_path"] / "features.npy",
        mmap_mode="r",
        allow_pickle=False,
    )


def frozen_normal_check(args, manifest, folds, inv, scales, perms):
    # A single preselected normal view from its archived result, no fitting or calibration.
    cat = "Bird"
    ident = folds[cat]["development"][0]
    ids, _ = ordered_groups(manifest["train"][cat], cat)
    index = {x: i for i, x in enumerate(sorted(ids))}
    arr = bank_for(args, cat, inv, "train")
    ref, _ = normal.view_block(arr, index, folds[cat]["fit"], 0)
    query, _ = normal.view_block(arr, index, [ident], 0)
    raw, diag = math.score(
        query[:, :, 0],
        ref,
        scales[cat][0]["gamma"],
        perms["identity"][cat]["full"],
        perms["spatial"],
    )
    saved = args.normal_output / "development-Bird-maps.npz"
    evidence = read_json(ST / "external-hashes.json")[saved.name]
    ensure(normal.digest(saved) == evidence["sha256"], "normal archive hash changed")
    with np.load(saved, allow_pickle=False) as history:
        errors = {
            "raw": float(np.max(np.abs(history["raw"][0, 0] - raw))),
            "calibrated": float(
                np.max(
                    np.abs(
                        history["standardized"][0, 0] - normal.maps(raw, scales[cat][0])
                    )
                )
            ),
            "diagnostic": float(np.max(np.abs(history["diagnostics"][0, 0] - diag))),
        }
    ensure(
        errors["raw"] <= 2e-6
        and errors["calibrated"] <= 2e-4
        and errors["diagnostic"] == 0,
        f"normal archive view differs: {errors}",
    )
    normal.write(
        args.output / "normal-regression.json",
        {
            "category": cat,
            "view": "000",
            "object_sha256": ident,
            "archive_sha256": evidence["sha256"],
            "max_errors": errors,
        },
    )


def score(args, cfg, manifest, folds, inv, scales, thresholds, perms, audit):
    started = time.monotonic()
    seal = read_json(ROOT / "asset-seal.json")
    ensure(
        seal["sha256"] == normal.digest(args.output / "assets.json"),
        "asset audit not sealed",
    )
    ensure(
        (args.output / "normal-regression.json").is_file(), "normal regression missing"
    )
    for cat in sorted(folds):
        target = args.output / f"{cat}-targets.npz"
        mask_record = next(row for row in audit["masks"] if row["category"] == cat)
        ensure(
            normal.digest(target) == mask_record["mask_bundle_sha256"],
            "mask bundle changed",
        )
        with np.load(target, allow_pickle=False) as labels:
            object_ids = labels["objects"].tolist()  # No scores use labels or masks.
        idx_train, _ = ordered_groups(manifest["train"][cat], cat)
        idx_test, _ = ordered_groups(manifest["test"][cat], cat)
        fit = folds[cat]["fit"]
        ensure(
            set(object_ids) == idx_test
            and idx_train.isdisjoint(idx_test)
            and len(fit) == 18
            and set(fit) <= idx_train,
            "retrieval access roles changed",
        )
        ids_train = {x: i for i, x in enumerate(sorted(idx_train))}
        ids_test = {x: i for i, x in enumerate(sorted(idx_test))}
        ensure(
            tuple(thresholds[cat]["methods"]) == math.CALIBRATED + math.FUSED,
            "method/threshold order mismatch",
        )
        train, test = (bank_for(args, cat, inv, split) for split in ("train", "test"))
        folder = args.output / "scores" / cat
        folder.mkdir(parents=True, exist_ok=True)
        for view in range(12):
            saved = folder / f"view-{view:02d}.npz"
            receipt = saved.with_suffix(".json")
            if receipt.exists():
                prior = read_json(receipt)
                ensure(
                    prior["sha256"] == normal.digest(saved)
                    and prior["objects"] == object_ids,
                    "completed view score differs",
                )
                continue
            ensure(not saved.exists(), "preserve orphaned output before resuming")
            used = sum(p.stat().st_size for p in args.output.rglob("*") if p.is_file())
            if (
                used >= cfg["output_bytes"]
                or shutil.disk_usage(args.output).free < cfg["reserve_free_bytes"]
            ):
                raise RuntimeError("BLOCKED_RESOURCE: output budget exceeded")
            before = time.monotonic()
            ref, _ = normal.view_block(train, ids_train, fit, view)
            raw = np.empty((len(object_ids), len(RAW), 256))
            calibrated = np.empty((len(object_ids), len(ALIASES), 256))
            diag = np.empty((len(object_ids), 256, 38))
            summaries = []
            for begin in range(0, len(object_ids), 10):
                query, norm = normal.view_block(
                    test, ids_test, object_ids[begin : begin + 10], view
                )
                summaries.append(norm)
                for local in range(query.shape[2]):
                    j = begin + local
                    math.reference_indices(fit, object_ids[j], False)
                    raw[j], diag[j] = math.score(
                        query[:, :, local],
                        ref,
                        scales[cat][view]["gamma"],
                        perms["identity"][cat]["full"],
                        perms["spatial"],
                    )
                    calibrated[j] = normal.maps(raw[j], scales[cat][view])
                    ensure(
                        np.isfinite(calibrated[j]).all() and np.isfinite(raw[j]).all(),
                        "nonfinite scores",
                    )
                    if (
                        time.monotonic() - started > cfg["score_wall_seconds"]
                        or normal.resource() > cfg["host_rss_bytes"]
                    ):
                        raise RuntimeError("BLOCKED_RESOURCE: score budget exceeded")
            with saved.open("xb") as f:
                np.savez_compressed(f, raw=raw, calibrated=calibrated, diagnostics=diag)
            normal.write(
                receipt,
                {
                    "category": cat,
                    "view": view,
                    "objects": object_ids,
                    "seconds": time.monotonic() - before,
                    "sha256": normal.digest(saved),
                    "peak_rss_bytes": normal.resource(),
                    "fp16_to_fp32_norms": summaries,
                },
            )
            print(cat, view, round(time.monotonic() - before, 3), flush=True)
    normal.write(
        args.output / "score-status.json",
        {
            "status": "PASS",
            "categories": len(folds),
            "views": audit["counts"]["views"],
            "seconds": time.monotonic() - started,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("regression", "score"))
    for name in ("manifest", "stage004", "output", "normal-output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    cfg = binding()
    audit = read_json(args.output / "assets.json")
    ensure(audit["status"] == "PASS", "asset integrity gate not passed")
    manifest = read_json(args.manifest)
    folds = read_json(normal.FIT_SPLIT)["folds"]
    inv = {(row["category"], row["split"]): row for row in csv_rows(normal.INVENTORY)}
    scales = read_json(ST / "fit.json")["classes"]
    thresh = read_json(ST / "calibration.json")["classes"]
    perms = json.loads(gzip.decompress((ST / "permutations.json.gz").read_bytes()))
    if args.phase == "regression":
        frozen_normal_check(args, manifest, folds, inv, scales, perms)
    else:
        score(args, cfg, manifest, folds, inv, scales, thresh, perms, audit)


if __name__ == "__main__":
    main()
