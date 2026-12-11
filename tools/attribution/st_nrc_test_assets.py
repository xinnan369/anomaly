"""Bind TASK-008C3 to the accepted normal fit, official cache and P2 union masks."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.attribution import st_nrc_run as normal
from tools.attribution.p2_evaluate import mask_sequence
from tools.attribution.p2_run import registered
from tools.attribution.vicr_inventory import (
    MANIFEST_SHA,
    P0,
    REPO,
    csv_rows,
    ensure,
    header,
    ordered_groups,
    read_json,
)
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import roots

HISTORY = REPO / "results/real_defect_evaluation"
ST = REPO / "results/st_nrc_mechanism"


def add_args(parser):
    for option in (
        "manifest",
        "stage004",
        "initial",
        "bird",
        "holdout",
        "p2",
        "output",
    ):
        parser.add_argument("--" + option, type=Path, required=True)


def asset_setup(args):
    ensure(normal.digest(args.manifest) == MANIFEST_SHA, "official manifest changed")
    source = read_json(args.manifest)
    folds = registered(source, read_json(P0 / "frozen.json"))
    seal = read_json(args.stage004 / "run-v2/freeze.json")
    ensure(
        normal.digest(args.stage004 / "run-v2/freeze.json")
        == read_json(ST / "frozen.json")["bindings"]["upstream_freeze"],
        "cache seal changed",
    )
    history = read_json(HISTORY / "external-hashes.json")
    return source, folds, seal, history


def bound_history(args, history, relative):
    file = args.p2 / relative
    expected = history[f"attempt-2/{relative}"]
    ensure(
        file.stat().st_size == expected["bytes"]
        and normal.digest(file) == expected["sha256"],
        f"P2 evidence mismatch: {relative}",
    )
    return read_json(file)


def cache(args, source, seal, row):
    cat, split = row["category"], row["split"]
    ids, order = ordered_groups(source[split][cat], cat)
    folder = args.stage004 / row["registered_path"]
    ensure(folder.name == split + "-features", "cache scope mismatch")
    array, meta = folder / "features.npy", folder / "features.json"
    starting = perf_counter()
    cfg = read_json(meta)
    bind = cfg["binding"]
    with array.open("rb") as stream:
        hdr, offset = header(stream)
    shape = (len(order), 3, 256, 768)
    order_sha = hashlib.sha256("".join(p + "\n" for p in order).encode()).hexdigest()
    ensure(
        cfg["status"] == "PASS"
        and cfg["position"] == len(order)
        and bind["shape"] == list(shape)
        and bind["layers"] == [4, 8, 12]
        and bind["dtype"] == "float16"
        and array.stat().st_size
        == cfg["bytes"]
        == int(row["file_bytes"])
        == offset + np.prod(shape) * 2
        and hdr == {"descr": "<f2", "fortran_order": False, "shape": shape}
        and normal.digest(meta) == row["metadata_sha256"]
        and order_sha == bind["order_sha256"] == row["order_sha256"]
        and bind["source"]
        == {
            "revision": row["release"],
            "weights": row["weight_historical_sha256"],
            "encoder": row["encoder_sha256"],
        }
        and seal["git_sha"] == row["run_seal_commit"]
        and normal.digest(array) == row["array_historical_sha256"] == cfg["sha256"],
        f"{cat}/{split}: cache integrity or binding differs",
    )
    out = dict(row)
    out.update(
        actual_sha256=cfg["sha256"],
        scan_seconds=perf_counter() - starting,
        objects_verified=len(ids),
    )
    return out


def asset_audit(args):
    start = perf_counter()
    source, folds, seal, history = asset_setup(args)
    checks, masks_report = [], []
    for row in csv_rows(normal.INVENTORY):
        record = cache(args, source, seal, row)
        checks.append(record)
        print(row["category"], row["split"], record["scan_seconds"], flush=True)
    ensure(len(checks) == 20, "expected 20 bound caches")
    for cat, (_, groups, _) in sorted(folds.items()):
        ordering = bound_history(args, history, f"test/{cat}/ordering.json")
        past = bound_history(args, history, f"metrics/{cat}/receipt.json")
        objects = ordering["objects"]
        ensure(
            ordering["views"] == [f"{v:03d}" for v in range(0, 360, 30)],
            "P2 view order differs",
        )
        ensure(
            set(objects) == {g.identity for g in groups}
            and len(objects) == len(set(objects)),
            "P2 ID order differs",
        )
        masks, labels, meta, _ = mask_sequence(
            groups, roots(cat, args.initial, args.bird, args.holdout), objects
        )
        sha = hashlib.sha256(masks.tobytes()).hexdigest()
        ensure(
            sha == past["mask_sha256"] and masks.shape == (len(objects), 12, 224, 224),
            f"{cat}: fused masks changed",
        )
        target = masks.any(axis=(2, 3))
        np.savez_compressed(
            args.output / f"{cat}-targets.npz",
            objects=np.asarray(objects),
            masks=masks,
            labels=labels,
            metadata=meta,
        )
        masks_report.append(
            {
                "category": cat,
                "mask_sha256": sha,
                "objects": len(objects),
                "normal": int((labels == 0).sum()),
                "anomaly": int((labels == 1).sum()),
                "views": int(target.size),
                "disagree": int((target != meta).sum()),
                "mask_bundle_sha256": normal.digest(args.output / f"{cat}-targets.npz"),
            }
        )
        print(cat, "mask pass", flush=True)
    totals = {
        k: sum(r[k] for r in masks_report)
        for k in ("objects", "normal", "anomaly", "views", "disagree")
    }
    ensure(
        {k: totals[k] for k in ("objects", "normal", "anomaly", "views")}
        == {"objects": 699, "normal": 200, "anomaly": 499, "views": 8388},
        "registered totals differ",
    )
    normal.write(
        args.output / "assets.json",
        {
            "status": "PASS",
            "caches": checks,
            "masks": masks_report,
            "counts": totals,
            "seconds": perf_counter() - start,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    args = parser.parse_args()
    enable_offline()
    ensure(
        not args.output.resolve().is_relative_to(REPO),
        "outputs must stay outside the repository",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    asset_audit(args)


if __name__ == "__main__":
    main()
