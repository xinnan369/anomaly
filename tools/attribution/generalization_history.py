"""Construct the blinded P0 history ledger and verify existing cache metadata."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import (
    MANIFEST,
    REPO,
    RELEASE,
    UPSTREAM,
    WEIGHT,
    roots,
    scope_for,
)
from vicad_syn.data.manifest import groups, split_ids
from vicad_syn.experiment import check, digest, read_json, write_json

INITIAL = {"Car", "Cube", "Doll", "Ring"}
ROOT = REPO / "results"
RUNTIME = (
    "data/ad_dataset.py",
    "util/m2ad_utils.py",
    "util/metric.py",
    "configs/benchmark/inpformer/inpformer_100e.py",
)


def read_cases(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {(row["category"], row["object"]) for row in csv.DictReader(handle)}


def roles(category, rows, split, dev, obs, calibration_case, atlas_rgb, donors):
    normal_ledger = {identity: part for part, ids in dev.items() for identity in ids}
    check(
        sum(map(len, dev.values())) == len(normal_ledger),
        "fit/calibration/development overlap",
    )
    if split == "train":
        full = {g.identity for g in rows}
        check(
            set(normal_ledger) == full, "registered roles do not cover the normal fold"
        )
        fitted, _ = split_ids(rows, 42, 24) if category in INITIAL else (set(), set())
    for key in sorted({g.identity for g in rows}):
        row = next(g.records[0] for g in rows if g.identity == key)
        baseline = "train" if split == "train" else "formal"
        tags = {
            "TASK001": "release_inventory",
            "TASK002": baseline if category in INITIAL else "unused_under_protocol",
            "TASK003": baseline if category in INITIAL else "unused_under_protocol",
            "TASK004": baseline,
            "TASK005": (
                "historical_train_or_reference_reused"
                if category in INITIAL
                else "train_reference"
            )
            if split == "train"
            else "formal_existing_or_new",
            "TASK006A": "historical_real_labels_masks"
            if split == "test"
            else normal_ledger[key],
            "TASK006B_LRI": "unused_under_protocol"
            if split == "test"
            else normal_ledger[key],
            "TASK007A": "unused_under_protocol"
            if split == "test"
            else normal_ledger[key],
            "TASK007A2": "unused_under_protocol"
            if split == "test"
            else normal_ledger[key],
            "TASK007A3_P0": "asset_audit",
        }
        if split == "train" and category in INITIAL:
            tags["TASK003"] += ";development_fit" if key in fitted else ";validation"
            tags["TASK004"] += (
                ";proxy_fit" if key in fitted else ";development_selection_synthetic"
            )
        if (category, key) in obs:
            tags["TASK006A"] += ";E3_real_mask_or_normal_pseudoroi"
        if (category, key) in calibration_case:
            tags["TASK006A"] += ";E6_case"
        if split == "train" and normal_ledger[key] == "development":
            tags["TASK006B_LRI"] += ";synthetic_features"
            tags["TASK007A"] += ";synthetic_rgb"
            tags["TASK007A2"] += ";synthetic_rgb"
        if (category, key) in atlas_rgb:
            tags["TASK006B_LRI"] += ";synthetic_rgb_subset"
        if key in donors:
            tags["TASK007A2"] += ";fit_rgb_donor"
        yield {
            "category": category,
            "object_sha256": key,
            "official_group": "train_good"
            if split == "train"
            else ("test_ng" if row["object_anomaly"] else "test_good"),
            "independent_status": "USED_HISTORICALLY",
            "subclass": "UNKNOWN",
            **tags,
        }


def inspect_cache(folder, group, base):
    path = folder / "features.npy"
    meta = read_json(folder / "features.json")
    binding = meta["binding"]
    keys = {
        "order_sha256": sha256(
            "".join(p + "\n" for row in group for p in row.paths).encode()
        ).hexdigest(),
        "layers": [4, 8, 12],
        "shape": [len(group) * 10, 3, 256, 768],
        "dtype": "float16",
    }
    check(
        all(binding.get(k) == v for k, v in keys.items()),
        "cache ordering or precision differs",
    )
    check(
        binding["source"]["revision"] == RELEASE
        and binding["source"]["weights"] == base["backbone_sha256"],
        "feature binding differs",
    )
    return {
        "shape": binding["shape"],
        "dtype": binding["dtype"],
        "encoder_sha256": binding["source"]["encoder"],
        "order_sha256": binding["order_sha256"],
        "metadata_sha256": digest(folder / "features.json"),
        "array_prior_sha256": meta["sha256"],
        "bytes": path.stat().st_size,
        "size_matches_receipt": path.stat().st_size == meta["bytes"],
    }


def git_sha(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "stage002",
        "stage004",
        "stage005",
        "stage006a",
        "stage006b",
        "output",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    enable_offline()
    check(digest(a.manifest) == MANIFEST, "manifest hash differs")
    manifest = read_json(a.manifest)
    subsets = read_json(ROOT / "mechanism_audit/frozen-splits.json")["folds"]
    a2 = read_json(ROOT / "path_fusion/cases.json")
    e3 = a.stage006a / "e3/cases.csv"
    e6 = a.stage006a / "e6/cases.csv"
    rgb = read_json(a.stage006b / "rgb/receipt.json")
    obs = read_cases(e3)
    try:
        cal = read_cases(e6)
    except KeyError:
        cal = set()
    subset_rgb = set()
    rgb_cases_hashes = {}
    for cat, bucket in subsets.items():
        file = a.stage006b / "rgb" / cat / "cases.json"
        ids = {row["object"] for row in read_json(file)}
        check(
            len(ids) == 2 and ids.issubset(bucket["development"]),
            "historic RGB subset differs",
        )
        subset_rgb.update((cat, identity) for identity in ids)
        rgb_cases_hashes[cat] = digest(file)
    smoke = read_json(ROOT / "looped_backbone/norm-smoke.json")["object"]
    fetch = read_json(REPO / "vicad_syn/configs/experiment.json")
    weights = a.stage002 / "inputs/weights" / fetch["backbone"]
    upstream = a.stage002 / "inputs/upstream"
    check(
        digest(weights) == WEIGHT and git_sha(upstream) == UPSTREAM,
        "fixed DINO weights or source changed",
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(upstream),
            "-c",
            "core.filemode=false",
            "-c",
            "core.safecrlf=false",
            "diff",
            "--quiet",
            "HEAD",
            "--",
        ],
        check=True,
    )
    a.output.mkdir(parents=True, exist_ok=False)
    official1 = a.stage002 / "evaluations"
    official2 = a.stage005 / "official-attempts/restart-20261125-071848/evaluation"
    freeze = a.stage004 / "run-v2"
    summaries = {}
    history = []
    for cat, bucket in subsets.items():
        category = {}
        choice = a2[cat]
        check(choice["split"] == bucket, "A2 split differs")
        donors = {
            bucket["fit"][view["seed"] % len(bucket["fit"])]
            for case in choice["cases"].values()
            for view in case.values()
        }
        phase = freeze / scope_for(cat) / cat
        for part in ("train", "test"):
            selected = groups(manifest[part][cat], cat)
            history.extend(
                roles(cat, selected, part, bucket, obs, cal, subset_rgb, donors)
            )
            source = (
                freeze / "development" / cat
                if part == "train" and cat in INITIAL
                else phase
            )
            category[part + "_features"] = inspect_cache(
                source / (part + "-features"), selected, fetch
            )
        for item in history:
            if item["category"] == cat and item["object_sha256"] == smoke:
                item["TASK007A"] += ";backbone_regression_readout"
                item["TASK007A2"] += ";backbone_regression_readout"
        check(
            category["train_features"]["encoder_sha256"]
            == category["test_features"]["encoder_sha256"],
            "train/test encoder mismatch",
        )
        stage = official1 if cat in INITIAL else official2
        available = {}
        for model in ("inpformer", "dinomaly"):
            paths = stage / model / cat
            if not (paths / "predictions.json").is_file():
                available[model] = {"status": "UNAVAILABLE"}
                continue
            record = read_json(paths / "predictions.json")
            missing = [
                f"{split}/{name}"
                for split, files in record.items()
                for name, binding in files.items()
                if not (paths / split / name).is_file()
                or (paths / split / name).stat().st_size != binding["bytes"]
            ]
            available[model] = {
                "status": "size_inventory_matches" if not missing else "INCOMPLETE",
                "files": sum(map(len, record.values())),
                "missing_or_wrong_size": missing,
                "receipt_sha256": digest(paths / "predictions.json"),
            }
        archive1 = a.stage002 / "data_audit" / (cat + ".json")
        archive2 = a.stage004 / "holdout/data_audit" / (cat + ".json")
        archive = archive1 if archive1.is_file() else archive2
        category.update(
            official=available,
            historical_archive_receipt_sha256=digest(archive)
            if archive.is_file()
            else None,
            historical_archive_sha256=read_json(archive)["archive_sha256"]
            if archive.is_file()
            else None,
            archive_history_status="CRC_RECEIPT_FOUND"
            if archive.is_file()
            else "REFER_TO_TASK004_DOWNLOAD_AUDIT",
        )
        normal_reference = phase / "seed-42/selected"
        pretest = phase / "pretest.json"
        bundle = phase / "seed-42/evaluation.json"
        refs = sorted(normal_reference.glob("*.npy"))
        ablation = a.stage005 / "ablation" / cat / "seed-42"
        receipts = {
            setting: digest(ablation / f"{setting}-identity.json")
            for setting in ("B2", "B4", "B6")
            if (ablation / f"{setting}-identity.json").is_file()
        }
        category["task005_reference_identity_receipt_sha256"] = receipts
        category["historical_reference"] = {
            "checkpoint": (phase / "seed-42/checkpoint.pt").is_file(),
            "pretest_sha256": digest(pretest),
            "evaluation_receipt_sha256": digest(bundle),
            "saved_selected_arrays": len(refs),
            "P10_refit_permitted": False,
        }
        categories_root = roots(cat, a.initial, a.bird, a.holdout)
        category["source_manifest_sha256"] = digest(
            categories_root / "jsons/meta_unsupervised.json"
        )
        check(
            category["source_manifest_sha256"] == MANIFEST,
            "extracted root manifest differs",
        )
        summaries[cat] = category
    check(
        len({r["object_sha256"] for r in history}) == len(history),
        "release identity overlaps",
    )
    with (a.output / "history.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    write_json(
        a.output / "history-receipt.json",
        {
            "release": RELEASE,
            "manifest_sha256": MANIFEST,
            "weights_sha256": WEIGHT,
            "weights_bytes": weights.stat().st_size,
            "upstream": UPSTREAM,
            "source_sha256": {p: digest(upstream / p) for p in RUNTIME},
            "asset_evidence": summaries,
            "roles": dict(Counter(x["TASK006A"] for x in history)),
            "history_sha256": digest(a.output / "history.csv"),
            "e3_cases_sha256": digest(e3),
            "e6_cases_sha256": digest(e6),
            "e6_object_id_verified": bool(cal),
            "local_rgb_subset_receipt_sha256": digest(a.stage006b / "rgb/receipt.json"),
            "local_rgb_subset_receipt_present": bool(rgb),
            "local_rgb_subset_case_receipts": rgb_cases_hashes,
            "official_manifest_objects": len(history),
            "independent_objects": 0,
            "independence": "BLOCKED_INDEPENDENT_CONFIRMATION",
            "available_output_bytes": shutil.disk_usage(a.output).free,
            "experimental_download_bytes": 0,
            "model_forwards": 0,
            "training_runs": 0,
            "new_anomaly_scoring_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
