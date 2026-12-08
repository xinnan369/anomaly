"""Bind the byte-level audit to the versioned official metrics and file inventory."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.comprehensive.collect import METRICS, MODELS, PROTOCOL
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import RELEASE, UPSTREAM
from vicad_syn.experiment import check, digest, read_json, write_json


RAW = set("""obj_names cls_names illumination_list view_list imgs_masks
             image_anomalys object_anomalys anomaly_scores anomaly_maps""".split())
FUSED = set("""view_instance_masks view_instance_anomalys view_instance_anomaly_maps
               view_instance_anomaly_scores view_instance_names view_instance_cls_names
               object_instance_names object_instance_anomalys
               object_instance_anomaly_scores object_instance_cls_names""".split())


def identity_rows(directory, scope):
    prefix = f"{scope}_instance_"
    arrays = [np.load(directory / f"{prefix}{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("cls_names", "names", "anomalys")]
    if scope == "view":
        masks = np.load(directory / f"{prefix}masks.npy", mmap_mode="r", allow_pickle=False)
        mask_keys = (sha256(np.ascontiguousarray(mask)).hexdigest() for mask in masks)
        return Counter(zip(*arrays, mask_keys, strict=True))
    return Counter(zip(*arrays, strict=True))


def cross_model_identity(root, groups):
    results = {}
    for category in read_json(PROTOCOL)["baseline_order"]:
        first, second = [groups[f"{category}/{model}"] for model in MODELS]
        columns = sorted(RAW - {"anomaly_scores", "anomaly_maps"})
        check(all(first["arrays"]["raw"][f"{key}.npy"] == second["arrays"]["raw"][f"{key}.npy"]
                  for key in columns), "raw inputs, labels or masks differ across methods")
        counts = {}
        folders = [root / "evaluation" / model / category / "fused" for model in MODELS]
        for scope, expected_count in (("view", first["fused_views"]), ("object", first["objects"])):
            left, right = [identity_rows(folder, scope) for folder in folders]
            check(left == right and left.total() == expected_count,
                  f"{category}: fused {scope} identities, labels or masks differ")
            counts[scope] = expected_count
        results[category] = {"status": "PASS", "raw_columns_identical": columns,
                             "raw_rows": first["arrays"]["raw"]["obj_names.npy"]["shape"][0],
                             "matched_fused_views": counts["view"], "matched_fused_objects": counts["object"]}
    return results


def bind(root, initial, metrics):
    groups = initial["groups"]
    expected = {(c, m) for c in read_json(PROTOCOL)["baseline_order"] for m in MODELS}
    check(initial["release_revision"] == RELEASE and initial["upstream_revision"] == UPSTREAM
          and set(groups) == {f"{c}/{m}" for c, m in expected}, "incomplete official audit")
    check(set(metrics) == {(c, MODELS[m]) for c, m in expected}, "incomplete official CSV")
    for category, model in sorted(expected):
        item = groups[f"{category}/{model}"]
        row = metrics[category, MODELS[model]]
        check(item["status"] == row["status"] == "PASS" and row["identity"] == "OFFICIAL_CLEAN"
              and item["checkpoint_sha256"] == row["checkpoint_sha256"]
              and row["seed"] == "42" and row["epochs"] == "100" and row["release"] == RELEASE
              and item["updates"] == int(row["iterations"])
              and all(item["metrics"][name] == float(row[name]) for name in METRICS), "CSV receipt mismatch")
        train = root / "train" / model / category
        evaluation = root / "evaluation" / model / category
        predictions = evaluation / "predictions.json"
        check(digest(predictions) == item["prediction_sha256"], "prediction receipt changed since audit")
        inventory = read_json(predictions)
        check(set(inventory) == {"raw", "fused"}
              and set(inventory["raw"]) == {f"{key}.npy" for key in RAW}
              and set(inventory["fused"]) == {f"{key}.npy" for key in FUSED},
              "incomplete prediction inventory")
        config_train = read_json(train / "config.json")
        config_eval = read_json(evaluation / "config.json")
        check(config_train.pop("mode") == "train" and config_eval.pop("mode") == "test"
              and config_train == config_eval and config_train["cfg_sha256"] == item["configuration_sha256"]
              and config_train["epoch"] == config_train["formal_test_epoch"] == 100
              and config_train["batch_train"] == config_train["batch_test"] == 12
              and config_train["use_adeval"] and not config_train["test_during_training"],
              "effective training and evaluation configurations differ")
        item.update(arrays=inventory,
                    effective_config_sha256={"train": digest(train / "config.json"),
                                             "evaluation": digest(evaluation / "config.json")},
                    evaluation_checkpoint_sha256=row["checkpoint_sha256"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "verified", "metrics", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metrics = {(row["category"], row["method"]): row for row in rows}
    check(len(rows) == len(metrics), "duplicate official metric row")
    check(not args.output.exists(), "use a new audit output")
    original = read_json(args.verified)
    groups = bind(args.root, original, metrics)
    identities = cross_model_identity(args.root, groups)
    write_json(args.output, {"status": "PASS", "verified_groups": len(groups),
                            "array_files_verified": len(groups) * (len(RAW) + len(FUSED)),
                            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                            "release_revision": RELEASE, "upstream_revision": UPSTREAM,
                            "byte_audit_sha256": digest(args.verified), "metric_csv_sha256": digest(args.metrics),
                            "groups": groups, "cross_model_identity": identities})


if __name__ == "__main__":
    main()
