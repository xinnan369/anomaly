"""Assemble compact Issue #8 results and check historical reference bindings."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, METHODS, REPO, csv_write, read_csv
from tools.attribution.mechanism import SEED, ci
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json


def bind_official(args, category, evidence):
    folder = args.task002 / "evaluations" if category in CATEGORIES[:4] else args.official / "evaluation"
    old = read_json(REPO / "results/baselines/metrics/run-index.json")["runs"]
    new = read_json(REPO / "results/comprehensive_evaluation/evidence/official-verification.json")["groups"]
    registered = {(row["class"], row["model"]): row["predictions"]
                  for row in old if row["training_provenance"] == "CLEAN_CONTINUOUS"} | {
                  (row["category"], row["model"]): row["arrays"] for row in new.values()}
    for model, label in METHODS.items():
        record = evidence["official"][label]
        if record["status"] == "PASS":
            path = folder / model / category / "predictions.json"
            check(digest(path) == record["predictions_receipt_sha256"]
                  and read_json(path) == registered[category, model], "official receipt was changed")
        else:
            check((category, model) == ("Doll", "dinomaly"), "unexpected missing baseline")


def false_and_missed(rows):
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["method"]].append(row)
    output = []
    for method, values in cohorts.items():
        normal = [v for v in values if v["object_anomaly"] == "0"]
        positive = [v for v in values if v["mask_label"] == "1"]
        empty = [v for v in values if v["object_anomaly"] == "1" and v["mask_label"] == "0"]
        small = [v for v in positive if float(v["area_pct"]) <= .1]
        record = {"category": values[0]["category"], "method": method}
        for name, items, missed in (
            ("normal_false_positive", normal, False), ("miss_positive", positive, True),
            ("miss_small", small, True), ("ng_empty_mask_over_threshold", empty, False),
        ):
            grouped = defaultdict(list)
            for row in items:
                grouped[row["object"]].append(int(row["over_normal_view_q95"]) != missed)
            point, lower, upper = ci([np.mean(hits) for hits in grouped.values()])
            record.update({name: point, f"{name}_ci_low": lower, f"{name}_ci_high": upper,
                           f"{name}_objects": len(grouped), f"{name}_views": len(items)})
        output.append(record)
    return output


def stratified(values):
    rng = np.random.default_rng(SEED)
    values = [np.asarray(x, dtype=float) for x in values if len(x)]
    distributions = [x[rng.integers(0, len(x), (10_000, len(x)))].mean(1) for x in values]
    low, high = np.quantile(np.mean(distributions, axis=0), [.025, .975])
    return {"objects": sum(map(len, values)), "categories": len(values), "effect": float(np.mean([x.mean() for x in values])),
            "ci_low": float(low), "ci_high": float(high), "replicates": 10_000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("normal", "e3", "e4", "ablation", "task002", "official", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO), "results must be external")
    args.output.mkdir(parents=True, exist_ok=False)
    results, binding, coverage = defaultdict(list), {}, []
    historical = read_json(REPO / "results/comprehensive_evaluation/evidence/resource-audit.json")["categories"]
    normal = {x["category"]: x for x in read_json(args.normal / "assets.json")}
    for category in CATEGORIES:
        root = args.e4 / category
        audit = read_json(root / "audit.json")
        assets = normal[category]
        bind_official(args, category, audit)
        for key in ("train_images", "test_images", "train_objects", "test_objects"):
            check(assets[key] == historical[category][key], "release counts changed")
        score_path = args.ablation / category / "seed-42/B2-identity.json"
        check(digest(score_path) == audit["vicad"]["B2"]["identity_sha256"], "B2 identities changed")
        anomalous = sum(int(r["label"]) for r in read_json(score_path)["objects"])
        coverage.append({"category": category, **{k: assets[k] for k in ("train_objects", "test_objects", "train_images", "test_images")},
                         "anomalous_test_objects": anomalous, "normal_test_objects": assets["test_objects"]-anomalous,
                         "verified_normal_feature_sha256": assets["sha256"], "train_test_overlap": 0,
                         "rgb_receipt": "historical_archive_and_current_E3_sample",
                         "official_subclass_mapping": "unavailable", "E1": "BLOCKED", "E5": "BLOCKED"})
        for name in ("gaps", "pairing", "dilution", "resolution", "failures"):
            path = root / f"{name}.csv"
            if path.exists():
                results[name].extend(read_csv(path))
        results["view-errors"].extend(false_and_missed(read_csv(root / "views.csv")))
        binding[category] = {"audit": audit, "per_view_sha256": digest(root / "views.csv")}
    cases = read_csv(args.e3 / "cases.csv")
    defect = [[r for r in cases if r["cohort"] == "defect" and r["category"] == category] for category in CATEGORIES]
    write_json(args.output / "observability-overall.json", {
        "sparse_lost": stratified([[int(r["sparse_lost"]) for r in group] for group in defect]),
        "brightness_rho": stratified([[float(r["rho"]) for r in group if r["rho"]] for group in defect]),
    })
    for name, rows in results.items():
        if rows:
            csv_write(args.output / f"{name}.csv", rows)
    csv_write(args.output / "coverage.csv", coverage)
    write_json(args.output / "bindings.json", binding)


if __name__ == "__main__":
    main()
