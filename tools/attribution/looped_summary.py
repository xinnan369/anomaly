"""Aggregate paired loop and nonrecursive comparisons at physical-object level."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.attribution.analyze import CATEGORIES, csv_write, read_csv
from tools.attribution.looped import CASES, CONFIG
from tools.attribution.lri_summary import class_interval, interval
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json

AGGREGATIONS = (("peak", "max"), ("peak", "mean"), ("top5", "max"), ("top5", "mean"))
COMPARISONS = (
    ("A4", "matched_old"),
    ("A4", "no_dynamic"),
    ("A4", "A0"),
    ("A4", "nonrecursive"),
    ("A1", "A0"),
    ("loop8", "b8"),
    ("loop12", "b12"),
    ("cycle", "old812"),
    ("A4", "direct_joint"),
    ("A4", "A4_scaled"),
    ("A0_cycle", "A0_old"),
)


def mean_for(rows, key):
    values = [float(row[key]) for row in rows if row[key] != ""]
    return float(np.mean(values)) if values else None


def group_objects(rows):
    gathered = defaultdict(list)
    for row in rows:
        gathered[
            row["category"], row["method"], row["split"], row["scenario"], row["object"]
        ].append(row)
    objects = {}
    for key, values in gathered.items():
        result = {
            metric: mean_for(values, metric)
            for metric in (
                "ap",
                "recall",
                "roi_gain",
                "near_gain",
                "far_gain",
                "peak_gain",
                "rgb_energy",
            )
        }
        for patch, view in AGGREGATIONS:
            scores = [float(row[patch]) for row in values]
            result[f"{patch}_{view}"] = float(
                max(scores) if view == "max" else np.mean(scores)
            )
        objects[key] = result
    return objects


def summarize(objects, config):
    by_group = defaultdict(dict)
    for (category, method, split, scenario, obj), record in objects.items():
        by_group[category, method, split, scenario][obj] = record
    totals, thresholds = [], []
    joined = {}
    for (cat, method, part, scenario), objects_in_group in by_group.items():
        if part != "development":
            continue
        calibration = by_group[cat, method, "calibration", "clean"]
        normal = by_group[cat, method, "development", "clean"]
        for patch, view in AGGREGATIONS:
            key = f"{patch}_{view}"
            limit = max(row[key] for row in calibration.values())
            current = [row[key] for row in objects_in_group.values()]
            baseline = [normal[obj][key] for obj in objects_in_group]
            n = len(current)
            roc = (
                (rankdata(baseline + current)[n:].sum() - n * (n + 1) / 2) / (n * n)
                if scenario != "clean"
                else None
            )
            over = np.array(current) > limit
            for obj, flag in zip(objects_in_group, over, strict=True):
                joined[cat, method, scenario, obj, key] = int(flag)
            point, low, high = class_interval(over, config)
            thresholds.append(
                {
                    "category": cat,
                    "method": method,
                    "scenario": scenario,
                    "aggregation": key,
                    "objects": n,
                    "calibration_objects": len(calibration),
                    "threshold": limit,
                    "rate": point,
                    "low95": low,
                    "high95": high,
                    "pairwise_win": float(
                        ((np.sign(np.subtract(current, baseline)) + 1) / 2).mean()
                    ),
                    "roc_auc": roc,
                    "unchanged": int((np.asarray(current) == baseline).sum()),
                }
            )
        record = {
            "category": cat,
            "method": method,
            "scenario": scenario,
            "objects": len(objects_in_group),
        }
        for metric in (
            "ap",
            "recall",
            "roi_gain",
            "near_gain",
            "far_gain",
            "peak_gain",
            "rgb_energy",
        ):
            values = [
                row[metric]
                for row in objects_in_group.values()
                if row[metric] is not None
            ]
            record[metric] = float(np.mean(values)) if values else None
        totals.append(record)
    return totals, thresholds, joined


def paired(objects, thresholds, config):
    effects = []
    for first, second in COMPARISONS:
        for scenario, names, metrics in (
            ("primary", config["main"], ("ap", "recall")),
            ("ten_strong", ["ten_strong"], ("ap",)),
            ("ten_wide", ["ten_wide"], ("ap",)),
            ("clean", ["clean"], ("over",)),
            ("gain", ["gain"], ("over",)),
        ):
            for metric in metrics:
                values = defaultdict(list)
                for cat, method, split, tag, obj in objects:
                    if (method, split, tag) != (first, "development", names[0]):
                        continue
                    trial = []
                    for n in names:
                        if metric == "over":
                            trial.append(
                                thresholds[cat, first, n, obj, "peak_max"]
                                - thresholds[cat, second, n, obj, "peak_max"]
                            )
                        else:
                            trial.append(
                                objects[cat, first, "development", n, obj][metric]
                                - objects[cat, second, "development", n, obj][metric]
                            )
                    values[cat].append(float(np.mean(trial)))
                aggregate = interval(values, config)
                for cat in (*CATEGORIES, "all"):
                    result = (
                        aggregate
                        if cat == "all"
                        else class_interval(values[cat], config)
                    )
                    effects.append(
                        {
                            "candidate": first,
                            "reference": second,
                            "scenario": scenario,
                            "metric": metric,
                            "category": cat,
                            "effect": result[0],
                            "low95": result[1],
                            "high95": result[2],
                            "n": sum(map(len, values.values()))
                            if cat == "all"
                            else len(values[cat]),
                            "positive_categories": sum(
                                np.mean(x) > 0 for x in values.values()
                            ),
                        }
                    )
    return effects


def decision(effects, config):
    rows = {
        (r["reference"], r["scenario"], r["metric"]): r
        for r in effects
        if r["candidate"] == "A4" and r["category"] == "all"
    }
    matched = rows["matched_old", "primary", "ap"]
    absent = rows["no_dynamic", "primary", "ap"]
    gates = {
        "matched_ap": matched["effect"] >= config["ap_margin"]
        and matched["low95"] > 0
        and matched["positive_categories"] >= config["minimum_positive_categories"],
        "no_dynamic_ap": absent["effect"] >= config["ap_margin"]
        and absent["low95"] > 0,
        "static_and_equal_compute": all(
            rows[m, "primary", "ap"]["effect"] >= 0 for m in ("A0", "nonrecursive")
        ),
        "recall": all(
            rows[m, "primary", "recall"]["effect"] > 0
            for m in ("matched_old", "no_dynamic")
        ),
        "normal_false_alarm": rows["matched_old", "clean", "over"]["high95"]
        <= config["fpr_margin"],
        "sustained": all(
            rows["matched_old", p, "ap"]["low95"] >= -config["persistent_margin"]
            for p in ("ten_strong", "ten_wide")
        ),
        "gain_false_alarm": rows["matched_old", "gain", "over"]["high95"]
        <= config["fpr_margin"],
    }
    return {
        "gates": gates,
        "proceed": all(gates.values()),
        "bootstrap_draws": config["bootstrap_draws"],
        "seed": config["seed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    config = read_json(CONFIG)
    config["bootstrap_draws"] = config["bootstrap"]
    run = read_json(args.runs / "receipt.json")
    check(
        run["cases_sha256"] == digest(CASES) and run["config_sha256"] == digest(CONFIG),
        "run freeze differs",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    data, receipts, diag = [], {}, []
    for category in CATEGORIES:
        folder = args.runs / category
        record = read_json(folder / "receipt.json")
        for name in ("scores.csv", "trajectory.csv", "image-hashes.json"):
            check(digest(folder / name) == record[name + "_sha256"], "artifact changed")
        receipts[category] = record
        rows = read_csv(folder / "scores.csv")
        counts = defaultdict(set)
        for row in rows:
            counts[row["split"]].add(row["object"])
        check(
            {k: len(v) for k, v in counts.items()}
            == {k: n for k, n in record["normal_objects"].items() if k != "fit"},
            "incomplete scoring cohort",
        )
        data.extend(rows)
        raw = read_csv(folder / "trajectory.csv")
        fields = [
            name
            for name in raw[0]
            if name not in ("category", "view", "split", "object")
        ]
        for split in ("fit", "calibration", "development"):
            subset = [row for row in raw if row["split"] == split]
            diag.append(
                {
                    "category": category,
                    "split": split,
                    "groups": len(subset),
                    **{k: mean_for(subset, k) for k in fields},
                }
            )
    objects = group_objects(data)
    scenes, thresholds, threshold_lookup = summarize(objects, config)
    effects = paired(objects, threshold_lookup, config)
    for name, rows in (
        ("scenes", scenes),
        ("thresholds", thresholds),
        ("paired", effects),
        ("trajectory", diag),
    ):
        csv_write(args.output / f"{name}.csv", rows)
    csv_write(
        args.output / "object-primary.csv",
        [
            {
                "category": cat,
                "method": method,
                "scenario": scene,
                "object": identity,
                **row,
            }
            for (cat, method, split, scene, identity), row in objects.items()
            if split == "development"
            and scene in (*config["main"], "clean", "gain", "ten_strong", "ten_wide")
        ],
    )
    write_json(
        args.output / "receipt.json",
        {
            "input_run": run,
            "categories": receipts,
            "decision": decision(effects, config),
            "score_rows": len(data),
            "objects_sha256": digest(args.output / "object-primary.csv"),
        },
    )


if __name__ == "__main__":
    main()
