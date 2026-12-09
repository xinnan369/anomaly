"""Recompute the fixed path-by-light matrix and paired physical-object effects."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, csv_write, read_csv
from tools.attribution.looped_summary import group_objects, mean_for, summarize
from tools.attribution.lri_summary import class_interval, interval
from tools.attribution.path_fusion import AGGS, CASES, CONFIG, NORMAL
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json

PRIMARY = tuple(
    f"{regime}{count}" for regime in ("fixed", "energy") for count in (1, 4, 10)
)
SMOOTH = ("smooth1", "smooth4", "smooth10")
CONTROLS = ("clean", "gain1", "gain4", "local", "donor")
CONTRASTS = (
    ("P7", "P4"),
    ("P7", "P5"),
    ("P7", "P11"),
    ("P7", "P9"),
    ("P2", "P1"),
    ("P7", "P6"),
    ("P4", "P5"),
    ("P0", "duplicate"),
)


def dataset(run, phase, config, ledger):
    data, receipts = [], {}
    for cat in CATEGORIES:
        folder = run / phase / cat
        record = read_json(folder / "receipt.json")
        for filename in ("scores.csv", "input-hashes.json"):
            check(
                digest(folder / filename) == record[filename + "_sha256"],
                "input artifact changed",
            )
        rows = read_csv(folder / "scores.csv")
        expected_scenes = (
            tuple(config["new_scenarios"])
            if phase == "new"
            else (
                "one_weak",
                "four_strong",
                "one_strong",
                "ten_strong",
                "ten_wide",
                "gain",
            )
        )
        expected_views = config["views"] if phase == "new" else ("000", "180")
        actual = {
            (
                r["split"],
                r["object"],
                r["view"],
                r["scenario"],
                r["method"],
                r["light_agg"],
            )
            for r in rows
        }
        fold = ledger[cat]["split"]
        expected = {
            (part, obj, view, scene, method, agg)
            for part in ("calibration", "development")
            for obj in fold[part]
            for view in expected_views
            for scene in (
                ("clean",) if part == "calibration" else ("clean", *expected_scenes)
            )
            for method in config["methods"]
            for agg in AGGS
        }
        check(
            actual == expected and len(rows) == len(actual) == record["rows"],
            f"incomplete {phase}/{cat}",
        )
        check(
            record["image_files"] == 20 * sum(map(len, fold.values())),
            "unexpected image count",
        )
        check(phase != "replay" or record["replay"]["passed"], "legacy failure")
        for row in rows:
            row["method"] += "/" + row.pop("light_agg")
        data.extend(rows)
        receipts[cat] = record
    return data, receipts


def locked_measures(source):
    objects = group_objects(source)
    lamps = defaultdict(list)
    for r in source:
        lamps[
            r["category"], r["method"], r["split"], r["scenario"], r["object"]
        ].append(r)
    for key, rows in lamps.items():
        objects[key].update(
            {
                name: mean_for(rows, name)
                for name in ("roi_proxy", "affected_lamp_gain", "other_lamp_gain")
            }
        )
    return objects


def write_artifacts(folder, data, config):
    folder.mkdir()
    objects = locked_measures(data)
    totals, thresholds, joined = summarize(objects, config)
    grouped = defaultdict(list)
    calibration = defaultdict(list)
    for (cat, method, part, scene, obj), metrics in objects.items():
        method, agg = method.split("/")
        row = {
            "category": cat,
            "method": method,
            "scenario": scene,
            "object": obj,
            **metrics,
        }
        if part == "development":
            grouped[cat, agg].append(row)
        else:
            calibration[agg].append(row)
    for (cat, agg), rows in grouped.items():
        csv_write(folder / f"objects-{cat}-{agg}.csv", rows)
    for agg, rows in calibration.items():
        csv_write(folder / f"calibration-{agg}.csv", rows)
    for name, rows in (("matrix", totals), ("thresholds", thresholds)):
        for agg in AGGS:
            selected = []
            for row in rows:
                method, light_agg = row["method"].split("/")
                if light_agg == agg:
                    selected.append({**row, "method": method, "light_agg": agg})
            csv_write(folder / f"{name}-{agg}.csv", selected)
    return objects, joined


def paired(objects, joined, config, phase):
    ids = defaultdict(list)
    for cat, method, part, scene, obj in objects:
        if (method, part, scene) == ("P7/mean", "development", "clean"):
            ids[cat].append(obj)

    def sample(terms, names, metric):
        def stat(cat, method, scene, obj):
            if metric == "over":
                return joined[cat, method, scene, obj, "peak_max"]
            return objects[cat, method, "development", scene, obj][metric]

        return {
            cat: [
                np.mean(
                    [
                        sum(
                            sign * stat(cat, method, scene, obj)
                            for method, sign in terms
                        )
                        for scene in names
                    ]
                )
                for obj in cohort
            ]
            for cat, cohort in ids.items()
        }

    def emit(first, second, kind, mode, label, metric, values, individual=False):
        macro = interval(values, config)
        points = {cat: float(np.mean(x)) for cat, x in values.items()}
        base = {
            "candidate": first,
            "reference": second,
            "kind": kind,
            "light_agg": mode,
            "scenario": label,
            "metric": metric,
            "positive_categories": sum(x > 0 for x in points.values()),
        }
        for cat, group in [
            ("all", macro),
            *(
                [(c, class_interval(values[c], config)) for c in CATEGORIES]
                if individual
                else []
            ),
        ]:
            result.append(
                {
                    **base,
                    "category": cat,
                    "effect": group[0],
                    "low95": group[1],
                    "high95": group[2],
                    "objects": sum(map(len, values.values()))
                    if cat == "all"
                    else len(values[cat]),
                }
            )

    result = []
    if phase == "new":
        trials = {
            "primary": PRIMARY,
            "fixed10": ("fixed10",),
            "energy10": ("energy10",),
            "smooth": SMOOTH,
            **{k: (k,) for k in (*PRIMARY, *CONTROLS)},
        }
    else:
        trials = {
            "primary": ("one_weak", "four_strong"),
            "one_weak": ("one_weak",),
            "four_strong": ("four_strong",),
            "ten_strong": ("ten_strong",),
            "ten_wide": ("ten_wide",),
            "clean": ("clean",),
            "gain": ("gain",),
        }
    for label, names in trials.items():
        metrics = ("over",) if names[0] in NORMAL else ("ap", "recall")
        for metric in metrics:
            for first, second in CONTRASTS:
                for agg in AGGS:
                    terms = ((first + "/" + agg, 1), (second + "/" + agg, -1))
                    emit(
                        first,
                        second,
                        "path",
                        agg,
                        label,
                        metric,
                        sample(terms, names, metric),
                        individual=label == "primary",
                    )
                for agg in ("top2", "max"):
                    terms = (
                        (first + "/" + agg, 1),
                        (second + "/" + agg, -1),
                        (first + "/mean", -1),
                        (second + "/mean", 1),
                    )
                    emit(
                        first,
                        second,
                        "interaction",
                        agg,
                        label,
                        metric,
                        sample(terms, names, metric),
                    )
            for method in ("P3", "P4", "P5", "P7"):
                for agg in ("top2", "max"):
                    terms = ((method + "/" + agg, 1), (method + "/mean", -1))
                    emit(
                        method,
                        method,
                        "fusion",
                        agg,
                        label,
                        metric,
                        sample(terms, names, metric),
                        individual=label == "primary",
                    )
    return result


def decision(rows, config):
    lookup = {
        (
            r["kind"],
            r["candidate"],
            r["reference"],
            r["light_agg"],
            r["scenario"],
            r["metric"],
        ): r
        for r in rows
        if r["category"] == "all"
    }

    def row(reference, agg, scene="primary", metric="ap"):
        return lookup["path", "P7", reference, agg, scene, metric]

    def ap_pass(r):
        return (
            r["effect"] >= config["ap_margin"]
            and r["low95"] > 0
            and r["positive_categories"] >= config["minimum_positive"]
        )

    gates = {}
    for agg in ("mean", "max"):
        for reference in ("P4", "P5"):
            name = agg + "_" + reference + "_"
            gates[name + "ap"] = bool(ap_pass(row(reference, agg)))
            gates[name + "recall"] = bool(
                row(reference, agg, metric="recall")["effect"] >= 0
            )
            gates[name + "normal"] = all(
                row(reference, agg, s, "over")["high95"] <= config["fpr_margin"]
                for s in CONTROLS
                if s != "donor"
            )
            gates[name + "persistent"] = all(
                row(reference, agg, s)["low95"] >= -config["loss_margin"]
                for s in ("fixed10", "energy10")
            )
            gates[name + "smooth"] = bool(
                row(reference, agg, "smooth")["low95"] >= -config["loss_margin"]
            )
        gates[agg + "_P9_nondecrease"] = bool(row("P9", agg)["effect"] >= 0)
        d = row("P11", agg)
        gates[agg + "_P11_direction"] = bool(
            d["effect"] > 0 and d["low95"] >= -config["loss_margin"]
        )
    fusion = {}
    for agg in ("top2", "max"):
        by_method = {}
        for m in ("P3", "P4", "P5", "P7"):
            ap = lookup["fusion", m, m, agg, "primary", "ap"]
            normal = {
                s: lookup["fusion", m, m, agg, s, "over"]
                for s in CONTROLS
                if s != "donor"
            }
            by_method[m] = {
                "primary_positive": bool(ap["low95"] > 0),
                "normal_controlled": all(
                    r["high95"] <= config["fpr_margin"] for r in normal.values()
                ),
            }
        fusion[agg] = by_method
    return {
        "path_gate": gates,
        "path_proceed": all(gates.values()),
        "fusion_gate": fusion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    run = read_json(args.runs / "receipt.json")
    check(
        run["config_sha256"] == digest(CONFIG) and run["cases_sha256"] == digest(CASES),
        "freeze differs",
    )
    config = read_json(CONFIG)
    config["bootstrap_draws"] = config["bootstrap"]
    ledger = read_json(CASES)
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {}
    for phase in ("replay", "new"):
        data, receipts = dataset(args.runs, phase, config, ledger)
        folder = args.output / phase
        objects, thresholds = write_artifacts(folder, data, config)
        effects = paired(objects, thresholds, config, phase)
        csv_write(folder / "paired.csv", effects)
        evidence[phase] = {
            "categories": receipts,
            "rows": len(data),
            "object_rows": len(objects),
        }
        if phase == "new":
            evidence["decision"] = decision(effects, config)
    write_json(args.output / "receipt.json", {"run": run, **evidence})


if __name__ == "__main__":
    main()
