"""Summarize all fixed LRI scenarios with physical-object resampling."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.attribution.analyze import CATEGORIES, csv_write, read_csv
from tools.attribution.lri import CONFIG
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.experiment import check, digest, read_json, write_json

COMPARISONS = (
    ("C5", "C4"),
    ("C5", "C3"),
    ("C6", "C0_C4"),
    ("C6", "C0_C3"),
    ("C6", "C0"),
    ("C6", "C1"),
    ("C6", "C2"),
    ("C6", "C7_1"),
    ("C6", "C7_2"),
    ("C6", "C7_3"),
)


@lru_cache(maxsize=16)
def bootstrap_weights(counts, draws, seed):
    rng = np.random.default_rng(seed)
    weights = []
    for count in counts:
        slots = rng.integers(0, count, (draws, count))
        weights.append((slots[..., None] == np.arange(count)).mean(axis=1))
    return weights


def interval(values, config):
    arrays = [np.asarray(values[category], dtype=float) for category in CATEGORIES]
    check(all(len(x) for x in arrays), "missing bootstrap group")
    weights = bootstrap_weights(
        tuple(map(len, arrays)), config["bootstrap_draws"], config["seed"]
    )
    samples = [np.einsum("ij,j->i", w, x) for w, x in zip(weights, arrays, strict=True)]
    bounds = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
    return (
        float(np.mean([x.mean() for x in arrays])),
        float(bounds[0]),
        float(bounds[1]),
    )


def collapse(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = tuple(
            row[k]
            for k in (
                "category",
                "layer",
                "mode",
                "regime",
                "count",
                "strength",
                "method",
            )
        )
        groups[key][row["object"]].append(row)
    result = []
    for key, objects in groups.items():
        row = dict(
            zip(
                ("category", "layer", "mode", "regime", "count", "strength", "method"),
                key,
                strict=True,
            )
        )
        a, b, ap, recall, detect, energy, before = [], [], [], [], [], [], []
        for views in objects.values():
            a.append(float(views[0]["object_clean_peak"]))
            b.append(np.mean([float(r["object_perturbed_peak"]) for r in views]))
            ap.append(np.mean([float(r["ap"]) for r in views]))
            recall.append(np.mean([float(r["recall"]) for r in views]))
            detect.append(np.mean([int(r["over"]) for r in views]))
            energy.append(np.mean([float(r["actual_energy"]) for r in views]))
            if views[0]["before_norm_energy"]:
                before.append(np.mean([float(r["before_norm_energy"]) for r in views]))
        n = len(a)
        wins = (np.sign(np.subtract(b, a)) + 1) / 2
        roc = (rankdata(a + b)[n:].sum() - n * (n + 1) / 2) / (n * n)
        result.append(
            {
                **row,
                "objects": n,
                "ap": np.mean(ap),
                "recall": np.mean(recall),
                "threshold_detection": np.mean(detect),
                "paired_win": wins.mean(),
                "roc_auc": roc,
                "mean_peak_change": np.subtract(b, a).mean(),
                "mean_actual_energy": np.mean(energy),
                "mean_before_norm_energy": np.mean(before) if before else None,
            }
        )
    return result


def scenario_effects(rows, config):
    registered = defaultdict(lambda: defaultdict(list))
    fields = ("mode", "regime", "count", "strength")
    for row in rows:
        scene = tuple(row[key] for key in fields)
        registered[scene][row["category"], row["object"], row["method"]].append(
            [
                float(row[key])
                for key in ("ap", "recall", "over", "object_perturbed_peak")
            ]
        )
    results = []
    for scene, objects in registered.items():
        means = {key: np.mean(values, axis=0) for key, values in objects.items()}
        for candidate, reference in COMPARISONS:
            differences = defaultdict(list)
            for (cat, object_id, method), value in means.items():
                if method == candidate:
                    differences[cat].append(value - means[cat, object_id, reference])
            for i, metric in enumerate(
                ("ap", "recall", "over", "object_perturbed_peak")
            ):
                if i in (0, 1) and scene[1] == "control":
                    continue
                by_class = {
                    key: np.asarray(values)[:, i] for key, values in differences.items()
                }
                point, lower, upper = interval(by_class, config)
                results.append(
                    {
                        **dict(zip(fields, scene, strict=True)),
                        "metric": metric,
                        "candidate": candidate,
                        "reference": reference,
                        "objects": sum(map(len, by_class.values())),
                        "difference": point,
                        "lower95": lower,
                        "upper95": upper,
                    }
                )
    return results


def diagnostic_tables(rows, config):
    primary, ten = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["mode"] not in ("shared", "independent") or r["regime"] != "total":
            continue
        table = ten if r["count"] == "10" else primary
        key = r["category"], r["object"], r["method"]
        table[key].append((float(r["ap"]), float(r["recall"])))
    results = []
    for pool, kind, count in ((primary, "main", 24), (ten, "ten_lights", 8)):
        check(all(len(x) == count for x in pool.values()), "incomplete fixed scenarios")
        means = {k: np.asarray(v).mean(axis=0) for k, v in pool.items()}
        for first, second in COMPARISONS:
            for i, metric in enumerate(("ap", "recall")):
                differences = {
                    category: [
                        value[i] - means[cat, obj, second][i]
                        for (cat, obj, method), value in means.items()
                        if cat == category and method == first
                    ]
                    for category in CATEGORIES
                }
                effect, low, high = interval(differences, config)
                for category, values in list(differences.items()) + [
                    ("all", sum(differences.values(), []))
                ]:
                    point, lower, upper = (
                        (effect, low, high)
                        if category == "all"
                        else class_interval(values, config)
                    )
                    results.append(
                        {
                            "cohort": kind,
                            "metric": metric,
                            "candidate": first,
                            "reference": second,
                            "category": category,
                            "objects": len(values),
                            "difference": point,
                            "lower95": lower,
                            "upper95": upper,
                            "positive_categories": sum(
                                np.mean(x) > 0 for x in differences.values()
                            ),
                        }
                    )
    return results


def primary_methods(scenarios):
    groups = defaultdict(list)
    for row in scenarios:
        if row["regime"] == "total" and row["count"] != "10":
            groups[row["method"]].append(row)
    columns = ("ap", "recall", "threshold_detection", "paired_win", "roc_auc")
    return [
        {
            "method": method,
            "categories": len(CATEGORIES),
            **{key: float(np.mean([row[key] for row in rows])) for key in columns},
        }
        for method, rows in sorted(groups.items())
    ]


def class_interval(values, config):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(config["seed"])
    samples = x[rng.integers(0, len(x), (config["bootstrap_draws"], len(x)))].mean(1)
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(x.mean()), float(low), float(high)


def normal_tables(rows, config):
    items = defaultdict(dict)
    for r in rows:
        if r["split"] == "development":
            items[r["category"], r["method"]][r["object"]] = int(r["over"])
    detailed = []
    for (category, method), values in items.items():
        point, low, high = class_interval(list(values.values()), config)
        detailed.append(
            {
                "category": category,
                "method": method,
                "objects": len(values),
                "fpr": point,
                "lower95": low,
                "upper95": high,
            }
        )
    for method in sorted({name for _, name in items}):
        values = {cat: list(items[cat, method].values()) for cat in CATEGORIES}
        point, low, high = interval(values, config)
        detailed.append(
            {
                "category": "all",
                "method": method,
                "objects": sum(map(len, values.values())),
                "fpr": point,
                "lower95": low,
                "upper95": high,
            }
        )
    diff = {
        c: [v - items[c, "C0_C4"][key] for key, v in items[c, "C6"].items()]
        for c in CATEGORIES
    }
    point, low, high = interval(diff, config)
    return detailed, {"difference": point, "lower95": low, "upper95": high}


def decisions(effects, fpr, config):
    table = {
        (r["cohort"], r["metric"], r["candidate"], r["reference"]): r
        for r in effects
        if r["category"] == "all"
    }
    alone = table["main", "ap", "C5", "C4"]
    joined = table["main", "ap", "C6", "C0_C4"]
    # The 10-light requirement applies to the same independent additive baselines.
    simple = ("C0", "C1", "C2", "C0_C3")
    checks = {
        "full_vs_diagonal": alone["difference"] >= config["main_ap_floor"]
        and alone["lower95"] > 0
        and alone["positive_categories"] >= 7,
        "joint_vs_diagonal_joint": joined["difference"] >= config["main_ap_floor"]
        and joined["lower95"] > 0,
        "joint_at_least_simple_point_estimates": all(
            table["main", "ap", "C6", name]["difference"] >= 0 for name in simple
        ),
        "recall_matches_direction": all(
            table["main", "recall", a, b]["difference"] > 0
            for a, b in (("C5", "C4"), ("C6", "C0_C4"))
        ),
        "clean_fpr_upper_within_margin": fpr["upper95"]
        <= config["normal_fpr_max_increase"],
        "ten_light_lower_within_margin": all(
            table["ten_lights", "ap", a, b]["lower95"]
            >= -config["ten_light_max_ap_drop"]
            for a, b in (("C5", "C4"), ("C6", "C0_C4"))
        ),
        "all_fixed_shuffles_attenuate": all(
            table["main", "ap", "C6", f"C7_{i}"]["difference"] > 0 for i in range(1, 4)
        ),
    }
    return {
        "checks": checks,
        "normal_fpr_pair": fpr,
        "proceed_full_covariance": all(checks.values()),
        "bootstrap_draws": config["bootstrap_draws"],
        "seed": config["seed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rgb-scores", type=Path)
    parser.add_argument("--rgb-input", type=Path)
    args = parser.parse_args()
    enable_offline()
    config = read_json(CONFIG)
    args.output.mkdir(parents=True, exist_ok=False)
    scenario, normal, rgb, spectra, receipts = [], [], [], [], {}
    rgb_receipts = {}
    for cat in CATEGORIES:
        folder = args.runs / cat
        receipt = read_json(folder / "receipt.json")
        check(
            receipt
            and receipt["scenario_csv_sha256"] == digest(folder / "scenarios.csv")
            and receipt["normal_csv_sha256"] == digest(folder / "normal.csv")
            and receipt["config_sha256"] == digest(CONFIG),
            "missing or changed output",
        )
        receipts[cat] = receipt
        scenario.extend(read_csv(folder / "scenarios.csv"))
        normal.extend(read_csv(folder / "normal.csv"))
        spectra.extend(read_json(folder / "spectra.json"))
        if args.rgb_scores:
            rgb_folder = args.rgb_scores / cat
            rgb_score = read_json(rgb_folder / "receipt.json")
            rgb_source = read_json(args.rgb_input / cat / "receipt.json")
            check(
                rgb_score["rgb_csv_sha256"] == digest(rgb_folder / "rgb.csv")
                and rgb_score["features_sha256"] == rgb_source["features_sha256"],
                "changed RGB artifact",
            )
            rgb_receipts[cat] = {"scores": rgb_score, "input": rgb_source}
            rgb.extend(read_csv(rgb_folder / "rgb.csv"))
    effects = diagnostic_tables(scenario, config)
    fpr, paired = normal_tables(normal, config)
    scenarios = collapse(scenario)
    for name, data in (
        ("scenarios", scenarios),
        ("primary-methods", primary_methods(scenarios)),
        ("main-effects", effects),
        ("scenario-effects", scenario_effects(scenario, config)),
        ("normal-fpr", fpr),
        ("rgb", rgb),
    ):
        if data:
            csv_write(args.output / (name + ".csv"), data)
    write_json(args.output / "spectra.json", spectra)
    write_json(
        args.output / "receipt.json",
        {
            "decision": decisions(effects, paired, config),
            "config_sha256": digest(CONFIG),
            "split_sha256": digest(REPO / config["split_path"]),
            "manifest_sha256": MANIFEST,
            "protocol_sha256": digest(REPO / "instructions/TASK-006B-LRI.md"),
            "inputs_and_external_outputs": receipts,
            "scenario_rows": len(scenario),
            "rgb_rows": len(rgb),
            "rgb_input_and_output": rgb_receipts,
            "rgb_run": read_json(args.rgb_input / "receipt.json")
            if args.rgb_input
            else None,
            "experimental_resource_download_bytes": 0,
            "new_network_training_runs": 0,
            "official_test_evaluations": 0,
        },
    )


if __name__ == "__main__":
    main()
