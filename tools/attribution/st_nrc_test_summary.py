"""Package complete ten-category TASK-008C3 endpoint and guardrail results."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from tools.attribution import st_nrc_run as normal
from tools.attribution.p2_evaluate import table
from tools.attribution.st_nrc_test_metrics import PRIMARY
from tools.attribution.vicr_inventory import ensure, read_json


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci(values, levels):
    if not np.isfinite(values).all():
        return None
    return np.quantile(values, levels).tolist()


def summarize(out):
    audit = read_json(out / "assets.json")
    cats = sorted(row["category"] for row in audit["masks"])
    by_method = defaultdict(list)
    by_region = defaultdict(list)
    intervals = defaultdict(list)
    metrics, regions, checks = [], [], []
    for cat in cats:
        p = out / "metrics" / cat
        receipt = read_json(p / "receipt.json")
        ensure(
            all(normal.digest(p / f) == h for f, h in receipt.items()),
            "metric output changed",
        )
        rows = read(p / "metrics.csv")
        with np.load(p / "draws.npz", allow_pickle=False) as boot:
            ensure(
                all(arr.shape == (10000,) for arr in boot.values()), "incomplete draws"
            )
            for key, arr in boot.items():
                intervals[key].append(arr)
        metrics.extend(rows)
        for row in rows:
            by_method[row["method"]].append(row)
        region = read(p / "region-pairs.csv")
        regions.extend(region)
        for row in region:
            if row["regions"] != "0":
                by_region[row["comparison"], row["size"]].append(row)
        checks.extend(
            dict(category=cat, **row) for row in read_json(p / "direct-check.json")
        )
    macro = {}
    for method, rows in by_method.items():
        ensure(len(rows) == 10, "missing method category")
        preserve = (
            "pixel_ap",
            "aupro30",
            "aupro05",
            "o_auroc",
            "i_auroc_mask",
            "i_auroc_metadata",
            "normal_pixel",
            "normal_object",
            "normal_patch",
            "abnormal_background",
        )
        macro[method] = {
            k: float(np.mean([float(r[k]) for r in rows]))
            for k in preserve
            if all(r.get(k) for r in rows)
        }
    average_boot = {name: np.mean(values, axis=0) for name, values in intervals.items()}
    effect = []
    for candidate, base in PRIMARY:
        points = [
            float(a["pixel_ap"]) - float(b["pixel_ap"])
            for a, b in zip(by_method[candidate], by_method[base], strict=True)
        ]
        samples = average_boot[candidate + "_ap"] - average_boot[base + "_ap"]
        adjusted = ci(samples, [0.00625, 0.99375])
        point = float(np.mean(points))
        positive = sum(value > 0 for value in points)
        status = (
            "INCONCLUSIVE"
            if adjusted is None
            else (
                "PASS"
                if point >= 0.002 and positive >= 7 and adjusted[0] > 0
                else "FAIL"
            )
        )
        guards = {}
        if candidate == "T5":
            for metric, level, side in (
                ("pro30", -0.01, 0),
                ("pro05", -0.01, 0),
                ("normal_pixel", 0.01, 1),
                ("normal_object", 0.05, 1),
            ):
                values = ci(
                    average_boot[candidate + "_" + metric]
                    - average_boot[base + "_" + metric],
                    [0.025, 0.975],
                )
                passed = values is not None and (
                    values[0] >= level if side == 0 else values[1] <= level
                )
                guards[metric] = {
                    "interval_95": values,
                    "decision": "INCONCLUSIVE"
                    if values is None
                    else "PASS"
                    if passed
                    else "FAIL",
                }
        effect.append(
            {
                "candidate": candidate,
                "base": base,
                "pixel_ap_delta": point,
                "positive_classes": positive,
                "adjusted_98_75": adjusted,
                "descriptive_95": ci(samples, [0.025, 0.975]),
                "classes": dict(zip(cats, points, strict=True)),
                "decision": status,
                "guardrails": guards,
                "completed_draws": int(np.isfinite(samples).sum()),
            }
        )
    region_macro = []
    for (contrast, size), rows in sorted(by_region.items()):
        c, b = contrast.split("-")
        key = contrast + "_" + size
        result = {
            "comparison": contrast,
            "size": size,
            "effective_classes": len(rows),
            "regions": sum(int(x["regions"]) for x in rows),
        }
        for point, tag in (
            ("net_recovery", "net"),
            ("coverage_difference", "coverage"),
        ):
            result[point] = float(np.mean([float(x[point]) for x in rows]))
            result[point + "_interval_95"] = ci(
                average_boot[key + "_" + tag], [0.025, 0.975]
            )
        for kind in ("normal_pixel", "abnormal_background"):
            result[kind + "_difference"] = macro[c][kind] - macro[b][kind]
            result[kind + "_interval_95"] = ci(
                average_boot[c + "_" + kind] - average_boot[b + "_" + kind],
                [0.025, 0.975],
            )
        region_macro.append(result)
    full = [x for x in effect if x["candidate"] == "T5"]
    states = [x["decision"] for x in full] + [
        g["decision"] for x in full for g in x["guardrails"].values()
    ]
    decision = (
        "INCONCLUSIVE"
        if "INCONCLUSIVE" in states
        else (
            "GO_ST_NRC_EXPLORATORY"
            if all(x == "PASS" for x in states)
            else "STOP_FULL_ST_NRC"
        )
    )
    mechanism = {}
    for pair in effect[:2]:
        key = pair["candidate"] + "-" + pair["base"]
        r = next(
            x for x in region_macro if x["comparison"] == key and x["size"] == "all"
        )
        bound = r["net_recovery_interval_95"]
        mechanism[key] = (
            "SUPPORTED_EXPLORATORY"
            if (
                pair["decision"] == "PASS"
                and r["net_recovery"] > 0
                and bound is not None
                and bound[0] > 0
            )
            else "NOT_ESTABLISHED"
        )
    if decision == "GO_ST_NRC_EXPLORATORY" and "NOT_ESTABLISHED" in mechanism.values():
        decision = "REVISE_MECHANISM_CLAIM"
    publication = out / "publication"
    publication.mkdir(exist_ok=False)
    table(publication / "metrics.csv", metrics)
    table(publication / "macro.csv", [dict(method=k, **v) for k, v in macro.items()])
    table(publication / "region-pairs.csv", regions)
    normal.write(
        publication / "effect-summary.json",
        {
            "decision": decision,
            "effects": effect,
            "mechanism": mechanism,
            "independent_confirmation": "BLOCKED_INDEPENDENT_CONFIRMATION",
            "region_macro": region_macro,
        },
    )
    normal.write(publication / "direct-checks.json", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    summarize(parser.parse_args().output)


if __name__ == "__main__":
    main()
