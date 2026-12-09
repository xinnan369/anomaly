"""Collect frozen per-class points, paired whole-object effects, and final gates."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from tools.attribution.p2_evaluate import COMPARISONS, MAIN, table
from tools.attribution.p2_run import P0, REGISTRY, read_csv, text_sha, timestamp
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json


def means(rows, axes, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in axes)].append(row)
    result = []
    for key, values in groups.items():
        record = dict(zip(axes, key, strict=True))
        for field in metrics:
            numbers = [
                float(r[field]) for r in values if r.get(field) not in (None, "")
            ]
            record[field] = mean(numbers) if numbers else None
        result.append(record)
    return result


def contrast(points, draws, categories):
    metrics = {
        "ap": "Pixel_AP",
        "pro30": "AUPRO_030",
        "pro05": "AUPRO_005",
        "normal": "normal_area",
    }
    total = []
    for reference in COMPARISONS:
        for measure, field in metrics.items():
            diffs = []
            samples = []
            for cat in categories:
                effect = float(points[cat, MAIN][field]) - float(
                    points[cat, reference][field]
                )
                diffs.append(effect)
                a = MAIN.replace("/", "_") + "_" + measure
                b = reference.replace("/", "_") + "_" + measure
                archive = draws[cat]
                if a in archive and b in archive:
                    paired = archive[a] - archive[b]
                    if len(paired) == 10000 and np.isfinite(paired).all():
                        samples.append(paired)
            r = {
                "candidate": MAIN,
                "reference": reference,
                "metric": field,
                "delta": mean(diffs),
                "positive_categories": sum(x > 0 for x in diffs),
                "categories_with_draws": len(samples),
                "lo95": None,
                "hi95": None,
                "lo975": None,
                "hi975": None,
                "draws": 0,
            }
            if len(samples) == len(categories):
                pooled = np.mean(samples, axis=0)
                r.update(
                    dict(
                        zip(
                            ("lo975", "lo95", "hi95", "hi975"),
                            np.quantile(
                                pooled, [0.0125, 0.025, 0.975, 0.9875]
                            ).tolist(),
                            strict=True,
                        )
                    )
                )
                r["draws"] = len(pooled)
            total.append(r)
    return total


def gates(effects):
    readable = {(r["reference"], r["metric"]): r for r in effects}
    decision = {}
    for ref in COMPARISONS[:3]:
        ap = readable[ref, "Pixel_AP"]
        if ref in COMPARISONS[:2]:
            decision[ref + "_AP"] = (
                None
                if ap["lo975"] is None
                else (
                    ap["delta"] >= 0.02
                    and ap["positive_categories"] >= 7
                    and ap["lo975"] > 0
                )
            )
        else:
            decision[ref + "_AP_noninferiority"] = (
                None if ap["lo95"] is None else ap["lo95"] >= -0.01
            )
        for name in ("AUPRO_005", "AUPRO_030"):
            d = readable[ref, name]
            decision[ref + "_" + name] = (
                None if d["lo95"] is None else d["lo95"] >= -0.01
            )
        d = readable[ref, "normal_area"]
        decision[ref + "_normal_area"] = (
            None if d["hi95"] is None else d["hi95"] <= 0.01
        )
    direction = readable["P10_no_delta/top2", "Pixel_AP"]
    return {
        "gates": decision,
        "direction_positive_point": direction["delta"] > 0,
        "exploratory_gate_pass": all(x is True for x in decision.values()),
        "independent_confirmation": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    categories = read_json(P0 / "frozen.json")["examples"]["categories"]
    stages = {
        name: read_json(args.runs / (name + "-receipt.json"))
        for name in ("preflight", "fit", "test")
    }
    check(
        all(s["config_sha256"] == text_sha(REGISTRY) for s in stages.values()),
        "execution versions differ",
    )
    check(
        stages["fit"]["state_sha256"]
        == stages["test"]["state_sha256"]
        == stages["preflight"]["state_sha256"],
        "model state changed",
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    rows, subsets, controls, draws, receipt = [], [], [], {}, {}
    for cat in categories:
        local = args.runs / "metrics" / cat
        data = read_json(local / "receipt.json")
        check(
            all(digest(local / n) == h for n, h in data["artifacts"].items()),
            "metric artifact changed",
        )
        rows += read_csv(local / "metrics.csv")
        subsets += read_csv(local / "subsets.csv")
        controls += read_csv(local / "normal-controls.csv")
        objects = read_csv(local / "objects.csv")
        # One small table per category retains object-level score/label provenance.
        table(output / f"objects-{cat}.csv", objects)
        draws[cat] = dict(np.load(local / "draws.npz", allow_pickle=False))
        receipt[cat] = data
    points = {(r["category"], r["method"]): r for r in rows}
    check(
        len(points) == 270
        and sum(x["tested_objects"] for x in receipt.values()) == 699,
        "incomplete evaluation",
    )
    effects = contrast(points, draws, categories)
    table(output / "metrics.csv", rows)
    table(
        output / "macro.csv",
        means(
            rows,
            ("method",),
            (
                "Pixel_AP",
                "O_AUROC",
                "I_AUROC",
                "I_AUROC_metadata",
                "AUPRO_005",
                "AUPRO_030",
                "normal_area",
                "normal_object_over",
            ),
        ),
    )
    table(output / "effects.csv", effects)
    table(
        output / "subset-macro.csv",
        means(
            subsets,
            ("path", "aggregation", "permutation", "lights"),
            ("O-AUROC", "I-AUROC"),
        ),
    )
    table(
        output / "controls-macro.csv",
        means(
            means(
                controls,
                ("category", "method", "condition"),
                (
                    "pixel_excess_area_delta",
                    "object_over",
                    "object_over_delta",
                    "synthetic_patch_AP",
                ),
            ),
            ("method", "condition"),
            (
                "pixel_excess_area_delta",
                "object_over",
                "object_over_delta",
                "synthetic_patch_AP",
            ),
        ),
    )
    for measure in ("test", "fit"):
        write_json(output / (measure + "-receipt.json"), stages[measure])
    write_json(
        output / "receipt.json",
        {
            "decision": gates(effects),
            "completed_utc": timestamp(),
            "test_objects": sum(x["tested_objects"] for x in receipt.values()),
            "test_views": sum(x["tested_views"] for x in receipt.values()),
            "class_receipts": receipt,
            "config_sha256": text_sha(REGISTRY),
            "experimental_download_bytes": 0,
            "training_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
