"""Join reported mechanisms by category and calculate descriptive cost bounds."""
import argparse
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, REPO, csv_write, read_csv
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, write_json


def mean_by_layer(rows, layer, method):
    return float(np.mean([float(row["mean"]) for row in rows
                          if int(row["layer"]) == layer and row["method"] == method]))


def generate(summary, light, output):
    rows = {kind: read_csv(summary / f"{kind}.csv") for kind in
            ("baseline-gaps", "pairing", "dilution", "resolution", "normal-region", "development")}
    support = read_csv(light / "light-support.csv")
    attribution = []
    for category in CATEGORIES:
        by_class = {k: [row for row in values if row["category"] == category] for k, values in rows.items()}
        gaps = {row["official"]: row["B6_minus_official_AUPRO_pp"] for row in by_class["baseline-gaps"]}
        pair, = by_class["pairing"]
        b4, = [row for row in by_class["dilution"] if row["method"] == "B4" and row["visible_lights"] == "10"]
        area, = [row for row in by_class["resolution"] if row["method"] == "B6" and row["area"] == "small"]
        normal, = [row for row in by_class["normal-region"] if row["method"] == "B6"]
        sparse, = [row for row in support if row["category"] == category and row["positive_B4_lights"] == "1-3"]
        attribution.append({"category": category, "B6_minus_Dinomaly_AUPRO_pp": gaps["Dinomaly"],
                            "B6_minus_INP_Former_AUPRO_pp": gaps["INP-Former"],
                            "annotated_positive_views": pair["views"], "small_masks": area["views"],
                            "B2_B3_contrast_spearman": pair["spearman_view_contrast"],
                            "B2_B3_joint_nonpositive_fraction": pair["both_nonpositive"],
                            "B4_median_mean_to_best_ratio": b4["median_fused_to_best"],
                            "B4_one_to_three_positive_lights": sparse["annotated_defect_views"],
                            "B4_one_to_three_lights_mean_nonpositive": sparse["nonpositive_fused_views"],
                            "B6_empty_mask_ng_score_over_normal_q95": normal["empty_mask_ng_score_over_normal_view_q95"]})
    csv_write(output / "category-attribution.csv", attribution)
    development = rows["development"]
    layer_rows = []
    for category in CATEGORIES[:4]:
        subset = [row for row in development if row["category"] == category]
        for layer in (4, 8, 12):
            conditioned = [float(row["sample_variance"]) for row in subset
                           if int(row["layer"]) == layer and row["method"] == "conditioned"]
            quantiles = np.quantile(conditioned, (.1, .5, .9))
            layer_rows.append({"category": category, "layer": layer, **{
                method: mean_by_layer(subset, layer, method) for method in
                ("conditioned", "light_permuted", "unconditioned", "nine_light", "scaled_x2")},
                "spatial_cell_variance_q10": quantiles[0], "spatial_cell_variance_median": quantiles[1],
                "spatial_cell_variance_q90": quantiles[2]})
    csv_write(output / "development-layers.csv", layer_rows)
    dimension = {"view_light_layer": 12 * 10 * 3, "view_light_layer_patch": 12 * 10 * 3 * 256,
                 "view_light_layer_patch_channel": 12 * 10 * 3 * 256 * 768}
    write_json(output / "feasibility.json", {
        "status": "planning estimates; no calibration fit, no new trained model",
        "fit_objects_per_category": 24, "normal_holdout_objects_per_category": 6,
        "new_independent_test_classes_available": 0, "max_centered_covariance_rank_per_condition": 23,
        "independent_sample_unit": "physical object; patches and views are not independent draws",
        "scenarios": {key: {"cells_per_category": size, "location_plus_scale_values": size * 2,
                            "fp32_bytes": size * 2 * 4} for key, size in dimension.items()},
        "incremental_dense_scalar_scoring": "one lookup, subtraction and scale operation per score cell per evaluated image; no new backbone pass",
        "timing": "estimates only; existing baseline runtime records kept unchanged",
        "decision": "defer TASK-006B until a separate confirmation source and a drift-safe normal-only proxy are registered"
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "light", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO), "write package files outside repository first")
    args.output.mkdir(parents=True, exist_ok=False)
    generate(args.summary, args.light, args.output)


if __name__ == "__main__":
    main()
