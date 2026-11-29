"""Separate ground-truth mask reuse from per-light positive response support."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.attribution.analyze import CATEGORIES, PROTOCOL, REPO, contrast, csv_write, grouped_arrays, mean, pixel_pool
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json, write_json


def category_rows(category, manifest, args, audit):
    test = groups(manifest["test"][category], category)
    keys = [(category, g.records[0]["object_name"], g.records[0]["object_anomaly"], g.view) for g in test]
    root = args.task002 / "evaluations" if category in CATEGORIES[:4] else args.official / "evaluation"
    path = root / "inpformer" / category
    proof = read_json(path / "predictions.json")
    check(digest(path / "predictions.json") == audit["official"]["INP-Former"]["predictions_receipt_sha256"]
          and digest(path / "raw/imgs_masks.npy") == proof["raw"]["imgs_masks.npy"]["sha256"], "mask proof changed")
    indexes, _, _, raw = grouped_arrays(path, keys)
    response_path = args.ablation / category / "seed-42/B4/patch-contributions.npy"
    check(digest(response_path) == audit["vicad"]["B4"]["patch_sha256"], "response proof changed")
    response = np.load(response_path, mmap_mode="r", allow_pickle=False).reshape(-1, 10, 16, 16)
    mask_paths = Counter()
    pixel_support = Counter()
    margin_rows = []
    source_in_empty_official_masks = Counter()
    for index, (item, offsets) in enumerate(zip(test, indexes, strict=True)):
        names = [row["mask_path"] for row in item.records if row["mask_path"]]
        mask_paths[len(names), len(set(names))] += 1
        if not names:
            pixel_support[0] += 1
            continue
        masks = np.asarray(raw[offsets, 0])
        count = int(masks.any(axis=(1, 2)).sum())
        pixel_support[count] += 1
        if not count:
            check(len(set(names)) == 1, "inspect distinct native masks separately")
            dataset = (args.task002 / "dataset" if category in CATEGORIES[:4] else
                       args.bird_dataset if category == "Bird" else args.holdout_dataset)
            with Image.open(dataset / names[0]) as source:
                binary = (np.asarray(source.convert("L")) > 0).astype(np.uint8) * 255
            occupied = bool(binary.any())
            source_in_empty_official_masks["nonempty" if occupied else "empty"] += 1
            bilinear = np.asarray(Image.fromarray(binary).resize((224, 224), Image.Resampling.BILINEAR))
            check(not (bilinear == 255).any(), "pinned bilinear/integer export does not reproduce empty mask")
            if bilinear.any():
                source_in_empty_official_masks["fractional_only_at_224"] += 1
            continue
        coverage = pixel_pool(masks.max(axis=0))
        values, _ = contrast(response[index], coverage)
        check(np.isfinite(values).all(), "nonfinite light margins")
        margin_rows.append({"positive_lights": int((values > 0).sum()),
                            "fused_margin": float(values.mean()), "best_margin": float(values.max())})
    result = []
    for bucket, lower, upper in (("0", 0, 0), ("1-3", 1, 3), ("4-9", 4, 9), ("10", 10, 10)):
        selected = [row for row in margin_rows if lower <= row["positive_lights"] <= upper]
        result.append({"category": category, "positive_B4_lights": bucket, "annotated_defect_views": len(selected),
                       "nonpositive_fused_views": sum(row["fused_margin"] <= 0 for row in selected),
                       "mean_fused_margin": mean([row["fused_margin"] for row in selected]),
                       "mean_best_margin": mean([row["best_margin"] for row in selected])})
    return result, {"nonempty_mask_paths_and_distinct_count": {f"{a}/{b}": n for (a, b), n in sorted(mask_paths.items())},
                    "pixel_nonempty_light_counts": dict(sorted(pixel_support.items())),
                    "native_png_when_official_mask_empty": dict(source_in_empty_official_masks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "ablation", "official", "task002", "bird-dataset", "holdout-dataset", "summary", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and digest(args.manifest) == MANIFEST, "invalid local assets")
    audit = read_json(args.summary / "asset-audit.json")
    check(audit["status"] == "PASS" and audit["protocol_sha256"] == digest(PROTOCOL), "summary audit differs")
    manifest = read_json(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, annotation = [], {}
    for category in CATEGORIES:
        table, annotation[category] = category_rows(category, manifest, args, audit["categories"][category])
        rows.extend(table)
        print(category, "light support PASS", flush=True)
    csv_write(args.output / "light-support.csv", rows)
    write_json(args.output / "visibility-provenance.json", {"manifest_sha256": MANIFEST,
              "protocol_sha256": digest(PROTOCOL), "categories": annotation})


if __name__ == "__main__":
    main()
