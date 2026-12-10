"""Bounded normal-only E0 geometry audit. No cache tensor or model is opened."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from tools.attribution.vicr_inventory import (
    LIGHTS,
    MANIFEST_SHA,
    REPO,
    ensure,
    file_hash,
    ordered_groups,
    read_json,
)
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import roots

CONFIG = REPO / "results/nrc_mechanism/frozen.json"
FOLD = REPO / "results/mechanism_audit/frozen-splits.json"


def gradients(gray, config):
    x = gray.astype(np.float32) / 255
    blur = cv2.GaussianBlur(x, (3, 3), 0.65)
    dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return cv2.magnitude(dx, dy)


def match(source, target, y, x, config):
    r, s = config["template_radius"], config["search_radius"]
    if min(y, x, source.shape[0] - 1 - y, source.shape[1] - 1 - x) < r + s:
        return None, "boundary"
    template = source[y - r : y + r + 1, x - r : x + r + 1]
    if float(template.std()) < config["texture_std"]:
        return None, "low_texture"
    patch = target[y - r - s : y + r + s + 1, x - r - s : x + r + s + 1]
    corr = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (cx, cy) = cv2.minMaxLoc(corr)
    if not np.isfinite(score) or score < config["ncc_min"]:
        return None, "low_similarity"
    if min(cx, cy, 2 * s - cx, 2 * s - cy) <= 0:
        return None, "search_boundary"
    others = corr.copy()
    q = config["uniqueness_radius"]
    others[max(0, cy - q) : cy + q + 1, max(0, cx - q) : cx + q + 1] = -np.inf
    if score - float(others.max()) < config["uniqueness_gap"]:
        return None, "ambiguous"

    def refine(a, b, c):
        curve = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5)) if curve < 0 else 0.0

    px = refine(*map(float, corr[cy, cx - 1 : cx + 2]))
    py = refine(*map(float, corr[cy - 1 : cy + 2, cx]))
    return (cx - s + px, cy - s + py), "valid"


def alignment(source, target, config):
    counts = {
        k: 0
        for k in (
            "boundary",
            "low_texture",
            "low_similarity",
            "search_boundary",
            "ambiguous",
            "reverse_invalid",
            "inconsistent",
        )
    }
    measured = []
    for y in range(7, 224, 14):
        for x in range(7, 224, 14):
            move, status = match(source, target, y, x, config)
            if move is None:
                counts[status] += 1
                continue
            dx, dy = move
            nx, ny = round(x + dx), round(y + dy)
            back, _ = match(target, source, ny, nx, config)
            if back is None:
                counts["reverse_invalid"] += 1
                continue
            if np.hypot(nx + back[0] - x, ny + back[1] - y) > config["round_trip_px"]:
                counts["inconsistent"] += 1
                continue
            measured.append(float(np.hypot(dx, dy)))
    valid = len(measured)
    near = sum(x <= config["displacement_px"] for x in measured)
    denominator = 256
    ensure(valid + sum(counts.values()) == denominator, "anchor accounting mismatch")
    coverage = valid / denominator
    ratio = near / valid if valid else None
    return {
        "anchors": denominator,
        **counts,
        "valid": valid,
        "within_limit": near,
        "coverage": coverage,
        "within_valid": ratio,
        "median_px": float(np.median(measured)) if measured else None,
        "p90_px": float(np.quantile(measured, 0.9)) if measured else None,
        "pass": bool(
            coverage >= config["coverage_min"]
            and ratio is not None
            and ratio >= config["within_valid_min"]
        ),
    }


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_normal(path, config):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as pic:
        ensure(pic.size == (1024, 1024), "changed native RGB dimensions")
        gray = np.asarray(pic.convert("L"))
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    return gradients(resized, config), sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("manifest", "initial", "bird", "holdout", "output"):
        parser.add_argument("--" + label, type=Path, required=True)
    a = parser.parse_args()
    enable_offline()
    cv2.setNumThreads(1)
    ensure(file_hash(a.manifest) == MANIFEST_SHA, "manifest changed")
    ensure(not a.output.resolve().is_relative_to(REPO), "output must be external")
    config = read_json(CONFIG)
    ensure(file_hash(FOLD) == config["fold_sha256"], "frozen normal roles changed")
    rules = config["alignment"]
    data = read_json(a.manifest)
    folds = read_json(FOLD)["folds"]
    p0 = REPO / "results/generalization_audit/object-history.csv"
    with p0.open(newline="", encoding="utf-8") as f:
        ledger = {
            (r["category"], r["object_sha256"]): r
            for r in csv.DictReader(f)
            if r["official_group"] == "train_good"
        }
    a.output.mkdir(parents=True, exist_ok=False)
    pairs, groups, categories, inputs = [], [], [], []
    started = perf_counter()
    for cat, fold in sorted(folds.items()):
        rows = data["train"][cat]
        ids, _ = ordered_groups(rows, cat)
        expected = {key for part in fold.values() for key in part}
        ensure(
            ids == expected and len(ids) == sum(map(len, fold.values())),
            "roles overlap or do not bind",
        )
        ensure(
            len(fold["fit"]) == 18 and len(fold["calibration"]) == 6,
            "normal split differs",
        )
        for part, objects in fold.items():
            ensure(
                all(
                    ledger[cat, obj]["TASK007A2"].split(";")[0] == part
                    for obj in objects
                ),
                "historical normal role differs",
            )
        lookup = {}
        for row in rows:
            path = Path(row["img_path"])
            ensure(
                path.parts[1] == "Good"
                and row["image_anomaly"] == row["object_anomaly"] == 0,
                "not normal training RGB",
            )
            obj = sha256(path.parent.as_posix().encode()).hexdigest()
            lookup[obj, row["view"], row["illumination"]] = path
        root = roots(cat, a.initial, a.bird, a.holdout)
        begin = len(groups)
        with ThreadPoolExecutor(config["resources"]["rgb_workers"]) as pool:
            for obj in fold["fit"][:3]:
                for view in ("000", "180"):
                    paths = [lookup[obj, view, lamp] for lamp in LIGHTS]
                    loaded = list(
                        pool.map(lambda p: load_normal(root / p, rules), paths)
                    )
                    for lamp, p, (_, checksum) in zip(
                        LIGHTS, paths, loaded, strict=True
                    ):
                        inputs.append(
                            {
                                "category": cat,
                                "object": obj,
                                "view": view,
                                "light": lamp,
                                "path": p.as_posix(),
                                "sha256": checksum,
                            }
                        )
                    fixed = loaded[0][0]
                    results = [alignment(fixed, x, rules) for x, _ in loaded[1:]]
                    for lamp, r in zip(LIGHTS[1:], results, strict=True):
                        pairs.append(
                            {
                                "category": cat,
                                "object": obj,
                                "view": view,
                                "target": lamp,
                                **r,
                            }
                        )
                    groups.append(
                        {
                            "category": cat,
                            "object": obj,
                            "view": view,
                            "passing_pairs": sum(r["pass"] for r in results),
                            "min_pair_coverage": min(r["coverage"] for r in results),
                            "pass": all(r["pass"] for r in results),
                        }
                    )
        passed = sum(r["pass"] for r in groups[begin:])
        categories.append(
            {
                "category": cat,
                "passing_groups": passed,
                "groups": 6,
                "pass": passed >= rules["minimum_groups_per_category"],
            }
        )
        print(cat, passed, "/ 6 groups", flush=True)
    ensure(
        (len(inputs), len(pairs), len(groups), len(categories)) == (600, 540, 60, 10),
        "incomplete E0 coverage",
    )
    lamp_rows = []
    for cat in sorted(folds):
        for lamp in LIGHTS[1:]:
            run = [p for p in pairs if p["category"] == cat and p["target"] == lamp]
            lamp_rows.append(
                {
                    "category": cat,
                    "target": lamp,
                    "pairs": len(run),
                    "failed_pairs": sum(not p["pass"] for p in run),
                    "valid_anchors": sum(p["valid"] for p in run),
                    "anchors": sum(p["anchors"] for p in run),
                    "within_limit": sum(p["within_limit"] for p in run),
                }
            )
    for name, rows in (
        ("pairs", pairs),
        ("groups", groups),
        ("categories", categories),
        ("by-light", lamp_rows),
        ("image-ledger", inputs),
    ):
        table(a.output / (name + ".csv"), rows)
    ok = sum(row["pass"] for row in categories)
    report = {
        "stage": "E0_ALIGNMENT",
        "decision": "PASS"
        if ok >= rules["minimum_categories"]
        else "BLOCKED_ALIGNMENT",
        "passed_categories": ok,
        "categories": len(categories),
        "tested_images": len(inputs),
        "pairs": len(pairs),
        "passing_pairs": sum(p["pass"] for p in pairs),
        "valid_anchors": sum(p["valid"] for p in pairs),
        "candidate_anchors": 256 * len(pairs),
        "elapsed_seconds": perf_counter() - started,
        "frozen_config_sha256": file_hash(CONFIG),
        "manifest_sha256": MANIFEST_SHA,
        "cpu_opencv": cv2.__version__,
        "numpy": np.__version__,
        "model_forwards": 0,
        "fit_runs": 0,
        "feature_extractions": 0,
        "cache_tensor_reads": 0,
        "synthetic_defect_runs": 0,
        "official_test_reads": 0,
        "training_runs": 0,
        "new_scores": 0,
        "download_bytes": 0,
        "artifacts": {p.name: file_hash(p) for p in sorted(a.output.glob("*.csv"))},
    }
    (a.output / "receipt.json").write_bytes(
        (json.dumps(report, indent=2) + "\n").encode()
    )
    print(report["decision"], ok, flush=True)


if __name__ == "__main__":
    main()
