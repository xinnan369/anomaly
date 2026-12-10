"""Evaluate the sole frozen P2 score bank with object-aligned masks and contrasts."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from tools.attribution.generalization_masks import pixels
from tools.attribution.p2_metrics import (
    ap_from_tables,
    ap_tables,
    bootstrap_weights,
    integrate_histograms,
    region_histograms,
)
from tools.attribution.p2_run import (
    MANIFEST,
    P0,
    REGISTRY,
    registered,
    resize,
    text_sha,
)
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import roots
from vicad_syn.data.manifest import VIEWS
from vicad_syn.experiment import check, digest, read_json, write_json


MAIN = "P10/top2"
AP_INTERVAL = {MAIN, "P10/mean", "P4/top2", "P7/top2", "P10_no_delta/top2"}
COMPARISONS = ("P10/mean", "P4/top2", "P7/top2", "P10_no_delta/top2")


def table(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            list(dict.fromkeys(k for row in records for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)


def mask_sequence(selected, root, objects):
    group = {(g.identity, g.view): g for g in selected}
    blank = np.zeros((224, 224), bool)
    loaded = lru_cache(None)(lambda name: pixels(root / name))
    masks, obj, view, names = [], [], [], []
    for key in objects:
        subset = [group[key, no] for no in VIEWS]
        obj.append(subset[0].records[0]["object_anomaly"])
        names.extend(f"{g.records[0]['object_name']}_{g.view}" for g in subset)
        for g in subset:
            page = blank.copy()
            for r in g.records:
                if r["image_anomaly"]:
                    page |= loaded(r["mask_path"])
            masks.append(page)
            view.append(max(r["image_anomaly"] for r in g.records))
    return (
        np.stack(masks).reshape(-1, 12, 224, 224),
        np.asarray(obj),
        np.asarray(view).reshape(-1, 12),
        names,
    )


def fuse(lamps, agg):
    # Device and reduction order match A2 and frozen normal calibration.
    match agg:
        case "mean":
            return lamps.mean(dim=-2)
        case "top2":
            return lamps.topk(2, dim=-2).values.mean(dim=-2)
        case "max":
            return lamps.amax(dim=-2)
        case _:
            raise ValueError(agg)


def maps224(patches):
    return np.concatenate([resize(p).cpu().numpy() for p in patches.split(4)])


def binary_auc(labels, scores):
    return (
        float(roc_auc_score(labels.reshape(-1), scores.reshape(-1)))
        if np.unique(labels).size == 2
        else None
    )


def point_ap(maps, masks, weights, settings, interval):
    start = perf_counter()
    p, t = ap_tables(maps, masks)
    elapsed = perf_counter() - start
    point = float(ap_from_tables(p, t, np.ones((1, len(maps)), np.int16), "cuda")[0])
    receipt = {
        "positive_thresholds": p.shape[1],
        "AP_preparation_seconds": elapsed,
        "AP_table_bytes": p.nbytes + t.nbytes,
        "bootstrap_draws": 0,
    }
    samples = None
    if interval:
        before = perf_counter()
        try:
            samples = ap_from_tables(
                p,
                t,
                weights,
                "cuda",
                deadline=before + settings["AP_interval_timeout_seconds"],
            )
            receipt["bootstrap_draws"] = int(np.isfinite(samples).sum())
            if receipt["bootstrap_draws"] != len(weights):
                samples = None
                receipt["AP_interval_reason"] = "DEGENERATE_DRAW"
        except (TimeoutError, torch.cuda.OutOfMemoryError) as error:
            receipt["AP_interval_reason"] = str(error)
        receipt["AP_interval_seconds"] = perf_counter() - before
    return point, samples, receipt


def area_rate(array, threshold):
    return (array > threshold).mean(axis=(1, 2, 3))


def checks_and_controls(b, arrays, controls, objects, cal):
    lookup = {key: i for i, key in enumerate(objects)}
    views = {view: i for i, view in enumerate(VIEWS)}
    combined = {}
    for i, (obj, view, roi) in enumerate(
        zip(controls["identity"], controls["view"], controls["roi"], strict=True)
    ):
        for k, name in enumerate(
            ("local_gain", "four_light_gain", "sustained_texture")
        ):
            patch = controls["maps"][i, k, b]
            new = resize(torch.as_tensor(patch, device="cuda")).cpu().numpy()
            old = arrays[lookup[obj], views[view]]
            entry = combined.setdefault(
                (obj, name),
                {"pixel_delta": 0, "max_delta": 0.0, "AP": [], "view_count": 0},
            )
            entry["pixel_delta"] += int((new > cal["pixel"]).sum()) - int(
                (old > cal["pixel"]).sum()
            )
            entry["max_delta"] += float(new.max()) - float(old.max())
            entry["view_count"] += 1
            if name == "sustained_texture":
                mask = np.zeros((16, 16), np.uint8)
                mask.flat[roi] = 1
                entry["AP"].append(float(average_precision_score(mask.ravel(), patch)))
    output = []
    for (obj, name), entry in combined.items():
        check(entry["view_count"] == 2, "normal control must replace exactly two views")
        original = arrays[lookup[obj]]
        clean = float(original.max(axis=(1, 2)).mean())
        score = clean + entry["max_delta"] / 12
        output.append(
            {
                "object": obj,
                "condition": name,
                "views": 2,
                "pixel_excess_area_delta": entry["pixel_delta"] / original.size,
                "object_score": score,
                "object_over": int(score > cal["object"]),
                "object_over_delta": int(score > cal["object"])
                - int(clean > cal["object"]),
                "synthetic_patch_AP": float(np.mean(entry["AP"]))
                if entry["AP"]
                else None,
            }
        )
    return output


def sensitivity(lamps, m, p1, targets, labels):
    result = []
    for i, seq in enumerate(p1["light_permutations"]):
        for size in p1["light_counts"]:
            if size == 10 and i > 0:
                continue
            # Canonical order at full coverage; leave exactly the same full-lamp mask.
            active = range(10) if size == 10 else [x - 1 for x in seq[:size]]
            selected = lamps[:, :, list(active), :]
            if size == 2:
                check(
                    torch.equal(fuse(selected, "mean"), fuse(selected, "top2")),
                    "2-lamp identity failed",
                )
            for agg in ("mean", "top2", "max"):
                scores = resize(fuse(selected, agg)).amax(dim=(-2, -1)).cpu().numpy()
                result.append(
                    {
                        "path": m,
                        "aggregation": agg,
                        "permutation": i,
                        "lights": size,
                        "I-AUROC": binary_auc(targets, scores),
                        "O-AUROC": binary_auc(labels, scores.mean(1)),
                    }
                )
    return result


def evaluated(category, args, rows, p1, registry, rng):
    original = args.output / "test" / category
    folder = args.output / "metrics" / category
    folder.mkdir(parents=True, exist_ok=False)
    scored = read_json(original / "receipt.json")
    check(
        all(digest(original / n) == h for n, h in scored["artifacts"].items()),
        "frozen score arrays changed",
    )
    ordering = read_json(original / "ordering.json")
    check(ordering["views"] == list(VIEWS), "invalid view order")
    objects = ordering["objects"]
    masks, labels, meta, names = mask_sequence(
        rows, roots(category, args.initial, args.bird, args.holdout), objects
    )
    targets = masks.any(axis=(2, 3))
    check(len(labels) * 120 == scored["frames"], "test rows incomplete")
    weights = bootstrap_weights(labels, rng, p1["bootstrap"]["replicates"])
    np.save(folder / "bootstrap-weights.npy", weights, allow_pickle=False)
    cal = read_json(args.output / "fit" / category / "calibration.json")
    check(
        digest(args.output / "fit" / category / "calibration.json")
        == scored["calibration_sha256"],
        "threshold changed",
    )
    thresholds = {r["method"]: r for r in cal["thresholds"]}
    controls = np.load(original / "controls.npz", allow_pickle=False)
    bank = np.load(original / "lamps.npy", mmap_mode="r", allow_pickle=False)
    result, objects_out, subsets, normal = [], [], [], []
    samples = {}
    for j, m in enumerate(ordering["methods"]):
        lamps = torch.as_tensor(bank[:, :, j].copy(), device="cuda")
        subsets.extend(sensitivity(lamps, m, p1, targets, labels))
        for k, agg in enumerate(("mean", "top2", "max")):
            method = m + "/" + agg
            threshold = thresholds[method]
            patches = fuse(lamps, agg)
            maps = maps224(patches)
            view_scores = maps.max(axis=(-2, -1))
            object_scores = view_scores.mean(1)
            pixels = area_rate(maps, threshold["pixel"])
            pos, neg, pro = region_histograms(maps, masks, "cuda")
            point, draws, resources = point_ap(
                maps, masks, weights, registry["resources"], method in AP_INTERVAL
            )
            normal_weights = weights[:, labels == 0]
            if method in AP_INTERVAL:
                samples[m + "_" + agg + "_pro30"] = integrate_histograms(
                    weights @ pos, weights @ neg, 0.3
                )
                samples[m + "_" + agg + "_pro05"] = integrate_histograms(
                    weights @ pos, weights @ neg, 0.05
                )
                if draws is not None:
                    samples[m + "_" + agg + "_ap"] = draws
                samples[m + "_" + agg + "_normal"] = (
                    normal_weights @ pixels[labels == 0] / (labels == 0).sum()
                )
            result.append(
                {
                    "category": category,
                    "method": method,
                    "Pixel_AP": point,
                    "AUPRO_030": pro,
                    "AUPRO_005": float(
                        integrate_histograms(pos.sum(0), neg.sum(0), 0.05)
                    ),
                    "I_AUROC": binary_auc(targets, view_scores),
                    "I_AUROC_metadata": binary_auc(meta, view_scores),
                    "O_AUROC": binary_auc(labels, object_scores),
                    "mask_metadata_disagreements": int((targets != meta).sum()),
                    "normal_area": float(pixels[labels == 0].mean()),
                    "normal_object_over": float(
                        (object_scores[labels == 0] > threshold["object"]).mean()
                    ),
                    **resources,
                }
            )
            for i, obj in enumerate(objects):
                objects_out.append(
                    {
                        "category": category,
                        "method": method,
                        "object": obj,
                        "label": int(labels[i]),
                        "pixel_area": float(pixels[i]),
                        "object_score": float(object_scores[i]),
                        "object_over": int(object_scores[i] > threshold["object"]),
                    }
                )
            normal.extend(
                {"category": category, "method": method, **r}
                for r in checks_and_controls(
                    j * 3 + k, maps, controls, objects, threshold
                )
            )
        print(category, m, "metrics", flush=True)
    table(folder / "metrics.csv", result)
    table(folder / "objects.csv", objects_out)
    table(folder / "subsets.csv", subsets)
    table(folder / "normal-controls.csv", normal)
    np.savez(folder / "draws.npz", **samples)
    write_json(
        folder / "receipt.json",
        {
            "score_sha256": digest(original / "receipt.json"),
            "mask_sha256": __import__("hashlib").sha256(masks.tobytes()).hexdigest(),
            "tested_objects": len(objects),
            "tested_views": targets.size,
            "artifacts": {p.name: digest(p) for p in folder.iterdir() if p.is_file()},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "initial", "bird", "holdout", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    torch.set_num_threads(4)
    registry = read_json(REGISTRY)
    p1 = read_json(P0 / "frozen.json")
    run = read_json(args.output / "test-receipt.json")
    check(
        run["config_sha256"] == text_sha(REGISTRY)
        and digest(args.manifest) == MANIFEST,
        "frozen scoring differs",
    )
    categories = registered(read_json(args.manifest), p1)
    rng = np.random.default_rng(p1["seed"])
    for category, (_, rows, _) in categories.items():
        metric = args.output / "metrics" / category
        # Recovery of fully completed categories still advances the registered RNG.
        if (metric / "receipt.json").is_file():
            count = Counter(g.records[0]["object_anomaly"] for g in rows)
            bootstrap_weights(
                np.repeat([0, 1], [count[0] // 12, count[1] // 12]),
                rng,
                p1["bootstrap"]["replicates"],
            )
            continue
        check(
            digest(args.output / "test" / category / "receipt.json")
            == run["result"][category],
            "score receipt changed",
        )
        evaluated(category, args, rows, p1, registry, rng)


if __name__ == "__main__":
    main()
