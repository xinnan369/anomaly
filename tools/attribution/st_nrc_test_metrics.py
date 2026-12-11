"""Read the completed ST-NRC score bank and evaluate the frozen H3 protocol."""

import argparse
import resource
import shutil
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score
import torch

from tools.attribution import st_nrc_run as normal
from tools.attribution import st_nrc_test_score as score
from tools.attribution.p2_evaluate import binary_auc, table
from tools.attribution.p2_metrics import (
    ap_from_tables,
    ap_tables,
    bootstrap_weights,
    integrate_histograms,
    region_histograms,
)
from tools.comprehensive.offline import enable_offline
from tools.attribution.vicr_inventory import ensure, read_json

PRIMARY = (("T3", "T2"), ("T4", "T3"), ("T5", "T2"), ("T5", "T4"))
REGIONS = (("T2", "T1"), *PRIMARY)
FAMILY = ("T2", "T3", "T4", "T5")
REGION_SIZES = ("all", "tiny", "small", "large")
AUX_RAW = ("T7_ring_joint", "T6_E_id", "T6_E_joint", "T7_E_joint")
METHODS = score.ALIASES + AUX_RAW


def resize(raw):
    x = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)).reshape(
        -1, 1, 16, 16
    )
    return (
        torch.nn.functional.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False
        )
        .numpy()
        .reshape(*raw.shape[:-1], 224, 224)
    )


def surfaces(masks):
    result = []
    for obj, stack in enumerate(masks):
        for view, mask in enumerate(stack):
            marked, n = label(mask, structure=np.ones((3, 3), dtype=bool))
            flat = marked.reshape(-1)
            for i in range(1, n + 1):
                indices = np.flatnonzero(flat == i)
                size = len(indices)
                result.append(
                    (
                        obj,
                        view,
                        indices,
                        "tiny" if size < 196 else "small" if size <= 784 else "large",
                    )
                )
    return result


def pooled_region_draws(weights, obj, values, n):
    counts = np.bincount(obj, minlength=n)
    sums = np.bincount(obj, weights=values, minlength=n)
    sample = weights @ counts
    return np.divide(
        weights @ sums, sample, out=np.full(weights.shape[0], np.nan), where=sample > 0
    )


def region_comparison(category, objects, regions, cover, weights):
    records, samples = [], {}
    obj = np.array([p[0] for p in regions])
    sizes = np.array([p[3] for p in regions])
    for candidate, base in REGIONS:
        old, new = cover[base], cover[candidate]
        hit_old, hit_new = old >= 0.5, new >= 0.5
        net = hit_new.astype(int) - hit_old
        diff = new - old
        for size in REGION_SIZES:
            take = np.ones(len(regions), bool) if size == "all" else sizes == size
            if not take.any():
                records.append(
                    {
                        "category": category,
                        "comparison": f"{candidate}-{base}",
                        "size": size,
                        "regions": 0,
                    }
                )
                continue
            affected = obj[take]
            records.append(
                {
                    "category": category,
                    "comparison": f"{candidate}-{base}",
                    "size": size,
                    "regions": int(take.sum()),
                    "objects": len(set(affected)),
                    "pixels": sum(
                        len(r[2]) for flag, r in zip(take, regions, strict=True) if flag
                    ),
                    "recovered": int((net[take] > 0).sum()),
                    "lost": int((net[take] < 0).sum()),
                    "both_detected": int((hit_old[take] & hit_new[take]).sum()),
                    "both_missed": int((~hit_old[take] & ~hit_new[take]).sum()),
                    "base_any_hit": int((old[take] > 0).sum()),
                    "candidate_any_hit": int((new[take] > 0).sum()),
                    "net_recovery": float(net[take].mean()),
                    "coverage_difference": float(diff[take].mean()),
                }
            )
            tag = f"{candidate}-{base}_{size}"
            samples[tag + "_net"] = pooled_region_draws(
                weights, affected, net[take], len(objects)
            )
            samples[tag + "_coverage"] = pooled_region_draws(
                weights, affected, diff[take], len(objects)
            )
    return records, samples


def direct_ap(maps, masks, counts):
    ids = np.repeat(np.arange(len(counts)), counts)
    # sklearn sample weights replicate whole objects exactly, including zero-weight objects.
    sample = np.broadcast_to(counts.reshape(-1, 1, 1, 1), maps.shape)
    ensure(len(ids) == len(counts), "stratified draw count differs")
    return average_precision_score(
        masks.reshape(-1), maps.reshape(-1), sample_weight=sample.reshape(-1)
    )


def evaluate_category(output, cat, audit, cfg, rng, deadline):
    entry = next(row for row in audit["masks"] if row["category"] == cat)
    targets = output / f"{cat}-targets.npz"
    ensure(
        normal.digest(targets) == entry["mask_bundle_sha256"], "target bundle differs"
    )
    with np.load(targets, allow_pickle=False) as t:
        objects = t["objects"].tolist()
        masks, labels, metadata = (t[k] for k in ("masks", "labels", "metadata"))
    weights = bootstrap_weights(labels, rng, 10000)
    path = output / "metrics" / cat
    if (path / "receipt.json").exists():
        old = read_json(path / "receipt.json")
        ensure(
            all(normal.digest(path / key) == val for key, val in old.items()),
            "completed metrics differ",
        )
        return
    path.mkdir(parents=True, exist_ok=False)
    threshold = read_json(normal.RESULTS / "calibration.json")["classes"][cat]
    normal_only = labels == 0
    mask_labels = masks.any(axis=(-2, -1))
    planes = []
    raw = []
    for view in range(12):
        src = output / "scores" / cat / f"view-{view:02d}.npz"
        r = read_json(src.with_suffix(".json"))
        ensure(
            r["objects"] == objects and normal.digest(src) == r["sha256"],
            "score order/hash differs",
        )
        with np.load(src, allow_pickle=False) as value:
            planes.append(value["calibrated"])
            raw.append(value["raw"])
    all_patches = np.concatenate(
        (
            np.stack(planes, axis=1),
            np.stack(raw, axis=1)[:, :, [score.RAW.index(m) for m in AUX_RAW]],
        ),
        axis=2,
    )
    region = surfaces(masks)
    rows, objects_out, cover, draws, checks = [], [], {}, {}, []
    np.save(path / "bootstrap-weights.npy", weights, allow_pickle=False)
    for idx, method in enumerate(METHODS):
        used = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
        if (
            time.perf_counter() > deadline
            or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            > cfg["host_rss_bytes"]
            or used >= cfg["output_bytes"]
            or shutil.disk_usage(output).free < cfg["reserve_free_bytes"]
        ):
            raise TimeoutError(
                "BLOCKED_RESOURCE: frozen evaluation wall clock exceeded"
            )
        patches = all_patches[:, :, idx]
        maps = resize(patches)
        view_scores = patches.max(axis=-1)
        obj_scores = view_scores.mean(axis=1)
        p, t = ap_tables(maps, masks)
        ones = np.ones((1, len(objects)), dtype=np.int16)
        ap = float(ap_from_tables(p, t, ones, "cuda", deadline=deadline)[0])
        pos, neg, pro30 = region_histograms(maps, masks, "cuda")
        pro05 = float(integrate_histograms(pos.sum(0), neg.sum(0), 0.05))
        if method in FAMILY:
            draws[method + "_ap"] = ap_from_tables(
                p, t, weights, "cuda", batch=8, deadline=deadline
            )
            for limit, tag in ((0.30, "pro30"), (0.05, "pro05")):
                draws[method + "_" + tag] = integrate_histograms(
                    weights @ pos, weights @ neg, limit
                )
            if cat in {"Bird", "Car"}:
                for key, counts, fast in (
                    ("point", ones[0], ap),
                    ("draw0", weights[0], draws[method + "_ap"][0]),
                    ("draw9999", weights[-1], draws[method + "_ap"][-1]),
                ):
                    direct = direct_ap(maps, masks, counts)
                    ensure(
                        abs(direct - fast) < 1e-10, "independent direct AP disagrees"
                    )
                    checks.append(
                        {
                            "method": method,
                            "draw": key,
                            "fast": float(fast),
                            "direct": float(direct),
                            "abs_error": abs(float(fast) - direct),
                        }
                    )
        row = {
            "category": cat,
            "method": method,
            "pixel_ap": ap,
            "aupro30": pro30,
            "aupro05": pro05,
            "o_auroc": binary_auc(labels, obj_scores),
            "i_auroc_mask": binary_auc(mask_labels, view_scores),
            "i_auroc_metadata": binary_auc(metadata, view_scores),
            "positive_pixels": int(masks.sum()),
            "negative_pixels": int(masks.size - masks.sum()),
            "regions": len(region),
            "unique_positive_thresholds": p.shape[1],
            "repeated_positive_scores": int(masks.sum() - p.shape[1]),
        }
        del p, t
        if idx < len(score.ALIASES):
            th, objth = threshold["patch"][idx], threshold["object"][idx]
            over = maps > th
            local = over.mean(axis=(1, 2, 3))
            patch_rate = (patches > th).mean(axis=(1, 2))
            obj = obj_scores > objth
            hits = (over & ~masks).sum(axis=(1, 2, 3))
            backgrounds = (~masks).sum(axis=(1, 2, 3))
            cover[method] = np.array(
                [over[i, v].reshape(-1)[pixels].mean() for i, v, pixels, _ in region]
            )
            row.update(
                normal_pixel=float(local[normal_only].mean()),
                normal_patch=float(patch_rate[normal_only].mean()),
                normal_object=float(obj[normal_only].mean()),
                abnormal_background=float(
                    (hits[~normal_only] / backgrounds[~normal_only]).mean()
                ),
            )
            w = weights[:, normal_only]
            draws[method + "_normal_pixel"] = w @ local[normal_only] / normal_only.sum()
            draws[method + "_normal_object"] = w @ obj[normal_only] / normal_only.sum()
            draws[method + "_abnormal_background"] = (
                weights[:, ~normal_only]
                @ (hits[~normal_only] / backgrounds[~normal_only])
                / (~normal_only).sum()
            )
            for j, ident in enumerate(objects):
                objects_out.append(
                    {
                        "category": cat,
                        "object_sha256": ident,
                        "anomaly": int(labels[j]),
                        "method": method,
                        "object_score": float(obj_scores[j]),
                        "object_exceeds": int(obj[j]),
                        "pixel_exceeds": float(local[j]),
                        "patch_exceeds": float(patch_rate[j]),
                        "background_exceeds": float(hits[j] / backgrounds[j]),
                    }
                )
            del over
        rows.append(row)
        print(cat, method, "AP", ap, flush=True)
    records, region_draws = region_comparison(cat, objects, region, cover, weights)
    region_ids = np.array([x[0] for x in region])
    transitions = []
    for candidate, base in REGIONS:
        obj_rows = {
            name: [r for r in objects_out if r["method"] == name]
            for name in (candidate, base)
        }
        for j, key in enumerate(objects):
            old, new = (obj_rows[m][j] for m in (base, candidate))
            selected = region_ids == j
            old_hit = cover[base][selected] >= 0.5
            new_hit = cover[candidate][selected] >= 0.5
            transitions.append(
                {
                    "category": cat,
                    "comparison": f"{candidate}-{base}",
                    "object_sha256": key,
                    "anomaly": old["anomaly"],
                    "new_object_exceeds": int(
                        not old["object_exceeds"] and new["object_exceeds"]
                    ),
                    "cleared_object_exceeds": int(
                        old["object_exceeds"] and not new["object_exceeds"]
                    ),
                    "recovered_regions": int((~old_hit & new_hit).sum()),
                    "lost_regions": int((old_hit & ~new_hit).sum()),
                    "background_difference": new["background_exceeds"]
                    - old["background_exceeds"],
                }
            )
    table(path / "metrics.csv", rows)
    table(path / "objects.csv", objects_out)
    table(path / "region-pairs.csv", records)
    table(path / "transitions.csv", transitions)
    normal.write(path / "direct-check.json", checks)
    np.savez_compressed(path / "draws.npz", **draws, **region_draws)
    normal.write(
        path / "receipt.json", {p.name: normal.digest(p) for p in path.iterdir()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    torch.set_num_threads(4)
    ensure(torch.cuda.is_available(), "registered ADEval CUDA environment unavailable")
    cfg = read_json(score.ROOT / "frozen.json")
    audit = read_json(args.output / "assets.json")
    ensure(
        read_json(args.output / "score-status.json")["status"] == "PASS",
        "score bank incomplete",
    )
    deadline = time.perf_counter() + cfg["metric_wall_seconds"]
    rng = np.random.default_rng(42013)
    for cat in sorted(x["category"] for x in audit["masks"]):
        evaluate_category(args.output, cat, audit, cfg, rng, deadline)


if __name__ == "__main__":
    main()
