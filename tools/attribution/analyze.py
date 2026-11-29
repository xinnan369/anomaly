"""Audit stored Synergy predictions and attribute localization gaps without fitting."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata, spearmanr

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import FREEZE, MANIFEST, REPO
from vicad_syn.data.manifest import LIGHTS, VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

CATEGORIES = ("Car", "Cube", "Doll", "Ring", "Bird", "Motor", "Teapot", "Tube", "Dice", "Holder")
SETTINGS = ("B1", "B2", "B3", "B4", "B6")
METHODS = {"dinomaly": "Dinomaly", "inpformer": "INP-Former"}
TABLES = REPO / "results/comprehensive_evaluation/tables"
PROTOCOL = REPO / "instructions/TASK-006A.md"
SCALE, SIDE = 14, 224


def read_csv(file):
    with file.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_write(file, rows):
    with file.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def auc(labels, scores):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    positives = int(labels.sum())
    check(0 < positives < len(labels) and np.isfinite(scores).all(), "invalid AUROC inputs")
    return float(100 * (rankdata(scores)[labels].sum() - positives * (positives + 1) / 2)
                 / (positives * (len(labels) - positives)))


def pixel_pool(array):
    return array.reshape(*array.shape[:-2], 16, SCALE, 16, SCALE).mean(axis=(-3, -1))


def contrast(values, coverage):
    axes = (-2, -1)
    positive = coverage.sum(axis=axes)
    negative = (1 - coverage).sum(axis=axes)
    target = np.broadcast_shapes(values.shape[:-2], coverage.shape[:-2])
    inside = np.full(target, np.nan)
    outside = inside.copy()
    np.divide((values * coverage).sum(axis=axes), positive, out=inside, where=positive > 0)
    np.divide((values * (1 - coverage)).sum(axis=axes), negative, out=outside, where=negative > 0)
    return inside - outside, outside


def grouped_arrays(path, group_keys):
    def get(name):
        return np.load(path / "raw" / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    raw_keys = list(zip(get("cls_names"), get("obj_names"), get("object_anomalys"),
                        get("view_list"), get("illumination_list"), strict=True))
    offsets = {key: index for index, key in enumerate(raw_keys)}
    check(len(offsets) == len(raw_keys) == len(group_keys) * 10, "duplicate or missing raw identity")
    indices = np.array([[offsets[(*key, light)] for light in LIGHTS] for key in group_keys])
    return indices, get("anomaly_scores"), get("image_anomalys"), get("imgs_masks")


def verified_array(file, record):
    check(file.stat().st_size == record["bytes"] and digest(file) == record["sha256"], f"bytes differ: {file}")
    return np.load(file, mmap_mode="r", allow_pickle=False)


def get_vicad(category, args, group_keys, labels, official):
    run = args.ablation / category / "seed-42"
    receipt = read_json(run / "ablation.json")
    historical = args.frozen / ("exploratory" if category in CATEGORIES[:4] else "confirmatory") / category
    before_test = read_json(historical / "pretest.json")["binding"]
    check(receipt["status"] == "PASS" and receipt["freeze_sha256"] == FREEZE
          and receipt["checkpoint_sha256"] == before_test["checkpoints"]["42"], "ablation checkpoint differs from freeze")
    outputs, audit = {}, {}
    for setting in SETTINGS:
        score_path = run / f"{setting}-identity.json"
        record = receipt["settings"][setting]
        check(digest(score_path) == record["identity_sha256"], f"invalid saved identity {setting}")
        identity = read_json(score_path)
        views = {(*item["identity"], item["view"]): item for item in identity["views"]}
        check(len(views) == len(group_keys) == len(identity["views"]), "wrong view coverage")
        check([views[key]["label"] for key in group_keys] == labels.tolist(), "view mask labels disagree")
        object_rows = identity["objects"]
        object_keys = {tuple(item["identity"]) for item in object_rows}
        check(object_keys == {key[:3] for key in group_keys} and len(object_keys) == len(object_rows)
              and all(row["label"] == row["identity"][2] for row in object_rows), "object identities differ")
        o = auc([row["label"] for row in object_rows], [row["score"] for row in object_rows])
        i = auc(labels, [views[key]["score"] for key in group_keys])
        point = official[category, setting]
        check(all(abs(value - float(point[key])) < 1e-5 for key, value in zip(("O-AUROC", "I-AUROC"), (o, i)))
              and abs(record["AUPRO"] - float(point["AUPRO"])) < 1e-5, f"{setting} score does not reproduce")
        folder = run / setting
        if setting == "B6":
            seed = historical / "seed-42"
            folder = seed / "selected"
            record = read_json(seed / "evaluation.json")["scores"]["selected"]
        path = folder / "patch-contributions.npy"
        proof = record["fused_and_patch_inputs"][path.name]
        array = verified_array(path, proof)
        check(array.shape == (len(group_keys), 10, 256) and np.isfinite(array).all(), "invalid patch contribution")
        outputs[setting] = array.reshape(-1, 10, 16, 16)
        audit[setting] = {"object_auroc": o, "view_auroc": i,
                          "identity_sha256": digest(score_path), "patch_sha256": proof["sha256"]}
    return outputs, audit


def grouped_metric(keys, scores):
    objects = defaultdict(list)
    for key, score in zip(keys, scores, strict=True):
        objects[key[:3]].append(score)
    check(all(len(values) == len(VIEWS) for values in objects.values()), "short object cohort")
    return auc([k[2] for k in objects], [np.mean(values) for values in objects.values()])


def baseline_fused(path, inputs, group_keys, indices, labels, masks, proof):
    directory = path / "fused"

    def get(column):
        filename = f"view_instance_{column}.npy"
        return verified_array(directory / filename, proof["fused"][filename])

    scores, metadata = inputs
    view_score = scores[indices].mean(axis=1)
    o, i = grouped_metric(group_keys, view_score), auc(labels, view_score)
    fused_candidates = defaultdict(list)
    for row, (name, category, announced) in enumerate(zip(get("names"), get("cls_names"), get("anomalys"), strict=True)):
        fused_candidates[category, name, int(announced)].append(row)
    fused_score, fused_masks, maps = get("anomaly_scores"), get("masks"), get("anomaly_maps")
    check(len(maps) == len(group_keys), "official fused map coverage differs")
    selected = []
    for row, (category, name, _, view) in enumerate(group_keys):
        candidates = fused_candidates[category, f"{name}_{view}", int(metadata[indices[row]].max())]
        match = [r for r in candidates if np.isclose(view_score[row], fused_score[r], rtol=1e-6, atol=0)
                 and np.array_equal(masks[row], fused_masks[r])]
        check(len(match) == 1, f"ambiguous or missing fused identity {category}/{name}/{view}")
        candidates.remove(match[0])
        selected.append(match[0])
    check(not any(fused_candidates.values()), "unused official fusion identities")
    return (o, i), maps, selected, view_score


def summarize_category(category, manifest, args, registered, ablations, hashes):
    train, test = (groups(manifest[split][category], category) for split in ("train", "test"))
    train_ids, test_ids = ({row.identity for row in group} for group in (train, test))
    check(train_ids.isdisjoint(test_ids) and all(row.records[0]["object_anomaly"] == 0 for row in train),
          "invalid official physical split")
    keys = [(category, g.records[0]["object_name"], int(g.records[0]["object_anomaly"]), g.view) for g in test]
    location = args.task002 / "evaluations" if category in CATEGORIES[:4] else args.official / "evaluation"
    mask_location = location / "inpformer" / category
    indices, _, labels_by_image, masks_by_image = grouped_arrays(mask_location, keys)
    proof = read_json(mask_location / "predictions.json")
    check(digest(mask_location / "raw/imgs_masks.npy") == proof["raw"]["imgs_masks.npy"]["sha256"],
          "raw mask bytes differ")
    mask = np.empty((len(keys), SIDE, SIDE), dtype=np.uint8)
    coarse_light = np.empty((len(keys), 10, 16, 16), dtype=np.float32)
    visible = np.empty((len(keys), 10), dtype=bool)
    for row, positions in enumerate(indices):
        block = np.asarray(masks_by_image[positions, 0])
        mask[row] = block.max(axis=0)
        coarse_light[row] = pixel_pool(block)
        visible[row] = block.any(axis=(1, 2))
    fused_visible = mask.any(axis=(1, 2))
    label_difference = int(np.count_nonzero(visible != labels_by_image[indices]))
    coarse = pixel_pool(mask)
    visible_lights = visible.sum(axis=1)
    area_pct = mask.mean(axis=(1, 2)) * 100
    values, vicad = get_vicad(category, args, keys, fused_visible, ablations)
    own_scores = {key: {(*item["identity"], item["view"]): item["score"] for item in read_json(
        args.ablation / category / "seed-42" / (key + "-identity.json"))["views"]} for key in SETTINGS}
    audit = {"train_objects": len(train_ids), "test_objects": len(test_ids), "train_test_overlap": 0,
             "visible_light_metadata_disagreements": label_difference, "vicad": vicad, "official": {}}
    detailed, lights, strata, cases = [], [], [], []
    gaps = [{"category": category, "method": key, **{m: ablations[category, key][m]
             for m in ("O-AUROC", "I-AUROC", "AUPRO")}} for key in SETTINGS]
    strengths = {}
    normal = np.asarray([key[2] == 0 for key in keys])
    normal_per_view = np.asarray([key[3] for key in keys])
    for setting, tensor in values.items():
        gap, bg = contrast(tensor.mean(axis=1), coarse)
        strengths[setting] = gap
        ordered = np.asarray([own_scores[setting][key] for key in keys])
        for view in VIEWS:
            rows = normal_per_view == view
            floor = np.quantile(ordered[rows & normal], .95)
            for r in np.flatnonzero(rows):
                detailed.append({"category": category, "object": keys[r][1], "object_anomaly": keys[r][2],
                                 "view": view, "method": setting, "score": ordered[r], "mask_label": int(fused_visible[r]),
                                 "visible_lights": visible_lights[r], "area_pct": area_pct[r], "fg_minus_bg": gap[r],
                                 "background_mean": bg[r], "normal_view_q95": floor, "over_normal_view_q95": int(ordered[r] > floor)})
        paired, _ = contrast(tensor, coarse[:, None])
        maximum = np.zeros(len(keys))
        maximum[fused_visible] = np.max(paired[fused_visible], axis=1)
        for idx, name in enumerate(LIGHTS):
            shown = visible[:, idx]
            hidden = fused_visible & ~shown
            lights.append({"category": category, "method": setting, "light": name,
                           "visible_views": int(shown.sum()), "invisible_views_of_affected_views": int(hidden.sum()),
                           "visible_region_contrast": mean(paired[shown, idx]),
                           "invisible_region_contrast": mean(paired[hidden, idx]),
                           "visible_light_own_mask_contrast": mean(contrast(tensor[shown, idx],
                                                                           coarse_light[shown, idx])[0])})
        for title, sel in (("1-3", (visible_lights >= 1) & (visible_lights <= 3)),
                           ("4-9", (visible_lights >= 4) & (visible_lights <= 9)), ("10", visible_lights == 10)):
            active = sel & (maximum > 0)
            strata.append({"category": category, "method": setting, "visible_lights": title, "views": int(sel.sum()),
                           "positive_best_views": int(active.sum()), "mean_fused_contrast": mean(gap[sel]),
                           "mean_best_light_contrast": mean(maximum[sel]),
                           "median_fused_to_best": float(np.median(gap[active] / maximum[active])) if active.any() else None,
                           "fused_nonpositive_given_positive_best": mean(gap[active] <= 0)})
        for title, sel in (("small", (area_pct > 0) & (area_pct <= .1)),
                           ("medium", (area_pct > .1) & (area_pct <= 1)), ("large", area_pct > 1)):
            cases.append({"category": category, "method": setting, "area": title, "views": int(sel.sum()),
                          "native_nonpositive": None, "grid_nonpositive": mean(gap[sel] <= 0),
                          "normal_background": mean(bg[normal]), "affected_background": mean(bg[sel]),
                          "mixed_patches_fraction": mean(((coarse[sel] > 0) & (coarse[sel] < 1)).sum(axis=(1, 2))
                                                         / (coarse[sel] > 0).sum(axis=(1, 2)))})
    for method, label in METHODS.items():
        record = registered[category, label]
        gaps.append({"category": category, "method": label, **{m: record[m] for m in ("O-AUROC", "I-AUROC", "AUPRO")}})
        if record["status"] != "PASS":
            audit["official"][label] = {"status": record["identity"]}
            continue
        path = location / method / category
        proof = read_json(path / "predictions.json")
        authority = hashes[category, method]
        status = read_json(path / "status.json")
        check(status["status"] == "PASS" and status["evaluation_checkpoint_sha256"] == authority["checkpoint"],
              "official frozen checkpoint binding differs")
        check(all(proof["raw"][name] == read_json(mask_location / "predictions.json")["raw"][name]
                  for name in ("obj_names.npy", "cls_names.npy", "illumination_list.npy", "view_list.npy",
                               "imgs_masks.npy", "object_anomalys.npy", "image_anomalys.npy")),
              "cross-model identity, raw masks or visibility labels differ")
        idx, score, meta, _ = grouped_arrays(path, keys)
        for name in ("anomaly_scores", "image_anomalys", "obj_names", "cls_names", "view_list", "illumination_list",
                     "object_anomalys"):
            verified_array(path / "raw" / f"{name}.npy", proof["raw"][f"{name}.npy"])
        stats, maps, ordinal, view_scores = baseline_fused(path, (score, meta), keys, idx, fused_visible, mask, proof)
        check(all(abs(v - float(record[k])) < 1e-5 for v, k in zip(stats, ("O-AUROC", "I-AUROC"))),
              "official O/I does not reproduce")
        gap = np.full(len(keys), np.nan)
        pool = gap.copy()
        bg = gap.copy()
        for r, source in enumerate(ordinal):
            pixels = maps[source]
            gap[r], bg[r] = contrast(pixels, mask[r])
            pool[r], _ = contrast(pixel_pool(pixels), coarse[r])
        for r, key in enumerate(keys):
            floor = np.quantile(view_scores[(normal_per_view == key[3]) & normal], .95)
            detailed.append({"category": category, "object": key[1], "object_anomaly": key[2],
                             "view": key[3], "method": label, "score": view_scores[r], "mask_label": int(fused_visible[r]),
                             "visible_lights": visible_lights[r], "area_pct": area_pct[r], "fg_minus_bg": gap[r],
                             "background_mean": bg[r], "normal_view_q95": floor,
                             "over_normal_view_q95": int(view_scores[r] > floor)})
        for title, sel in (("small", (area_pct > 0) & (area_pct <= .1)),
                           ("medium", (area_pct > .1) & (area_pct <= 1)), ("large", area_pct > 1)):
            cases.append({"category": category, "method": label, "area": title, "views": int(sel.sum()),
                          "native_nonpositive": mean(gap[sel] <= 0), "grid_nonpositive": mean(pool[sel] <= 0),
                          "normal_background": mean(bg[normal]), "affected_background": mean(bg[sel]),
                          "mixed_patches_fraction": None})
        audit["official"][label] = {"status": "PASS", "checkpoint_sha256": authority["checkpoint"], "object_auroc": stats[0],
                                    "view_auroc": stats[1], "predictions_receipt_sha256": digest(path / "predictions.json")}
    positive = strengths["B2"][fused_visible] > 0
    predicted = strengths["B3"][fused_visible] > 0
    correlation = spearmanr(strengths["B2"][fused_visible], strengths["B3"][fused_visible]).statistic
    pairing = {"category": category, "views": int(fused_visible.sum()), "spearman_view_contrast": float(correlation),
               "both_positive": mean(positive & predicted), "only_b2": mean(positive & ~predicted),
               "only_b3": mean(~positive & predicted), "both_nonpositive": mean(~positive & ~predicted)}
    failure = []
    b4, _ = contrast(values["B4"], coarse[:, None])
    for title, select in (("mean_attenuation", fused_visible & (np.nan_to_num(b4, nan=0).max(axis=1) > 0)
                           & (strengths["B4"] <= 0)), ("joint_failure", fused_visible
                           & (strengths["B2"] <= 0) & (strengths["B3"] <= 0))):
        choices = np.flatnonzero(select)
        if len(choices):
            r = choices[0]
            failure.append({"category": category, "case": title, "object": keys[r][1], "object_anomaly": keys[r][2],
                            "view": keys[r][3], "visible_lights": visible_lights[r], "area_pct": area_pct[r],
                            "B2_contrast": strengths["B2"][r], "B3_contrast": strengths["B3"][r],
                            "B4_contrast": strengths["B4"][r], "B4_best_light_contrast": float(b4[r].max())})
    return {"audit": audit, "gaps": gaps, "lights": lights, "dilution": strata, "resolution": cases,
            "pairing": [pairing], "views": detailed, "failures": failure}


def mean(values):
    return float(np.mean(values)) if len(values) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "ablation", "frozen", "official", "task002", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument("--category", choices=CATEGORIES, action="append")
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO), "analysis must write outside the repository")
    check(digest(args.manifest) == MANIFEST and digest(args.frozen / "freeze.json") == FREEZE, "local assets differ")
    manifest = read_json(args.manifest)
    official = {(r["category"], r["method"]): r for r in read_csv(TABLES / "local-results.csv") if r["method"] in METHODS.values()}
    ablations = {(r["category"], r["setting"]): r for r in read_csv(TABLES / "ablation.csv") if r["seed"] == "42"}
    published = read_json(REPO / "results/comprehensive_evaluation/evidence/official-verification.json")["groups"]
    hashes = {(v["category"], v["model"]): {"checkpoint": v["checkpoint_sha256"]} for v in published.values()}
    history = read_json(REPO / "results/baselines/metrics/run-index.json")["runs"]
    hashes.update({(v["class"], v["model"]): {"checkpoint": v["evaluation"]["evaluation_checkpoint_sha256"]}
                   for v in history if v["training_provenance"] == "CLEAN_CONTINUOUS"})
    for category in (args.category or CATEGORIES):
        started = perf_counter()
        out = args.output / category
        out.mkdir(parents=True, exist_ok=False)
        result = summarize_category(category, manifest, args, official, ablations, hashes)
        audit = result.pop("audit")
        for name, rows in result.items():
            if rows:
                csv_write(out / (name + ".csv"), rows)
        write_json(out / "audit.json", {"status": "PASS", "category": category, "protocol_sha256": digest(PROTOCOL),
                                        "manifest_sha256": MANIFEST, "elapsed_seconds": perf_counter() - started, **audit})
        print(category, "PASS", flush=True)


if __name__ == "__main__":
    main()
