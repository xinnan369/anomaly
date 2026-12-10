"""Compare existing seed-42 scores only after exact common-mask verification."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tools.attribution.p2_evaluate import binary_auc, mask_sequence, point_ap, table
from tools.attribution.p2_metrics import integrate_histograms, region_histograms
from tools.attribution.p2_run import P0, registered
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, roots, scope_for
from vicad_syn.experiment import check, digest, read_json, write_json

INITIAL = {"Car", "Cube", "Doll", "Ring"}


def verified_array(folder, name, files):
    file = folder / (name + ".npy")
    meta = files[file.name]
    check(
        file.stat().st_size == meta["bytes"] and digest(file) == meta["sha256"],
        "historical bytes differ",
    )
    return np.load(file, mmap_mode="r", allow_pickle=False)


def reference(folder, files, masks, names, obj_labels, category):
    def load(key):
        return verified_array(folder, key, files)

    shown = load("view_instance_names")
    check(
        np.all(load("view_instance_cls_names") == category)
        and len(set(shown)) == len(shown)
        and set(shown) == set(names),
        "historical view identity differs",
    )
    location = {name: i for i, name in enumerate(shown)}
    order = [location[name] for name in names]
    masks_previous = load("view_instance_masks")[order].reshape(masks.shape)
    check(np.array_equal(masks_previous, masks), "historical mask pixels differ")
    maps = load("view_instance_anomaly_maps")[order].reshape(masks.shape)
    obj_names = load("object_instance_names")
    objects = [name.rsplit("_", 1)[0] for name in names[::12]]
    lookup = {name: i for i, name in enumerate(obj_names)}
    idx = [lookup[name] for name in objects]
    check(
        set(objects) == set(obj_names)
        and np.all(load("object_instance_cls_names") == category)
        and np.array_equal(load("object_instance_anomalys")[idx], obj_labels),
        "historical object labels differ",
    )
    official_view = load("view_instance_anomaly_scores")[order]
    official_object = load("object_instance_anomaly_scores")[idx]
    targets = masks.any(axis=(-2, -1))
    maps_max = maps.max(axis=(-2, -1))
    ap, _, _ = point_ap(maps, masks, None, {}, False)
    p, n, pro = region_histograms(maps, masks, "cuda")
    return {
        "Pixel_AP": ap,
        "AUPRO_030": pro,
        "AUPRO_005": float(integrate_histograms(p.sum(0), n.sum(0), 0.05)),
        "I_AUROC_archived_score": binary_auc(targets, official_view),
        "O_AUROC_archived_score": binary_auc(obj_labels, official_object),
        "I_AUROC_adapted_score": binary_auc(targets, maps_max),
        "O_AUROC_adapted_score": binary_auc(obj_labels, maps_max.mean(1)),
        "normal_threshold": "not_comparable",
    }


def binding(category, model, args):
    if model in ("INP-Former", "Dinomaly", "Dinomaly-stabilized"):
        if category == "Doll" and model == "Dinomaly":
            return None, None, None, "OFFICIAL_FAILED"
        if model == "Dinomaly-stabilized" and category != "Doll":
            return None, None, None, "NOT_APPLICABLE"
        if model == "Dinomaly-stabilized":
            root = args.stabilized
        else:
            folder = "inpformer" if model == "INP-Former" else "dinomaly"
            root = (
                (args.task002 if category in INITIAL else args.task005)
                / folder
                / category
            )
        evidence = root / "predictions.json"
        config = read_json(root / "config.json")
        check(config["seed"] == 42, "historical seed differs")
        return (
            root / "fused",
            read_json(evidence)["fused"],
            evidence,
            "NUMERICALLY_STABILIZED"
            if model.endswith("-stabilized")
            else "OFFICIAL_CLEAN",
        )
    setting = model.removeprefix("TASK005_")
    root = args.ablation / category / "seed-42"
    proof = root / "ablation.json"
    ablation = read_json(proof)
    check(ablation["seed"] == 42, "historical ablation seed differs")
    if setting == "B6":
        root = args.frozen / scope_for(category) / category / "seed-42"
        proof = root / "evaluation.json"
        return (
            root / "selected",
            read_json(proof)["scores"]["selected"]["fused_and_patch_inputs"],
            proof,
            "HISTORICAL_TRAINED",
        )
    return (
        root / setting,
        ablation["settings"][setting]["fused_and_patch_inputs"],
        proof,
        "HISTORICAL_TRAINED",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "task002",
        "task005",
        "ablation",
        "frozen",
        "stabilized",
        "output",
        "runs",
    ):
        cli.add_argument("--" + key, type=Path, required=True)
    a = cli.parse_args()
    enable_offline()
    torch.set_num_threads(4)
    check(
        (a.runs / "test-receipt.json").is_file() and digest(a.manifest) == MANIFEST,
        "main test bank not frozen",
    )
    cohorts = registered(read_json(a.manifest), read_json(P0 / "frozen.json"))
    a.output.mkdir(parents=True, exist_ok=True)
    bounds = (
        "TASK005_B2",
        "TASK005_B4",
        "TASK005_B6",
        "INP-Former",
        "Dinomaly",
        "Dinomaly-stabilized",
    )
    for cat, (_, records, _) in cohorts.items():
        output = a.output / (cat + ".csv")
        if output.exists():
            continue
        objects = read_json(a.runs / "test" / cat / "ordering.json")["objects"]
        masks, labels, _, names = mask_sequence(
            records, roots(cat, a.initial, a.bird, a.holdout), objects
        )
        rows = []
        for method in bounds:
            row = {"category": cat, "reference": method, "seed": 42}
            try:
                root, fields, proof, identity = binding(cat, method, a)
                row.update(identity=identity)
                if root is not None:
                    row.update(reference(root, fields, masks, names, labels, cat))
                    row.update(receipt_sha256=digest(proof), common_mask=True)
            except (KeyError, OSError, ValueError) as error:
                row.update(
                    identity="BLOCKED", reason=type(error).__name__ + ": " + str(error)
                )
            rows.append(row)
        table(output, rows)
        print(
            cat,
            "historical reference status",
            [(x["reference"], x["identity"]) for x in rows],
            flush=True,
        )
    write_json(
        a.output / "receipt.json",
        {"artifacts": {p.name: digest(p) for p in a.output.glob("*.csv")}},
    )


if __name__ == "__main__":
    main()
