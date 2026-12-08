"""Normal-object looped backbone experiment and paired RGB scenarios."""

from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from tools.attribution.analyze import csv_write
from tools.attribution.looped import (
    CASES,
    forward,
    perturb,
    registered_cases,
    stability,
)
from tools.attribution.lri import locate
from vicad_syn.data.cache import Images
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json, write_json

JOINT = {
    "A0": ("b8", "b12"),
    "A1": ("loop8", "loop12"),
    "A4": ("loop12", "b12", "cycle"),
    "matched_old": ("loop12", "b12", "old812"),
    "no_dynamic": ("loop12", "b12"),
    "loop_old": ("loop12", "old812"),
    "A0_old": ("b8", "b12", "old812"),
    "A0_cycle": ("b8", "b12", "cycle"),
    "b12_old": ("b12", "old812"),
    "b12_cycle": ("b12", "cycle"),
    "nonrecursive": ("b12", "skip12", "skip_delta"),
    "direct": ("direct8", "direct12"),
    "direct_joint": ("direct12", "b12", "direct_delta"),
    "A4_scaled": ("loop12", "b12", "cycle_scaled"),
}
STATIC = {"b8", "b12", "loop8", "loop12", "direct8", "direct12", "skip12"}


def reference(values, names):
    rows = values.clone()
    for i, name in enumerate(names):
        if name in STATIC:
            rows[i] = normalize(rows[i], dim=-1)
    return rows


def distances(features, ref, names, alpha):
    raw = (features.float() - ref).square().sum(-1)
    result = {key: value for key, value in zip(names, raw, strict=True)}
    result["cycle_scaled"] = result["cycle"] / alpha**2
    return result


def fit_reference(examples, names, alpha):
    total = torch.stack(
        [piece.sum(dim=0, dtype=torch.float32) for piece in examples.split(3)]
    ).sum(0)
    n = len(examples)
    maxima = []
    for x in examples:
        model = reference((total - x.float()) / (n - 1), names)
        raw = distances(x, model, names, alpha)
        maxima.append([float(a.mean(0).amax()) for a in raw.values()])
    values = np.array(maxima)
    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0).clip(1e-8)
    return reference(total / n, names), dict(zip(raw, zip(center, mad), strict=True))


def score(x, ref, scales, names, alpha):
    raw = distances(x, ref, names, alpha)
    result = {name: value.mean(0) for name, value in raw.items()}
    channels = {
        name: (value - loc) / spread
        for name, value in raw.items()
        for loc, spread in (scales[name],)
    }
    for key, members in JOINT.items():
        values = sum(channels[name] for name in members) / len(members)
        result[key] = values.mean(0)
        if key == "A4":
            result["A4_max"] = values.amax(0)
            result["A4_top2"] = values.topk(2, dim=0).values.mean(0)
    return {k: v.cpu().numpy() for k, v in result.items()}


def spatial(mask):
    active = set(mask)
    ring = {
        16 * a + b
        for x in active
        for a in range(max(0, x // 16 - 1), min(16, x // 16 + 2))
        for b in range(max(0, x % 16 - 1), min(16, x % 16 + 2))
    } - active
    return sorted(ring), sorted(set(range(256)) - active - ring)


def observation(
    scored, category, obj, view, split, scenario, roi, energy, original, lights
):
    near, far = spatial(roi)
    result = []
    for label, values in scored.items():
        ap, recall = locate(values, roi, 0.01) if roi else (None, None)
        diff = values - original[label]
        result.append(
            {
                "category": category,
                "object": obj,
                "view": view,
                "split": split,
                "scenario": scenario,
                "method": label,
                "roi_patches": len(roi),
                "lights": "|".join(str(x + 1) for x in lights),
                "rgb_energy": energy,
                "ap": ap,
                "recall": recall,
                "peak": float(values.max()),
                "top5": float(np.partition(values, -5)[-5:].mean()),
                "roi_gain": float(diff[roi].mean()) if roi else None,
                "near_gain": float(diff[near].mean()) if near else None,
                "far_gain": float(diff[far].mean()),
                "peak_gain": float(values.max() - original[label].max()),
            }
        )
    return result


def encode(model, rgb, config):
    outputs = []
    for batch in rgb.split(config["batch"]):
        names, snapshot, diagnostics = forward(model.encoder, batch, config["alpha"])
        outputs.append(snapshot)
    return names, torch.cat(outputs, dim=1), diagnostics


def category_run(args, manifest, config, model, device, views, category, registered):
    started = perf_counter()
    root = (
        args.initial
        if category in ("Car", "Cube", "Doll", "Ring")
        else args.bird
        if category == "Bird"
        else args.holdout
    )
    train = groups(manifest["train"][category], category)
    cohort = {(g.identity, g.view): g for g in train}
    fold = registered["split"]
    logs, diagnostics, input_hashes = [], [], {}
    sensitivity = None
    for view in views:
        fit = []
        for part, ids in fold.items():
            for obj in ids:
                g = cohort[obj, view]
                images = torch.stack(list(Images(root, g.paths))).to(device)
                input_hashes.update({path: digest(root / path) for path in g.paths})
                names, packed, diag = encode(model, images, config)
                diagnostics.append(
                    {
                        "category": category,
                        "view": view,
                        "split": part,
                        "object": obj,
                        **diag,
                    }
                )
                if part == "fit":
                    fit.append(packed)
                    if len(fit) == len(ids):
                        ref, scales = fit_reference(
                            torch.stack(fit), names, config["alpha"]
                        )
                        del fit
                    continue
                original = score(packed, ref, scales, names, config["alpha"])
                logs.extend(
                    observation(
                        original,
                        category,
                        obj,
                        view,
                        part,
                        "clean",
                        [],
                        0.0,
                        original,
                        [],
                    )
                )
                if part != "development":
                    continue
                if sensitivity is None:
                    sensitivity = stability(model.encoder, images)
                case = registered["cases"][obj][view]
                for scenario, spec in config["scenarios"].items():
                    lights, roi, altered = perturb(images, case, spec)
                    _, packet, _ = encode(model, altered, config)
                    merged = packed.clone()
                    merged[:, lights] = packet
                    new = score(merged, ref, scales, names, config["alpha"])
                    energy = float((altered - images[lights]).square().sum())
                    logs.extend(
                        observation(
                            new,
                            category,
                            obj,
                            view,
                            part,
                            scenario,
                            roi,
                            energy,
                            original,
                            lights,
                        )
                    )
        print(category, view, "complete", flush=True)
    folder = args.output / category
    folder.mkdir(exist_ok=False)
    csv_write(folder / "scores.csv", logs)
    csv_write(folder / "trajectory.csv", diagnostics)
    write_json(folder / "image-hashes.json", input_hashes)
    write_json(
        folder / "receipt.json",
        {
            "elapsed_seconds": perf_counter() - started,
            "sensitivity": sensitivity,
            "normal_objects": {k: len(v) for k, v in fold.items()},
            "view_count": len(views),
            "image_files": len(input_hashes),
            **{
                key + "_sha256": digest(folder / key)
                for key in ("scores.csv", "trajectory.csv", "image-hashes.json")
            },
        },
    )


def experiment(args, manifest, config, model, device, views):
    ledger = read_json(CASES)
    check(ledger == registered_cases(manifest, config), "frozen cases changed")
    for category, row in ledger.items():
        category_run(args, manifest, config, model, device, views, category, row)
