"""Offline path and light-fusion experiment registered for Issue 15."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from tools.attribution.analyze import csv_write, read_csv
from tools.attribution.looped import (
    BACKBONE,
    CASES as OLD_CASES,
    CONFIG as OLD_CONFIG,
    block_path,
    feature,
    perturb,
    registered_cases,
    smoke,
    state_digest,
    update,
)
from tools.attribution.looped_experiment import observation, spatial
from tools.attribution.looped_summary import group_objects
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_refinement.model import MultiLayerBackbone
from vicad_syn.data.cache import Images
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, pinned_upstream, read_json, write_json

ROOT = REPO / "results/path_fusion"
CONFIG = ROOT / "frozen.json"
CASES = ROOT / "cases.json"
ORIGINAL = REPO / "results/looped_backbone"
LEGACY = {"A0": "P3", "A4": "P8", "nonrecursive": "P7"}
DIRECTIONS = {
    "old48": ("b4", "b8"),
    "old812": ("b8", "b12"),
    "old412": ("b4", "b12"),
    "skip_delta": ("b4", "skip12"),
    "cycle": ("b8", "loop8"),
}
AGGS = ("mean", "top2", "max")
NORMAL = {"clean", "gain", "gain1", "gain4", "local", "donor"}


def packet(encoder, images, branches, alpha):
    wanted = set(branches)
    static = wanted - DIRECTIONS.keys()
    for name in wanted & DIRECTIONS.keys():
        static.update(DIRECTIONS[name])
    tok = encoder.prepare_tokens_with_masks(images)
    check(
        tok.shape[1:] == (261, 768) and encoder.num_register_tokens == 4, "token layout"
    )
    blocks = encoder.blocks
    h4 = block_path(blocks[:4], tok)
    read = {"b4": h4}
    if static - {"b4", "skip12"}:
        h8 = block_path(blocks[4:8], h4)
        read["b8"] = h8
        if "b12" in static:
            read["b12"] = block_path(blocks[8:], h8)
        if {"loop8", "loop12"} & static:
            damped = update(blocks[4:8], h8, alpha)
            read["loop8"] = damped
            if "loop12" in static:
                read["loop12"] = block_path(blocks[8:], damped)
    if "skip12" in static:
        read["skip12"] = block_path(blocks[8:], h4)
    phi = {name: feature(encoder, read[name]) for name in static}
    for name in wanted & DIRECTIONS.keys():
        first, last = DIRECTIONS[name]
        phi[name] = phi[last] - phi[first]
    result = torch.stack([phi[name] for name in branches]).half()
    check(bool(torch.isfinite(result).all()), "nonfinite backbone readout")
    return result


def reference(total, names):
    result = total.clone()
    for i, name in enumerate(names):
        if name not in DIRECTIONS:
            result[i] = F.normalize(result[i], dim=-1)
    return result


def fit_reference(items, names):
    total = torch.stack([x.sum(0, dtype=torch.float32) for x in items.split(3)]).sum(0)
    maxima = []
    for x in items:
        ref = reference((total - x.float()) / (len(items) - 1), names)
        maxima.append((x.float() - ref).square().sum(-1).mean(-2).amax(-1))
    peaks = torch.stack(maxima).cpu().numpy().astype(np.float64)
    loc = np.median(peaks, axis=0)
    scale = np.median(np.abs(peaks - loc), axis=0).clip(1e-8)
    return reference(total / len(items), names), dict(
        zip(names, zip(loc, scale), strict=True)
    )


def fuse(values):
    return torch.stack(
        (values.mean(-2), values.topk(2, dim=-2).values.mean(-2), values.amax(-2)),
        dim=-2,
    )


def score(x, ref, stats, names, methods):
    raw = (x.float() - ref).square().sum(-1)
    by_name = {
        name: (value - loc) / spread
        for name, value in zip(names, raw, strict=True)
        for loc, spread in (stats[name],)
    }
    lights = {
        method: sum(by_name[k] for k in keys) / len(keys)
        for method, keys in methods.items()
    }
    check(
        bool(torch.isfinite(torch.stack(tuple(lights.values()))).all()),
        "nonfinite scores",
    )
    values = (
        torch.stack([fuse(scores) for scores in lights.values()])
        .cpu()
        .numpy()
        .reshape(-1, 256)
    )
    keys = [method + "/" + agg for method in methods for agg in AGGS]
    return dict(zip(keys, values, strict=True)), dict(
        zip(methods, torch.stack(tuple(lights.values())).cpu().numpy(), strict=True)
    )


def roi_slices(case, width):
    y, x = case["wide_origin"]
    if width == 2:
        y, x = y + 1, x + 1
    return (slice(y * 14, (y + width) * 14), slice(x * 14, (x + width) * 14)), [
        i * 16 + j for i in range(y, y + width) for j in range(x, x + width)
    ]


def transform(images, case, spec, donor=None):
    mode, count, width, strength = spec
    if mode in ("texture", "gain"):
        return perturb(images, case, (count, width, strength))
    lights = case["lights"][:count]
    selected = images[lights].clone()
    (ys, xs), roi = roi_slices(case, width)
    crop = selected[:, :, ys, xs]
    if mode == "smooth":
        crop.lerp_(
            F.avg_pool2d(F.pad(crop, (1, 1, 1, 1), mode="replicate"), 3, stride=1),
            strength,
        )
    elif mode == "local":
        crop.add_(strength)
    elif mode == "donor":
        crop.copy_(donor[:, :, ys, xs])
    else:
        raise ValueError(mode)
    return lights, roi, selected


def foreground_proxy(images, case, width):
    if not width:
        return None
    (ys, xs), _ = roi_slices(case, width)
    border = torch.cat(
        (
            images[:, :, :14].flatten(2),
            images[:, :, -14:].flatten(2),
            images[:, :, 14:-14, :14].flatten(2),
            images[:, :, 14:-14, -14:].flatten(2),
        ),
        dim=2,
    )
    return float((images[:, :, ys, xs].mean((-2, -1)) - border.mean(-1)).abs().mean())


def deployment(encoder, images, ref, stats, names, config):
    count = []
    hooks = [
        block.register_forward_hook(lambda *_: count.append(1))
        for block in encoder.blocks
    ]
    result = []
    try:
        for name, channels in [*config["methods"].items(), ("shared", names)]:
            subs = list(dict.fromkeys(channels))
            ids = [names.index(ch) for ch in subs]
            if images.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            count.clear()
            x = packet(encoder, images, subs, config["alpha"])
            methods = config["methods"] if name == "shared" else {name: channels}
            score(x, ref[ids], stats, subs, methods)
            elapsed = perf_counter() - start
            expected = 24 if name == "shared" else config["blocks"][name]
            check(
                len(count) == expected,
                f"unexpected block count for {name}: {len(count)}",
            )
            result.append(
                {
                    "candidate": name,
                    "block_calls": expected,
                    "images": len(images),
                    "seconds": elapsed,
                }
            )
    finally:
        for hook in hooks:
            hook.remove()
    return result


def observations(
    scored,
    lamp_scores,
    base,
    base_lamps,
    cat,
    obj,
    view,
    part,
    scene,
    roi,
    lights,
    energy,
    proxy,
):
    rows = observation(
        scored,
        cat,
        obj,
        view,
        part,
        scene,
        roi if scene not in NORMAL else [],
        energy,
        base,
        lights,
    )
    clean = sorted(set(range(10)) - set(lights))
    patch_region = roi or list(range(256))
    near, far = spatial(roi)
    for row in rows:
        method, agg = row.pop("method").split("/")
        delta = (lamp_scores[method] - base_lamps[method])[:, patch_region]
        if roi:
            row["roi_gain"] = float(
                (scored[method + "/" + agg] - base[method + "/" + agg])[roi].mean()
            )
            row["near_gain"] = float(
                (scored[method + "/" + agg] - base[method + "/" + agg])[near].mean()
            )
            row["far_gain"] = float(
                (scored[method + "/" + agg] - base[method + "/" + agg])[far].mean()
            )
        row.update(
            method=method,
            light_agg=agg,
            roi_patches=len(roi),
            roi_proxy=proxy,
            affected_lamp_gain=float(delta[lights].mean()) if lights else None,
            other_lamp_gain=float(delta[clean].mean()) if clean else None,
        )
    return rows


def replay(rows, category, config):
    old = read_csv(ORIGINAL / "objects" / (category + ".csv"))
    actual = group_objects(
        [
            {key: value if value is not None else "" for key, value in row.items()}
            for row in rows
            if row["method"] in LEGACY.values() and row["light_agg"] == "mean"
        ]
    )
    maxima = dict.fromkeys(
        ("ap", "recall", "peak_max", "peak_mean", "top5_max", "top5_mean"), 0.0
    )
    count = 0
    for row in old:
        if row["method"] not in LEGACY:
            continue
        got = actual[
            category,
            LEGACY[row["method"]],
            "development",
            row["scenario"],
            row["object"],
        ]
        for metric in maxima:
            if row[metric] != "":
                maxima[metric] = max(
                    maxima[metric], abs(float(row[metric]) - got[metric])
                )
        count += 1
    check(count > 0, "empty replay")
    return {
        "rows": count,
        "max_errors": maxima,
        "passed": all(
            err
            <= config[
                "ap_tolerance" if metric in ("ap", "recall") else "score_tolerance"
            ]
            for metric, err in maxima.items()
        ),
    }


def category_run(
    args, manifest, config, encoder, device, category, registered, scenarios, old
):
    start = perf_counter()
    root = (
        args.initial
        if category in ("Car", "Cube", "Doll", "Ring")
        else (args.bird if category == "Bird" else args.holdout)
    )
    cohort = {
        (g.identity, g.view): g.paths
        for g in groups(manifest["train"][category], category)
    }
    fold = registered["split"]
    methods = config["methods"]
    names = list(dict.fromkeys(k for members in methods.values() for k in members))
    rows, hashes, costs = [], {}, []
    for view in read_json(OLD_CONFIG)["views"] if old else config["views"]:
        fit = []
        for part in ("fit", "calibration", "development"):
            for obj in fold[part]:
                paths = cohort[obj, view]
                images = torch.stack(list(Images(root, paths))).to(device)
                hashes.update({p: digest(root / p) for p in paths})
                clean = packet(encoder, images, names, config["alpha"])
                if part == "fit":
                    fit.append(clean)
                    if len(fit) == len(fold["fit"]):
                        ref, stats = fit_reference(torch.stack(fit), names)
                        fit.clear()
                    continue
                base, base_lamps = score(clean, ref, stats, names, methods)
                rows.extend(
                    observations(
                        base,
                        base_lamps,
                        base,
                        base_lamps,
                        category,
                        obj,
                        view,
                        part,
                        "clean",
                        [],
                        [],
                        0.0,
                        None,
                    )
                )
                if part != "development":
                    continue
                if not costs and not old:
                    costs = deployment(encoder, images, ref, stats, names, config)
                case = registered["cases"][obj][view]
                for scene, spec in scenarios.items():
                    donor = None
                    if spec[0] == "donor":
                        donor_obj = fold["fit"][case["seed"] % len(fold["fit"])]
                        paths = cohort[donor_obj, view]
                        donor = torch.stack(
                            list(
                                Images(
                                    root,
                                    [
                                        paths[light]
                                        for light in case["lights"][: spec[1]]
                                    ],
                                )
                            )
                        ).to(device)
                    lights, roi, changed = transform(images, case, spec, donor)
                    modified = clean.clone()
                    modified[:, lights] = packet(
                        encoder, changed, names, config["alpha"]
                    )
                    maps, lamps = score(modified, ref, stats, names, methods)
                    rows.extend(
                        observations(
                            maps,
                            lamps,
                            base,
                            base_lamps,
                            category,
                            obj,
                            view,
                            part,
                            scene,
                            roi,
                            lights,
                            float((changed - images[lights]).square().sum()),
                            foreground_proxy(images, case, spec[2]),
                        )
                    )
        print(category, view, "old" if old else "new", "complete", flush=True)
    label = "replay" if old else "new"
    folder = args.output / label / category
    folder.mkdir(parents=True, exist_ok=False)
    csv_write(folder / "scores.csv", rows)
    write_json(folder / "input-hashes.json", hashes)
    before = replay(rows, category, config) if old else None
    write_json(
        folder / "receipt.json",
        {
            "elapsed_seconds": perf_counter() - start,
            "costs": costs,
            "replay": before,
            "image_files": len(hashes),
            "rows": len(rows),
            "objects": {p: len(v) for p, v in fold.items()},
            **{
                p + "_sha256": digest(folder / p)
                for p in ("scores.csv", "input-hashes.json")
            },
        },
    )
    check(not old or before["passed"], f"{category} legacy replay failed: {before}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "weight",
        "upstream",
        "frozen",
        "output",
    ):
        parser.add_argument(
            "--" + key,
            type=lambda p: Path(p).resolve(),
            required=key in ("manifest", "output"),
        )
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument(
        "--replay-first",
        help="Recheck one legacy category first; still require all categories before new metrics",
    )
    args = parser.parse_args()
    enable_offline()
    check(digest(args.manifest) == MANIFEST, "dataset manifest differs")
    config, manifest = read_json(CONFIG), read_json(args.manifest)
    cases = registered_cases(manifest, config)
    if args.freeze:
        check(not args.output.exists(), "refusing to replace case ledger")
        write_json(args.output, cases)
        return
    check(cases == read_json(CASES), "new case ledger differs")
    old_config = read_json(OLD_CONFIG)
    old_cases = read_json(OLD_CASES)
    check(
        old_cases == registered_cases(manifest, old_config), "old case ledger differs"
    )
    check(not args.output.is_relative_to(REPO), "external output required")
    args.output.mkdir(parents=True, exist_ok=False)
    base = read_json(BACKBONE)
    check(digest(args.weight) == base["backbone_sha256"], "backbone SHA differs")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_free = torch.cuda.mem_get_info()[0] if device.type == "cuda" else 0
    disk_free = shutil.disk_usage(args.output).free
    check(
        gpu_free >= 3 * 1024**3 and disk_free >= 10 * 1024**3,
        "insufficient GPU/storage",
    )
    started = perf_counter()
    with (
        pinned_upstream(args.upstream, base["upstream_revision"]),
        torch.inference_mode(),
    ):
        model = MultiLayerBackbone(args.weight, base, (4, 8, 12)).to(device)
        check(
            not model.training and all(not p.requires_grad for p in model.parameters()),
            "not frozen",
        )
        sha = state_digest(model)
        result = smoke(model, args, old_config, manifest, device)
        write_json(args.output / "smoke.json", result)
        for old, ledger, scenarios in (
            (
                True,
                old_cases,
                {
                    k: ("texture" if v[1] else "gain", *v)
                    for k, v in old_config["scenarios"].items()
                },
            ),
            (False, cases, config["new_scenarios"]),
        ):
            order = list(ledger)
            if old and args.replay_first:
                order.remove(args.replay_first)
                order.insert(0, args.replay_first)
            for category in order:
                registered = ledger[category]
                category_run(
                    args,
                    manifest,
                    config,
                    model.encoder,
                    device,
                    category,
                    registered,
                    scenarios,
                    old,
                )
        check(
            state_digest(model) == sha
            and digest(args.weight) == base["backbone_sha256"],
            "weight changed",
        )
    write_json(
        args.output / "receipt.json",
        {
            "config_sha256": digest(CONFIG),
            "cases_sha256": digest(CASES),
            "manifest_sha256": MANIFEST,
            "upstream_revision": base["upstream_revision"],
            "data_revision": base["data_revision"],
            "weight_sha256": base["backbone_sha256"],
            "state_sha256_before_after": sha,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "free_cuda_bytes_start": gpu_free,
            "free_disk_bytes_start": disk_free,
            "elapsed_seconds": perf_counter() - started,
            "experimental_download_bytes": 0,
            "training_runs": 0,
            "official_evaluation_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
