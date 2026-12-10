"""Preflight, fit and single frozen RGB scoring for TASK-007A3 P2."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from tools.attribution.looped import BACKBONE, CONFIG as A1_CONFIG, smoke, state_digest
from tools.attribution.path_fusion import fit_reference, packet, score, transform
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO, roots
from vicad_refinement.model import MultiLayerBackbone
from vicad_syn.data.cache import Images
from vicad_syn.data.manifest import VIEWS, groups
from vicad_syn.experiment import check, digest, pinned_upstream, read_json, write_json

P0 = REPO / "results/generalization_audit"
REGISTRY = REPO / "results/real_defect_evaluation/frozen.json"
FOLDS = REPO / "results/mechanism_audit/frozen-splits.json"
PHASES = ("preflight", "fit", "test")


def text_sha(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def registered(manifest, p1):
    expected = {
        (r["category"], r["object_sha256"]): r["official_group"]
        for r in read_csv(P0 / "object-history.csv")
    }
    folds = read_json(FOLDS)["folds"]
    observed = {}
    categories = {}
    for category in p1["examples"]["categories"]:
        training = groups(manifest["train"][category], category)
        testing = groups(manifest["test"][category], category)
        train_ids = {g.identity for g in training}
        test_ids = {g.identity for g in testing}
        fold = folds[category]
        assigned = [key for cohort in fold.values() for key in cohort]
        check(
            len(set(assigned)) == len(assigned)
            and set(assigned) == train_ids
            and train_ids.isdisjoint(test_ids),
            "normal roles or official split differs",
        )
        check(
            len(fold["fit"]) == 18
            and len(fold["calibration"]) == 6
            and all(
                not r["object_anomaly"] and not r["image_anomaly"]
                for g in training
                for r in g.records
            ),
            "invalid fit cohort",
        )
        for g in training:
            observed[category, g.identity] = "train_good"
        for g in testing:
            observed[category, g.identity] = (
                "test_ng" if g.records[0]["object_anomaly"] else "test_good"
            )
        categories[category] = (training, testing, fold)
    check(expected == observed, "P0 object ledger differs")
    check(
        Counter(observed.values())
        == {"train_good": 299, "test_good": 200, "test_ng": 499},
        "wrong cohort sizes",
    )
    return categories


def image_group(root, g):
    return torch.stack(list(Images(root, g.paths)))


def prefetch(pool, root, records, queue=4):
    iterator = iter(records)
    pending = [(g, pool.submit(image_group, root, g)) for g in islice(iterator, queue)]
    while pending:
        g, future = pending.pop(0)
        next_group = next(iterator, None)
        if next_group is not None:
            pending.append((next_group, pool.submit(image_group, root, next_group)))
        yield g, future.result()


def resize(patch):
    old = patch.shape[:-1]
    value = F.interpolate(
        patch.reshape(-1, 1, 16, 16),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )
    return value.reshape(*old, 224, 224)


def fuse_cache(lights):
    from tools.attribution.path_fusion import fuse

    return fuse(lights).reshape(-1, 256)


def quantiles(cal):
    check(cal.ndim == 3 and cal.shape[1] == 12, "requires full calibration views")
    values = resize(cal).flatten(1)
    index = (99 * (values.shape[1] - 1) + 99) // 100
    return values.kthvalue(index + 1, dim=1).values, values.reshape(
        -1, 12, 224 * 224
    ).amax(2).mean(1)


def fitting(args, category, group, fold, model, names, methods, pool):
    folder = args.output / "fit" / category
    folder.mkdir(parents=True, exist_ok=False)
    root = roots(category, args.initial, args.bird, args.holdout)
    fitted = {g.identity for g in group if g.identity in fold["fit"]}
    calibrated = fold["calibration"]
    cal = {key: {} for key in calibrated}
    reference_files = {}
    for view in VIEWS:
        cache = []
        lookup = {g.identity: g for g in group if g.view == view}
        # Reuse A2 accumulation order and FP32 scalar branch standardization.
        selected = [lookup[key] for key in fold["fit"]]
        check(set(g.identity for g in selected) == fitted, "fit identity change")
        for _, images in prefetch(pool, root, selected):
            cache.append(packet(model.encoder, images.cuda(), names, 0.5))
        ref, stats = fit_reference(torch.stack(cache), names)
        del cache
        ref_path = folder / (view + ".pt")
        torch.save(
            {
                "ref": ref.cpu(),
                "stats": {k: list(map(float, v)) for k, v in stats.items()},
            },
            ref_path,
        )
        reference_files[ref_path.name] = digest(ref_path)
        for g, images in prefetch(pool, root, [lookup[key] for key in calibrated]):
            x = packet(model.encoder, images.cuda(), names, 0.5)
            values, _ = score(x, ref, stats, names, methods)
            cal[g.identity][view] = np.stack(list(values.values()))
        print(category, view, "fit/calendar", flush=True)
    keys = [method + "/" + agg for method in methods for agg in ("mean", "top2", "max")]
    thresholds = []
    for i, key in enumerate(keys):
        patches = torch.as_tensor(
            np.asarray([[cal[obj][view][i] for view in VIEWS] for obj in calibrated]),
            device="cuda",
        )
        pixel, obj = quantiles(patches)
        thresholds.append(
            {
                "method": key,
                "pixel": float(pixel.max()),
                "object": float(obj.max()),
                "individual_pixel": pixel.tolist(),
                "individual_object": obj.tolist(),
            }
        )
    write_json(
        folder / "calibration.json",
        {
            "fit_ids": fold["fit"],
            "calibration_ids": calibrated,
            "thresholds": thresholds,
            "references_sha256": reference_files,
            "completed_utc": timestamp(),
        },
    )
    return digest(folder / "calibration.json")


def scoring(args, category, testing, model, names, methods, pool, expected):
    fit = args.output / "fit" / category
    check(
        digest(fit / "calibration.json") == expected, "calibration fingerprint changed"
    )
    register = read_json(fit / "calibration.json")
    folder = args.output / "test" / category
    if folder.exists() and (folder / "receipt.json").exists():
        previous = read_json(folder / "receipt.json")
        check(
            previous["calibration_sha256"] == expected
            and all(digest(folder / n) == h for n, h in previous["artifacts"].items()),
            "completed category changed",
        )
        return digest(folder / "receipt.json")
    folder.mkdir(parents=True, exist_ok=False)
    root = roots(category, args.initial, args.bird, args.holdout)
    controls = {
        (r["object_sha256"], r["view"]): r
        for r in read_csv(P0 / "normal-control-cases.csv")
        if r["category"] == category
    }
    test_ids = sorted({g.identity for g in testing})
    order = {key: i for i, key in enumerate(test_ids)}
    views = {view: i for i, view in enumerate(VIEWS)}
    lamps = np.lib.format.open_memmap(
        folder / "lamps.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(test_ids), 12, len(methods), 10, 256),
    )
    points = []
    for view in VIEWS:
        name = view + ".pt"
        check(
            digest(fit / name) == register["references_sha256"][name],
            "frozen reference changed",
        )
        saved = torch.load(fit / name, map_location="cuda", weights_only=True)
        ref, stats = saved["ref"], saved["stats"]
        selected = [g for g in testing if g.view == view]
        for g, images in prefetch(pool, root, selected):
            images = images.cuda()
            clean = packet(model.encoder, images, names, 0.5)
            _, light = score(clean, ref, stats, names, methods)
            lamps[order[g.identity], views[view]] = np.stack(list(light.values()))
            row = controls.pop((g.identity, view), None)
            if row:
                gx = [int(x) - 1 for x in row["global_gain_lights"].split("|")]
                check(
                    gx[0] == int(row["local_gain_light"]) - 1, "control light mismatch"
                )
                case = {
                    "lights": gx + [x for x in range(10) if x not in gx],
                    "wide_origin": [int(row["roi_y"]) - 1, int(row["roi_x"]) - 1],
                }
                altered = []
                for spec in (
                    ("local", 1, 2, 0.05),
                    ("gain", 4, 0, 0.28),
                    ("texture", 10, 2, 0.65),
                ):
                    which, roi, changed = transform(images, case, spec)
                    data = clean.clone()
                    data[:, which] = packet(model.encoder, changed, names, 0.5)
                    maps, _ = score(data, ref, stats, names, methods)
                    altered.append(np.stack(list(maps.values())))
                points.append((g.identity, view, roi, np.stack(altered)))
        lamps.flush()
        print(category, view, "test", flush=True)
    check(not controls, "normal control cases are missing")
    del lamps
    np.savez(
        folder / "controls.npz",
        maps=np.stack([r[3] for r in points]),
        identity=np.asarray([r[0] for r in points]),
        view=np.asarray([r[1] for r in points]),
        roi=np.asarray([r[2] for r in points]),
    )
    write_json(
        folder / "ordering.json",
        {"objects": test_ids, "views": list(VIEWS), "methods": list(methods)},
    )
    write_json(
        folder / "receipt.json",
        {
            "calibration_sha256": expected,
            "frames": len(test_ids) * 120,
            "completed_utc": timestamp(),
            "artifacts": {
                n: digest(folder / n)
                for n in ("lamps.npy", "controls.npz", "ordering.json")
            },
        },
    )
    return digest(folder / "receipt.json")


@contextmanager
def lock(path):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(timestamp())
    try:
        yield
    finally:
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--commit", required=True, help="Windows Git worktree HEAD")
    for name in (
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
            "--" + name, type=lambda p: Path(p).resolve(), required=True
        )
    args = parser.parse_args()
    check(
        not args.output.is_relative_to(REPO),
        "experimental output must stay outside repo",
    )
    enable_offline()
    registry = read_json(REGISTRY)
    for name, value in registry["inputs_sha256"].items():
        check(text_sha(REPO / name) == value, f"registered input changed: {name}")
    check(digest(args.manifest) == MANIFEST, "unexpected release manifest")
    p1 = read_json(P0 / "frozen.json")
    check(
        digest(args.weight) == p1["frozen_feature"]["weights"], "weight hash mismatch"
    )
    categories = registered(read_json(args.manifest), p1)
    base = read_json(BACKBONE)
    paths = dict(p1["paths"])
    paths["A3_B4_SINGLE"] = paths.pop("B4")
    paths["A3_B12_SINGLE"] = paths.pop("B12")
    names = list(dict.fromkeys(key for layers in paths.values() for key in layers))
    check(
        torch.cuda.is_available()
        and torch.cuda.mem_get_info()[0] >= registry["resources"]["minimum_cuda_bytes"],
        "insufficient CUDA resources",
    )
    args.output.mkdir(exist_ok=True, parents=True)
    check(
        shutil.disk_usage(args.output).free
        >= registry["resources"]["minimum_free_disk_bytes"],
        "insufficient disk",
    )
    started = perf_counter()
    torch.set_num_threads(4)
    phase = args.phase
    out = args.output / (phase + "-receipt.json")
    check(not out.exists(), "phase completed")
    actual_commit = args.commit
    check(
        len(actual_commit) == 40
        and all(c in "0123456789abcdef" for c in actual_commit),
        "invalid checkout identifier",
    )
    binding = {
        "config_sha256": text_sha(REGISTRY),
        "weight_sha256": digest(args.weight),
        "device": torch.cuda.get_device_name(),
    }
    if phase != "preflight":
        e0 = read_json(args.output / "preflight-receipt.json")
        committed = read_json(REPO / "results/real_defect_evaluation/preflight.json")
        check(
            e0 == committed and e0["config_sha256"] == binding["config_sha256"],
            "missing committed E0 receipt",
        )
        binding["preflight_sha256"] = digest(args.output / "preflight-receipt.json")
        for file, checksum in e0["source"].items():
            check(text_sha(REPO / file) == checksum, "frozen executable changed")
    if phase == "test":
        fit = read_json(args.output / "fit-receipt.json")
        check(
            fit["config_sha256"] == binding["config_sha256"]
            and fit["preflight_sha256"] == binding["preflight_sha256"],
            "fit and test configuration disagree",
        )
        binding["fit_sha256"] = digest(args.output / "fit-receipt.json")
    result = {}
    with (
        lock(args.output / (phase + ".lock")),
        pinned_upstream(args.upstream, base["upstream_revision"]),
        torch.inference_mode(),
        ThreadPoolExecutor(registry["resources"]["prefetch_workers"]) as pool,
    ):
        model = MultiLayerBackbone(args.weight, base, (4, 8, 12)).cuda()
        check(
            not model.training and not any(p.requires_grad for p in model.parameters()),
            "encoder is trainable",
        )
        original = state_digest(model)
        if phase == "preflight":
            from tools.attribution.p2_preflight import exercise

            e0 = smoke(
                model,
                args,
                read_json(A1_CONFIG),
                read_json(args.manifest),
                torch.device("cuda"),
            )
            result = exercise(model, args, names, paths, categories, registry, pool)
            result["K1"] = e0
            result["source"] = {
                file: text_sha(REPO / file) for file in registry["executable_paths"]
            }
        elif phase == "fit":
            for category, (training, _, fold) in categories.items():
                result[category] = fitting(
                    args, category, training, fold, model, names, paths, pool
                )
        else:
            for category, (_, testing, _) in categories.items():
                result[category] = scoring(
                    args,
                    category,
                    testing,
                    model,
                    names,
                    paths,
                    pool,
                    fit["result"][category],
                )
        check(
            state_digest(model) == original
            and digest(args.weight) == binding["weight_sha256"],
            "model changed",
        )
    wrapper = {
        "phase": phase,
        **binding,
        "commit": actual_commit,
        "state_sha256": original,
        "result": result,
        "total_seconds": perf_counter() - started,
        "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
        "completed_utc": timestamp(),
        "training_runs": 0,
        "experimental_download_bytes": 0,
    }
    if phase == "preflight":
        wrapper["source"] = result["source"]
    write_json(out, wrapper)


if __name__ == "__main__":
    main()
