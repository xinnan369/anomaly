"""Freeze and evaluate the Issue #8 normal-only mechanism splits."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.attribution.analyze import CATEGORIES, csv_write
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

SEED = 42006
LAYERS = (4, 8, 12)
PROTOCOL = REPO / "instructions/TASK-006A.md"
CONFIG = REPO / "results/mechanism_audit/frozen-splits.json"


def freeze(manifest, output):
    rng = np.random.default_rng(SEED)
    shift = rng.permutation(10)
    while np.any(shift == np.arange(10)):
        shift = rng.permutation(10)
    folds = {}
    for category in CATEGORIES:
        cohort = groups(manifest["train"][category], category)
        check(all(g.records[0]["object_anomaly"] == 0 for g in cohort), "expected normal training")
        order = sorted({g.identity for g in cohort}, key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).digest())
        folds[category] = {"fit": order[:18], "calibration": order[18:24], "development": order[24:]}
    write_json(output, {"seed": SEED, "light_permutation_zero_based": shift.tolist(),
                        "manifest_sha256": MANIFEST, "protocol_sha256": digest(PROTOCOL), "folds": folds})


def ci(values):
    data = np.asarray(values, dtype=float)
    if not len(data):
        return (None, None, None)
    rng = np.random.default_rng(SEED)
    draws = data[rng.integers(0, len(data), size=(10_000, len(data)))].mean(axis=1)
    low, high = np.quantile(draws, (.025, .975))
    return (float(data.mean()), float(low), float(high))


def normalize(features):
    return features / np.linalg.norm(features, axis=-1, keepdims=True).clip(1e-12)


def scores(data, references):
    return np.square(data - references).sum(axis=-1)


def responses(path, cohort, fold):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    check(array.dtype == np.float16 and array.shape == (len(cohort) * 10, 3, 256, 768), "cache layout")
    by_view = array.reshape(len(cohort), 10, 3, 256, 768)
    outputs = {key: np.empty((len(ids), 12, 10, 3, 256), dtype=np.float32) for key, ids in fold.items()}
    for v, view in enumerate(VIEWS):
        rows = {g.identity: j for j, g in enumerate(cohort) if g.view == view}
        for layer in range(3):
            fit = normalize(by_view[[rows[k] for k in fold["fit"]], :, layer].astype(np.float32))
            total = fit.sum(axis=0)
            outputs["fit"][:, v, :, layer] = np.stack([scores(sample, normalize(total - sample)) for sample in fit])
            for part in ("calibration", "development"):
                items = normalize(by_view[[rows[k] for k in fold[part]], :, layer].astype(np.float32))
                outputs[part][:, v, :, layer] = scores(items, normalize(total))
    return outputs


def models(fit, development):
    cell = fit.mean(axis=0)
    additive = cell.mean(axis=1, keepdims=True) + cell.mean(axis=0, keepdims=True) - cell.mean()
    interaction = (cell + additive) * .5
    first = np.square(development - additive).mean(axis=(1, 2))
    second = np.square(development - interaction).mean(axis=(1, 2))
    return first, second


def standardized(data, location, variance):
    return (data - location) / np.sqrt(np.maximum(variance, 1e-8))


def normal_controls(outputs, permutation):
    fit, calib, dev = (outputs[key][:,:,:,1].astype(np.float64) for key in ("fit", "calibration", "development"))
    loc, var = fit.mean(0), fit.var(0, ddof=1)
    transforms = {
        "original": lambda x: x,
        "times_two": lambda x: 2*x,
        "unconditional": lambda x: standardized(x, fit.mean(), fit.var(ddof=1)),
        "matched": lambda x: standardized(x, loc, var),
        "mismatched": lambda x: standardized(x, loc[:, permutation], var[:, permutation]),
    }
    for method, transform in transforms.items():
        c, d = transform(calib), transform(dev)
        for unit, a, b in (
            ("object", c.mean(-1).max((1, 2)), d.mean(-1).max((1, 2))),
            ("image", c.mean(-1), d.mean(-1)),
            ("pixel_patch_tiling", c, d),
        ):
            for q in (.95, .99):
                threshold = float(np.quantile(a, q, method="higher"))
                above = (b > threshold).reshape(len(d), -1).mean(1)
                yield method, unit, q, threshold, a.size, above


def audit_normal(args, manifest):
    config = read_json(CONFIG)
    check(config["protocol_sha256"] == digest(PROTOCOL), "frozen protocol differs")
    interactions, controls, paired_controls, assets = [], [], [], []
    for category, fold in config["folds"].items():
        started = perf_counter()
        train = groups(manifest["train"][category], category)
        test = groups(manifest["test"][category], category)
        parts = [set(part) for part in fold.values()]
        normal = {g.identity for g in train}
        testing = {g.identity for g in test}
        check(set.union(*parts) == normal and sum(map(len, parts)) == len(normal) and not normal & testing,
              "physical IDs overlap")
        phase = "development" if category in CATEGORIES[:4] else "confirmatory"
        cache = args.frozen / phase / category / "train-features"
        receipt = read_json(cache / "features.json")
        order = hashlib.sha256("".join(p + "\n" for g in train for p in g.paths).encode()).hexdigest()
        path = cache / "features.npy"
        check(order == receipt["binding"]["order_sha256"] and digest(path) == receipt["sha256"], "cache binding")
        data = responses(path, train, fold)
        for index, layer in enumerate(LAYERS):
            first, second = models(*(data[key][:,:,:,index].mean(-1) for key in ("fit", "development")))
            point, lower, upper = ci(first-second)
            interactions.append({"category": category, "layer": layer, "objects": len(first),
                                 "additive_mse": first.mean(), "interaction_mse": second.mean(),
                                 "difference": point, "ci_low": lower, "ci_high": upper})
        unmatched = {}
        for method, unit, q, threshold, n, above in normal_controls(data, config["light_permutation_zero_based"]):
            unmatched[method, unit, q] = above
            point, lower, upper = ci(above)
            controls.append({"category": category, "method": method, "unit": unit, "q": q, "threshold": threshold,
                             "calibration_objects": len(fold["calibration"]), "calibration_scores": n,
                             "development_objects": len(above), "fpr": point, "ci_low": lower, "ci_high": upper})
        for comparison in ("unconditional", "mismatched", "times_two"):
            for unit in ("object", "image", "pixel_patch_tiling"):
                for q in (.95, .99):
                    baseline = "original" if comparison == "times_two" else "matched"
                    delta = unmatched[comparison, unit, q] - unmatched[baseline, unit, q]
                    point, lower, upper = ci(delta)
                    paired_controls.append({"category": category, "comparison": comparison, "reference": baseline,
                                            "unit": unit, "q": q, "objects": len(delta),
                                            "difference": point, "ci_low": lower, "ci_high": upper})
        assets.append({"category": category, "train_objects": len(normal), "test_objects": len(testing),
                       "train_images": len(train)*10, "test_images": len(test)*10, "sha256": receipt["sha256"],
                       "train_test_overlap": 0, "metadata_fields": sorted(train[0].records[0]),
                       "seconds": perf_counter()-started})
        print(category, "normal audit complete", flush=True)
    csv_write(args.output / "interaction.csv", interactions)
    csv_write(args.output / "normal-controls.csv", controls)
    csv_write(args.output / "paired-controls.csv", paired_controls)
    write_json(args.output / "assets.json", assets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "frozen", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    enable_offline()
    check(digest(args.manifest) == MANIFEST, "fixed release differs")
    manifest = read_json(args.manifest)
    if args.freeze:
        check(not args.output.exists(), "refusing to overwrite split")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        freeze(manifest, args.output)
        return
    check(not args.output.is_relative_to(REPO), "results go to external scratch")
    args.output.mkdir(parents=True, exist_ok=False)
    audit_normal(args, manifest)


if __name__ == "__main__":
    main()
