"""Measure layer and light variation using only the registered normal split."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.attribution.analyze import CATEGORIES, PROTOCOL, csv_write
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import LIGHTS, VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

LAYERS = (4, 8, 12)


def validate_split(train, test, fit, held):
    check(bool(fit) and bool(held) and not fit & held and fit | held == train and not train & test,
          "physical object crosses the development or official split")


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def distances(x, references):
    # Both arguments are normalized. No model is updated.
    return np.square(x - references).sum(axis=-1).mean(axis=-1)


def observations(fitted, held):
    prototype = normalize(fitted.sum(axis=0))
    unconditioned = normalize(prototype.mean(axis=0))
    neighbor = normalize(held.sum(axis=1, keepdims=True) - held)
    base = distances(held, prototype)
    return {"conditioned": base, "light_permuted": distances(held, np.roll(prototype, 1, axis=0)),
            "unconditioned": distances(held, unconditioned), "nine_light": distances(held, neighbor),
            "scaled_x2": base * 2}


def split_fingerprint(ids):
    return sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def run_category(category, manifest, root, out):
    began = perf_counter()
    directory = root / "development" / category
    train = groups(manifest["train"][category], category)
    test = groups(manifest["test"][category], category)
    train_ids, test_ids = ({group.identity for group in split} for split in (train, test))
    proxy, fitted = read_json(directory / "proxy.json"), read_json(directory / "fit/training.json")
    files = directory / "train-features"
    receipt = read_json(files / "features.json")
    fit = set(fitted["binding"]["training_objects"])
    held = set(proxy["normal_validation_objects"])
    validate_split(train_ids, test_ids, fit, held)
    check(all(not row["object_anomaly"] and not row["image_anomaly"] for group in train for row in group.records),
          "development cache is not normal-only")
    order = sha256(("".join(path + "\n" for group in train for path in group.paths)).encode()).hexdigest()
    feature_path = files / "features.npy"
    check(receipt["status"] == fitted["status"] == proxy["status"] == "PASS"
          and order == receipt["binding"]["order_sha256"]
          and receipt["binding"]["layers"] == list(LAYERS)
          and feature_path.stat().st_size == receipt["bytes"]
          and digest(feature_path) == receipt["sha256"] == fitted["binding"]["feature_sha256"],
          "development feature bytes or canonical order differ")
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    check(list(features.shape) == receipt["binding"]["shape"] and features.dtype == np.float16, "cache layout differs")
    features = features.reshape(len(train), 10, 3, 256, 768)
    summaries, object_rows = [], []
    for view in VIEWS:
        indices = [n for n, row in enumerate(train) if row.view == view and row.identity in held]
        fitting = [n for n, row in enumerate(train) if row.view == view and row.identity in fit]
        check(len(indices) == len(held) and len(fitting) == len(fit), "view covariance groups incomplete")
        # One layer at a time bounds resident memory.
        for layer_index, layer in enumerate(LAYERS):
            observed = observations(normalize(features[fitting, :, layer_index].astype(np.float32)),
                                    normalize(features[indices, :, layer_index].astype(np.float32)))
            check(all(np.isfinite(value).all() for value in observed.values()), "nonfinite development residual")
            for method, tensor in observed.items():
                for light_index, light in enumerate(LIGHTS):
                    values = tensor[:, light_index]
                    summaries.append({"category": category, "view": view, "light": light, "layer": layer,
                                      "method": method, "objects": len(values), "mean": float(values.mean()),
                                      "sample_variance": float(values.var(ddof=1)), "minimum": float(values.min()),
                                      "maximum": float(values.max())})
                    object_rows.extend({"category": category, "object_hash": train[i].identity, "view": view,
                                        "light": light, "layer": layer, "method": method, "residual": float(value)}
                                       for i, value in zip(indices, values, strict=True))
    csv_write(out / "development.csv", summaries)
    csv_write(out / "development-objects.csv", object_rows)
    write_json(out / "split-proof.json", {"status": "PASS", "category": category, "fit_objects": sorted(fit),
               "held_objects": sorted(held), "test_objects_count": len(test_ids), "fit_held_overlap": 0,
               "fit_test_overlap": 0, "held_test_overlap": 0, "test_set_hash": split_fingerprint(test_ids),
               "manifest_sha256": MANIFEST, "protocol_sha256": digest(PROTOCOL), "feature_sha256": receipt["sha256"],
               "feature_order_sha256": order, "proxy_sha256": digest(directory / "proxy.json"),
               "fit_receipt_sha256": digest(directory / "fit/training.json"), "elapsed_seconds": perf_counter() - began})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "frozen", "output"):
        parser.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and digest(args.manifest) == MANIFEST, "invalid local inputs")
    manifest = read_json(args.manifest)
    for category in CATEGORIES[:4]:
        out = args.output / category
        out.mkdir(parents=True, exist_ok=False)
        run_category(category, manifest, args.frozen, out)
        print(category, "normal held-out PASS", flush=True)


if __name__ == "__main__":
    main()
