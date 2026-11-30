"""Evaluate frozen light-conditioned residual calibration on normal objects."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, csv_write
from tools.attribution.development import LAYERS, normalize, validate_split
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

PROTOCOL = REPO / "instructions/TASK-006B.md"
SPLITS = REPO / "results/illumination_attribution/evidence/normal-splits.json"
FLOOR = 1e-8


def residual(sample, reference):
    return np.square(sample - reference).sum(axis=-1).mean(axis=-1)


def cross_fit(fit, held):
    total = fit.sum(axis=0)
    calibration = np.stack([residual(obj, normalize(total - obj)) for obj in fit])
    measured = residual(held, normalize(total))
    return calibration, measured


def score(values, location, variance):
    standardized = (values - location) / np.sqrt(variance)
    nll = .5 * (np.log(2 * np.pi * variance) + standardized ** 2)
    return standardized, nll


def candidates(fit, held):
    location = fit.mean(axis=0)
    pooled = fit.var(ddof=1)
    sigma = np.maximum(.5 * (fit.var(axis=0, ddof=1) + pooled), FLOOR)
    conditioned = score(held, location, sigma)
    scaled = score(held * 2, location * 2, sigma * 4)
    np.testing.assert_allclose(scaled[0], conditioned[0], atol=1e-6)
    np.testing.assert_allclose(scaled[1] - np.log(2), conditioned[1], atol=1e-6)
    return {
        "conditioned": conditioned,
        "pooled_light": score(held, fit.mean(), max(pooled, FLOOR)),
        "shifted_light": score(held, np.roll(location, 1), np.roll(sigma, 1)),
    }


def run_category(category, manifest, root, proof):
    normal = groups(manifest["train"][category], category)
    test = groups(manifest["test"][category], category)
    fit = set(proof["fit_objects"])
    held = sorted(proof["held_objects"])
    validate_split({g.identity for g in normal}, {g.identity for g in test}, fit, set(held))
    check(len(fit) == 24 and len(held) == 6 and all(
        row["object_anomaly"] == row["image_anomaly"] == 0 for g in normal for row in g.records
    ), "unexpected normal cohort")
    cache = root / "development" / category / "train-features/features.npy"
    order = sha256("".join(path + "\n" for g in normal for path in g.paths).encode()).hexdigest()
    check(order == proof["feature_order_sha256"] and digest(cache) == proof["feature_sha256"],
          "normal cache input differs from TASK-006A")
    array = np.load(cache, mmap_mode="r", allow_pickle=False)
    check(array.shape == (len(normal) * 10, 3, 256, 768) and array.dtype == np.float16, "invalid cache shape")
    features = array.reshape(len(normal), 10, 3, 256, 768)
    totals = {}
    for view in VIEWS:
        rows = {group.identity: i for i, group in enumerate(normal) if group.view == view}
        fit_idx = [rows[key] for key in sorted(fit)]
        held_idx = [rows[key] for key in held]
        for index, _ in enumerate(LAYERS):
            a = normalize(features[fit_idx, :, index].astype(np.float32))
            b = normalize(features[held_idx, :, index].astype(np.float32))
            calibrated = candidates(*cross_fit(a, b))
            for method, (z, nll) in calibrated.items():
                check(np.isfinite(nll).all(), "nonfinite calibration scores")
                measures = np.stack((nll.mean(1), np.square(z).mean(1), (z > 1.645).mean(1)))
                totals[method] = totals.get(method, 0) + measures
    records = []
    count = len(VIEWS) * len(LAYERS)
    for method, sums in totals.items():
        nll, square, tails = sums / count
        for index, key in enumerate(held):
            records.append({"category": category, "object_sha256": key, "method": method,
                            "gaussian_nll": float(nll[index]), "standardized_rms": float(np.sqrt(square[index])),
                            "upper_tail_fraction": float(tails[index])})
    return records


def summarize(category, records):
    scores = {method: np.array([row["gaussian_nll"] for row in records if row["method"] == method])
              for method in ("conditioned", "pooled_light", "shifted_light")}
    counts = int((scores["conditioned"] < scores["pooled_light"]).sum())
    means = {method: float(values.mean()) for method, values in scores.items()}
    return {"category": category, **means, "objects_better_than_pooled": counts,
            "normal_gate": counts >= 4 and means["conditioned"] < min(means["pooled_light"], means["shifted_light"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "frozen", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and digest(args.manifest) == MANIFEST, "invalid local inputs")
    manifest, splits = read_json(args.manifest), read_json(SPLITS)
    args.output.mkdir(parents=True, exist_ok=False)
    records, groups_summary = [], []
    for name in CATEGORIES[:4]:
        result = run_category(name, manifest, args.frozen, splits[name])
        records.extend(result)
        row = summarize(name, result)
        groups_summary.append(row)
        print(row, flush=True)
    csv_write(args.output / "objects.csv", records)
    csv_write(args.output / "summary.csv", groups_summary)
    write_json(args.output / "receipt.json", {"normal_development_gate": all(row["normal_gate"] for row in groups_summary),
               "protocol_sha256": digest(PROTOCOL), "splits_sha256": digest(SPLITS),
               "manifest_sha256": MANIFEST, "new_training_runs": 0, "experimental_resource_download_bytes": 0,
               "official_anomaly_evaluation_runs": 0})


if __name__ == "__main__":
    main()
