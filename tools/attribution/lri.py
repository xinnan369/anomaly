"""Read-only, normal-only LRI mechanism scoring on frozen DINOv2 caches."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import helmert, solve_triangular

from tools.attribution.analyze import CATEGORIES, csv_write
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

CONFIG = REPO / "results/lri_mechanism/frozen.json"
REGISTRY = REPO / "results/mechanism_audit/assets.json"
Q = helmert(10, full=False).T.astype(np.float32)
BASES = ("C0", "C1", "C2", "C3", "C4", "C5", "C5_s025", "C5_s075", "lamp_axis")
JOINT = {"C0_C3": "C3", "C0_C4": "C4", "C6": "C5"}


def peak_memory():
    import psutil

    return psutil.Process().memory_info().peak_wset


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def projection(r, basis=Q):
    return basis.T @ r.swapaxes(-3, -2)


def gram(z):
    return (z @ z.swapaxes(-1, -2)) / z.shape[-1]


def models(cov, config):
    scale = max(float(np.trace(cov) / 9), config["variance_floor"])
    eye = np.eye(9)
    ridge = max(scale * config["ridge_relative"], config["variance_floor"]) * eye
    diagonal = np.diag(np.diag(cov))

    def shrink(matrix, strength):
        return (1 - strength) * matrix + strength * scale * eye + ridge

    return {
        key: np.linalg.cholesky(value).astype(np.float32)
        for key, value in {
            "C3": scale * eye + ridge,
            "C4": shrink(diagonal, 0.5),
            "C5": shrink(cov, 0.5),
            "C5_s025": shrink(cov, 0.25),
            "C5_s075": shrink(cov, 0.75),
        }.items()
    }


def quadratic(chol, z):
    shape = z.shape
    matrix = np.moveaxis(z, -2, 0).reshape(9, -1)
    whitened = solve_triangular(
        chol, matrix, lower=True, check_finite=False, overwrite_b=False
    )
    return (
        np.square(whitened).reshape(9, *shape[:-2], shape[-1]).sum(axis=(0, -1))
        / shape[-1]
    )


def mahalanobis_from_gram(chol, grams):
    # Whiten both axes of the Gram matrix using triangular solves.
    shape = grams.shape

    def left(value):
        packed = np.moveaxis(value, -2, 0).reshape(9, -1)
        result = solve_triangular(chol, packed, lower=True, check_finite=False)
        return np.moveaxis(result.reshape(9, *shape[:-2], 9), 0, -2)

    return np.trace(left(left(grams).swapaxes(-1, -2)), axis1=-2, axis2=-1).clip(0)


def base_scores(r, center, cholesky, lamp_variance, only_main=False):
    light = np.square(r).sum(axis=-1)
    z = projection(r) - center
    grams = gram(z)
    if only_main:
        return {
            "C0": light.mean(axis=-2),
            "C5": mahalanobis_from_gram(cholesky["C5"], grams),
        }
    top = np.partition(light, -2, axis=-2)[..., -2:, :]
    lamp = Q @ z
    result = {
        "C0": light.mean(axis=-2),
        "C1": light.max(axis=-2),
        "C2": top.mean(axis=-2),
        "lamp_axis": (np.square(lamp).mean(axis=-1) / lamp_variance).mean(axis=-1),
    }
    result.update(
        {key: mahalanobis_from_gram(matrix, grams) for key, matrix in cholesky.items()}
    )
    return result


def robust(fit_values, floor):
    maxima = fit_values.max(axis=-1)
    mid = np.median(maxima, axis=0)
    mad = np.median(np.abs(maxima - mid), axis=0)
    return mid, np.maximum(mad, floor)


def joint(first, second, first_scale, second_scale):
    return np.maximum(
        (first - first_scale[0]) / first_scale[1],
        (second - second_scale[0]) / second_scale[1],
    )


def fit_view(x, config):
    total = x.sum(axis=0)
    prototypes = normalize(total - x)
    residuals = x - prototypes
    y = projection(residuals)
    center = y.mean(axis=0)
    per_object = gram(y - center).mean(axis=1, dtype=np.float64)
    covariance = per_object.mean(axis=0)
    cholesky = models(covariance, config)
    lamp = Q @ (y - center)
    physical = np.square(lamp).mean(axis=(0, 1, 3), dtype=np.float64)
    scale = max(float(physical.mean()), config["variance_floor"])
    lamp_variance = (
        0.5 * (physical + scale)
        + max(scale * config["ridge_relative"], config["variance_floor"])
    ).astype(np.float32)
    scales = base_scores(residuals, center, cholesky, lamp_variance)
    scales = {
        key: robust(value, config["mad_floor"])
        for key, value in scales.items()
        if key in ("C0", "C3", "C4", "C5")
    }
    permutation_scales = []
    for permutation in config["permutations"]:
        changed = base_scores(
            x[:, permutation] - prototypes,
            center,
            cholesky,
            lamp_variance,
            only_main=True,
        )
        permutation_scales.append(
            {key: robust(value, config["mad_floor"]) for key, value in changed.items()}
        )
    eigen = np.maximum(np.linalg.eigvalsh(covariance), 0)
    weights = eigen / eigen.sum()
    info = {
        "condition_number": float(np.linalg.cond(cholesky["C5"]) ** 2),
        "effective_rank": float(
            np.exp(-np.sum(weights * np.log(np.maximum(weights, 1e-15))))
        ),
        "offdiag_energy": float(
            np.square(covariance - np.diag(np.diag(covariance))).sum()
            / np.square(covariance).sum()
        ),
        "spectrum": [float(value) for value in eigen],
        "amplitude": float(np.sqrt(np.trace(covariance) / 9 * x.shape[-1])),
    }
    return (
        normalize(total),
        center,
        cholesky,
        lamp_variance,
        scales,
        permutation_scales,
        info,
    )


def score(x, model, permutations, roi=None):
    proto, center, cholesky, lamp_variance, scales, permuted, _ = model
    if roi is not None:
        proto, center = proto[:, roi], center[roi]
    result = base_scores(x - proto, center, cholesky, lamp_variance)
    for name, branch in JOINT.items():
        result[name] = joint(result["C0"], result[branch], scales["C0"], scales[branch])
    for i, (perm, normal_scales) in enumerate(
        zip(permutations, permuted, strict=True), 1
    ):
        s = base_scores(
            x[..., perm, :, :] - proto, center, cholesky, lamp_variance, only_main=True
        )
        result[f"C7_{i}"] = joint(
            s["C0"], s["C5"], normal_scales["C0"], normal_scales["C5"]
        )
    return result


def rng_for(config, category, identity, view):
    key = f"{config['seed']}:{category}:{identity}:{view}".encode()
    return np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))


def scenario_inputs(x, fit, amplitude, rng, config):
    lights = rng.permutation(10)
    corners = rng.integers(0, 15, size=2)
    start = int(corners[0] * 16 + corners[1])
    roi = np.array([start, start + 1, start + 16, start + 17])
    clean = x[:, roi]
    direction = rng.standard_normal((11, 4, x.shape[-1]), dtype=np.float32)
    fit_pair = rng.choice(len(fit), 2, replace=False)
    delta = fit[fit_pair[0], :, roi] - fit[fit_pair[1], :, roi]
    delta = delta.swapaxes(0, 1)
    for mode, chosen in (("shared", direction[:1]), ("independent", direction[1:])):
        for count in config["count"]:
            slots = lights[:count]
            original = clean[slots]
            axes = chosen if mode == "shared" else chosen[slots]
            orthogonal = normalize(
                axes - (axes * original).sum(-1, keepdims=True) * original
            )
            for regime in ("per_light", "total"):
                for strength in config["strength"]:
                    amount = (
                        amplitude
                        * strength
                        / (np.sqrt(count) if regime == "total" else 1)
                    )
                    perturbed = clean.copy()
                    perturbed[slots] = normalize(original + amount * orthogonal)
                    yield (
                        mode,
                        regime,
                        count,
                        strength,
                        roi,
                        slots,
                        perturbed,
                        float(amount**2 * count * len(roi)),
                    )
    common = delta.mean(axis=0, keepdims=True)
    for label, changed in (
        ("fit_common", normalize(clean + common)),
        ("fit_differential", normalize(clean + delta - common)),
    ):
        yield label, "control", 10, 0, roi, lights, changed, None
    replacement = clean.copy()
    replacement[lights[0]] = fit[fit_pair[0], lights[0], roi]
    yield "single_replace", "control", 1, 0, roi, lights[:1], replacement, None


def locate(scores, roi, fraction):
    mask = np.zeros(len(scores), dtype=bool)
    mask[roi] = True
    order = np.argsort(-scores, kind="stable")
    ranked = mask[order]
    ends = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    count = ranked.cumsum()[ends]
    ap = float(np.sum(np.diff(np.r_[0, count]) * count / (ends + 1)) / len(roi))
    background = np.sort(scores[~mask])[::-1]
    budget = min(int(np.floor(fraction * len(background))), len(background) - 1)
    return ap, float(np.mean(scores[roi] > background[budget]))


def read_train(args, category, cohort, expected_sha, layer):
    phase = "development" if category in CATEGORIES[:4] else "confirmatory"
    folder = args.frozen / phase / category / "train-features"
    receipt = read_json(folder / "features.json")
    path = folder / "features.npy"
    order = sha256(
        "".join(p + "\n" for g in cohort for p in g.paths).encode()
    ).hexdigest()
    check(
        receipt["binding"]["order_sha256"] == order
        and receipt["sha256"] == expected_sha == digest(path),
        "frozen cache changed",
    )
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    check(
        array.dtype == np.float16 and array.shape == (len(cohort) * 10, 3, 256, 768),
        "invalid cache",
    )
    return array.reshape(len(cohort), 10, 3, 256, 768)[
        :, :, [4, 8, 12].index(layer)
    ], order


def model_input(category, args, manifest, config, layer, known):
    cohort = groups(manifest["train"][category], category)
    fold = read_json(REPO / config["split_path"])["folds"][category]
    sets = [set(ids) for ids in fold.values()]
    check(
        set.union(*sets) == {g.identity for g in cohort}
        and sum(map(len, sets)) == len(set.union(*sets))
        and all(
            not row["image_anomaly"] and not row["object_anomaly"]
            for g in cohort
            for row in g.records
        ),
        "expected disjoint normal objects only",
    )
    data, order = read_train(args, category, cohort, known, layer)
    return cohort, fold, data, order


def evaluate(category, args, manifest, config, layer, known):
    started = perf_counter()
    cohort, fold, data, order = model_input(
        category, args, manifest, config, layer, known
    )
    spectra, scenarios, normal = [], [], []
    object_max, view_max = {}, {}
    for view in VIEWS:
        index = {g.identity: i for i, g in enumerate(cohort) if g.view == view}
        inputs = {
            k: normalize(data[[index[ident] for ident in ids]].astype(np.float32))
            for k, ids in fold.items()
        }
        model = fit_view(inputs["fit"], config)
        spectra.append(
            {"category": category, "layer": layer, "view": view, **model[-1]}
        )
        if args.rgb and layer == 8 and view == "000":
            path = args.rgb / category / "features.npz"
            if path.exists():
                read_rgb(path, args.output / category, model, config, category)
        for part in ("calibration", "development"):
            current = score(inputs[part], model, config["permutations"])
            for method, values in current.items():
                peaks = values.max(axis=-1)
                object_max[part, method] = np.maximum(
                    peaks, object_max.get((part, method), -np.inf)
                )
                view_max[part, method, view] = peaks
            if part == "development" and view in config["views"]:
                for j, identity in enumerate(fold[part]):
                    clean = {key: value[j] for key, value in current.items()}
                    x = inputs[part][j]
                    trials = scenario_inputs(
                        x,
                        inputs["fit"],
                        model[-1]["amplitude"],
                        rng_for(config, category, identity, view),
                        config,
                    )
                    for (
                        mode,
                        regime,
                        count,
                        strength,
                        roi,
                        lights,
                        changed,
                        expected,
                    ) in trials:
                        perturbed = score(changed, model, config["permutations"], roi)
                        actual = float(np.square(changed - x[:, roi]).sum())
                        for method, patch in perturbed.items():
                            vector = clean[method].copy()
                            vector[roi] = patch
                            ap, recall = locate(
                                vector, roi, config["background_budget"]
                            )
                            scenarios.append(
                                {
                                    "category": category,
                                    "layer": layer,
                                    "object": identity,
                                    "view": view,
                                    "mode": mode,
                                    "regime": regime,
                                    "count": count,
                                    "strength": strength,
                                    "roi_start": int(roi[0]),
                                    "lights": "|".join(str(i + 1) for i in lights),
                                    "before_norm_energy": expected,
                                    "actual_energy": actual,
                                    "method": method,
                                    "ap": ap,
                                    "recall": recall,
                                    "perturbed_peak": float(vector.max()),
                                    "clean_view_peak": float(clean[method].max()),
                                }
                            )
        print(category, layer, view, flush=True)
    for (split, method), values in object_max.items():
        threshold = float(np.max(object_max["calibration", method]))
        normal.extend(
            {
                "category": category,
                "layer": layer,
                "split": split,
                "method": method,
                "object": identity,
                "peak": float(value),
                "threshold": threshold,
                "over": int(value > threshold),
            }
            for identity, value in zip(fold[split], values, strict=True)
        )
    other_views = {
        (method, view): np.maximum.reduce(
            [view_max["development", method, v] for v in VIEWS if v != view]
        )
        for method in current
        for view in config["views"]
    }
    object_indexes = {identity: i for i, identity in enumerate(fold["development"])}
    for row in scenarios:
        method = row["method"]
        index = object_indexes[row["object"]]
        reference = object_max["development", method][index]
        row["object_clean_peak"] = float(reference)
        row["object_perturbed_peak"] = float(
            max(other_views[method, row["view"]][index], row["perturbed_peak"])
        )
        row["over"] = int(
            row["object_perturbed_peak"] > object_max["calibration", method].max()
        )
    folder = args.output / category
    for key, rows in (("scenarios", scenarios), ("normal", normal)):
        csv_write(folder / f"{key}.csv", rows)
    write_json(folder / "spectra.json", spectra)
    write_json(
        folder / "receipt.json",
        {
            "cache_sha256": known,
            "order_sha256": order,
            "config_sha256": digest(CONFIG),
            "layer": layer,
            "elapsed_seconds": perf_counter() - started,
            "peak_process_rss_bytes": peak_memory(),
            "scenario_csv_sha256": digest(folder / "scenarios.csv"),
            "normal_csv_sha256": digest(folder / "normal.csv"),
        },
    )


def read_rgb(path, folder, model, config, category):
    rows = []
    receipt = read_json(path.with_name("receipt.json"))
    check(
        receipt["features_sha256"] == digest(path)
        and receipt["cases_sha256"] == digest(path.with_name("cases.json")),
        "RGB input changed",
    )
    masks = read_json(path.with_name("cases.json"))
    with np.load(path, allow_pickle=False) as data:
        for case in masks:
            x = normalize(data[case["key"]].astype(np.float32))
            scores_by_method = score(x, model, config["permutations"])
            roi = np.array(case["roi"], dtype=int)
            for method, values in scores_by_method.items():
                ap, recall = (
                    locate(values, roi, config["background_budget"])
                    if len(roi)
                    else (None, None)
                )
                rows.append(
                    {
                        "category": category,
                        "object": case["object"],
                        "scenario": case["scenario"],
                        "method": method,
                        "energy": case["energy"],
                        "clean_peak": None,
                        "view_peak": float(values.max()),
                        "ap": ap,
                        "recall": recall,
                    }
                )
    reference = {
        (r["object"], r["method"]): r["view_peak"]
        for r in rows
        if r["scenario"] == "clean"
    }
    for row in rows:
        row["clean_peak"] = reference[row["object"], row["method"]]
    csv_write(folder / "rgb.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "frozen", "output", "rgb"):
        parser.add_argument(
            "--" + key, type=lambda v: Path(v).resolve(), required=key != "rgb"
        )
    parser.add_argument("--category", choices=CATEGORIES, action="append")
    parser.add_argument("--layer", type=int, choices=(4, 8, 12), default=8)
    parser.add_argument("--view-smoke", action="store_true")
    parser.add_argument("--rgb-only", action="store_true")
    args = parser.parse_args()
    enable_offline()
    check(
        digest(args.manifest) == MANIFEST and not args.output.is_relative_to(REPO),
        "invalid local assets",
    )
    manifest, config = read_json(args.manifest), read_json(CONFIG)
    records = {row["category"]: row["sha256"] for row in read_json(REGISTRY)}
    args.output.mkdir(parents=True, exist_ok=False)
    for category in args.category or CATEGORIES:
        if args.rgb_only:
            check(
                args.rgb is not None and args.layer == 8,
                "RGB audit uses registered Block 8 inputs",
            )
            began = perf_counter()
            cohort, fold, data, order = model_input(
                category, args, manifest, config, 8, records[category]
            )
            indices = {g.identity: i for i, g in enumerate(cohort) if g.view == "000"}
            x = normalize(data[[indices[k] for k in fold["fit"]]].astype(np.float32))
            model = fit_view(x, config)
            folder = args.output / category
            folder.mkdir()
            source = args.rgb / category / "features.npz"
            read_rgb(source, folder, model, config, category)
            write_json(
                folder / "receipt.json",
                {
                    "cache_sha256": records[category],
                    "order_sha256": order,
                    "features_sha256": digest(source),
                    "rgb_csv_sha256": digest(folder / "rgb.csv"),
                    "seconds": perf_counter() - began,
                    "peak_process_rss_bytes": peak_memory(),
                },
            )
            print(category, "RGB scores ready", flush=True)
            continue
        if args.view_smoke:
            cohort, fold, data, _ = model_input(
                category, args, manifest, config, args.layer, records[category]
            )
            indices = {g.identity: i for i, g in enumerate(cohort) if g.view == "000"}
            x = normalize(data[[indices[k] for k in fold["fit"]]].astype(np.float32))
            model = fit_view(x, config)
            s = score(x[0], model, config["permutations"])
            check(
                all(v.shape == (256,) and np.isfinite(v).all() for v in s.values()),
                "invalid model scores",
            )
            write_json(
                args.output / "smoke.json",
                {
                    "category": category,
                    "models": list(s),
                    "shape": list(x.shape),
                    "spectrum": model[-1],
                    "peak_process_rss_bytes": peak_memory(),
                },
            )
            return
        (args.output / category).mkdir(exist_ok=False)
        evaluate(category, args, manifest, config, args.layer, records[category])


if __name__ == "__main__":
    main()
