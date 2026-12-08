"""Evaluate fixed calibration controls on the registered E3 regions."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, csv_write, read_csv
from tools.attribution.mechanism import CONFIG, ci, normalize, scores, standardized
from tools.attribution.observability import masks, patch_weights
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json, write_json


def cache(folder, cohort):
    receipt = read_json(folder / "features.json")
    path = folder / "features.npy"
    expected = sha256("".join(p + "\n" for g in cohort for p in g.paths).encode()).hexdigest()
    check(expected == receipt["binding"]["order_sha256"] and receipt["bytes"] == path.stat().st_size, "cache binding")
    return np.load(path, mmap_mode="r", allow_pickle=False).reshape(-1, 10, 3, 256, 768)


def measure(category, manifest, config, rows, args):
    train, test = (groups(manifest[part][category], category) for part in ("train", "test"))
    phase = "development" if category in CATEGORIES[:4] else "confirmatory"
    family = args.frozen / phase / category
    real = args.frozen / "exploratory" / category if category in CATEGORIES[:4] else family
    normals = cache(family / "train-features", train)
    targets = cache(real / "test-features", test)
    index = {(g.identity,g.view): i for i, g in enumerate(test)}
    sources = set(config["folds"][category]["fit"])
    target_root = args.initial if category in CATEGORIES[:4] else args.bird if category == "Bird" else args.holdout
    eligible = defaultdict(list)
    for i, group in enumerate(train):
        if group.identity in sources:
            eligible[group.view].append(i)
    check(all(len(x) == len(sources) for x in eligible.values()), "fit cohort differs")
    stats = {}
    output = []
    for record in rows:
        view, identity = record["view"], record["object"]
        selected = index[identity,view]
        regions = masks(target_root, test[selected])
        check(regions is not None, "frozen E3 case lacks its ROI")
        roi, ring, _ = regions
        if view not in stats:
            fit = normalize(normals[eligible[view],:,1].astype(np.float32))
            total = fit.sum(axis=0)
            residuals = np.stack([scores(x, normalize(total-x)) for x in fit])
            stats[view] = (normalize(total), residuals.mean(0), residuals.var(0, ddof=1))
        reference, loc, var = stats[view]
        raw_features = np.asarray(targets[selected,:,1])
        raw = scores(normalize(raw_features.astype(np.float32)), reference)
        permutation = config["light_permutation_zero_based"]
        weights, background = patch_weights(roi).ravel(), patch_weights(ring).ravel()
        fields = {"original": raw, "matched": standardized(raw,loc,var),
                  "mismatched": standardized(raw,loc[permutation],var[permutation])}
        output.append({"category": category, "object": identity, "view": view,
                       "feature_slice_sha256": sha256(raw_features.tobytes()).hexdigest(),
                       **{name: float(np.average(x.mean(0), weights=weights)-np.average(x.mean(0), weights=background))
                          for name,x in fields.items()}})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "initial", "bird", "holdout", "frozen", "cases", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and digest(args.manifest) == MANIFEST, "invalid local inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, config = read_json(args.manifest), read_json(CONFIG)
    source = [r for r in read_csv(args.cases) if r["cohort"] == "defect"]
    details, summary = [], []
    for category in CATEGORIES:
        rows = measure(category, manifest, config, [r for r in source if r["category"] == category], args)
        details.extend(rows)
        for method in ("matched", "mismatched"):
            effects = [int(r[method] > 0) - int(r["original"] > 0) for r in rows]
            point, low, high = ci(effects)
            summary.append({"category": category, "objects": len(rows), "method": method, "positive_margin_difference": point,
                            "ci_low": low, "ci_high": high})
        print(category, "B2 sensitivity complete", flush=True)
    csv_write(args.output / "cases.csv", details)
    csv_write(args.output / "summary.csv", summary)
    write_json(args.output / "receipt.json", {"frozen_splits_sha256": digest(CONFIG), "E3_cases_sha256": digest(args.cases),
                                             "sensitivity_protocol_sha256": digest(REPO / "results/mechanism_audit/e6-b2-sensitivity.md")})


if __name__ == "__main__":
    main()
