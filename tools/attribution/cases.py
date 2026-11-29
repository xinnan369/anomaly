"""Render descriptive localization discrepancies from previously verified arrays."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.attribution.analyze import CATEGORIES, REPO, grouped_arrays, read_csv
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json


def canonical(group, category):
    row = group.records[0]
    return category, row["object_name"], int(row["object_anomaly"]), group.view


def plot_case(row, category, manifest, ablation, frozen, early):
    keys = [canonical(group, category) for group in groups(manifest["test"][category], category)]
    key = category, row["object"], int(row["object_anomaly"]), row["view"]
    order = keys.index(key)
    raw = early / "evaluations/inpformer" / category
    indices, scores, labels, masks = grouped_arrays(raw, keys)
    current = indices[order]
    mask = masks[current, 0].max(axis=0)
    fused = raw / "fused"

    def column(name):
        return np.load(fused / f"view_instance_{name}.npy", mmap_mode="r", allow_pickle=False)

    name = f"{key[1]}_{key[3]}"
    matches = np.flatnonzero((column("names") == name) & (column("anomalys") == labels[current].max())
                            & np.isclose(column("anomaly_scores"), scores[current].mean(), rtol=1e-6, atol=0))
    match = [i for i in matches if np.array_equal(column("masks")[i], mask)]
    check(len(match) == 1, "case differs from the official fused identity")
    work = ablation / category / "seed-42"
    sources = [work / "B2", work / "B3", frozen / "exploratory" / category / "seed-42/selected"]
    responses = [np.load(path / "patch-contributions.npy", mmap_mode="r", allow_pickle=False)[order]
                 .reshape(10, 16, 16).mean(axis=0) for path in sources]
    return [mask, *responses, column("anomaly_maps")[match[0]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("summary", "manifest", "ablation", "frozen", "task002", "output"):
        parser.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and not args.output.exists(), "use new external figure")
    check(digest(args.manifest) == MANIFEST, "published manifest changed")
    census = read_json(args.manifest)
    rows = {r["category"]: r for r in read_csv(args.summary / "rank-cases.csv") if r["official"] == "INP-Former"}
    figure, axes = plt.subplots(4, 5, figsize=(9, 7), layout="constrained")
    for n, category in enumerate(CATEGORIES[:4]):
        row = rows[category]
        images = plot_case(row, category, census, args.ablation, args.frozen, args.task002)
        for j, (axis, values) in enumerate(zip(axes[n], images, strict=True)):
            axis.imshow(values, cmap="gray" if j == 0 else "magma", interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if n == 0:
                axis.set_title(("Mask", "B2 normal", "B3 prediction", "B6 fused", "INP-Former")[j])
        axes[n, 0].set_ylabel(f"{category}\n{row['view']}°", fontsize=9, rotation=0, labelpad=23, va="center")
    figure.suptitle("Selected localization discrepancies · each response uses its own display scale",
                    fontsize=11)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
