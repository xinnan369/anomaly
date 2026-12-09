"""Plot registered path contrasts and the fixed-intensity light sensitivity."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.attribution.analyze import read_csv
from tools.comprehensive.offline import enable_offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    data = args.summary / "new"
    effects = read_csv(data / "paired.csv")
    figure, (paths, lamps) = plt.subplots(
        1, 2, figsize=(9.2, 4.1), layout="constrained"
    )
    colors = {"mean": "#266176", "top2": "#c07c26", "max": "#a04648"}
    refs = ("P4", "P5", "P11", "P9")
    for agg, offset in (("mean", -0.11), ("max", 0.11)):
        vals = {
            r["reference"]: r
            for r in effects
            if (
                r["candidate"],
                r["kind"],
                r["scenario"],
                r["metric"],
                r["category"],
                r["light_agg"],
            )
            == ("P7", "path", "primary", "ap", "all", agg)
        }
        e, lo, hi = np.asarray(
            [
                [float(vals[ref][k]) * 100 for ref in refs]
                for k in ("effect", "low95", "high95")
            ]
        )
        paths.errorbar(
            e,
            np.arange(len(refs)) + offset,
            xerr=np.maximum(0, [e - lo, hi - e]),
            fmt="o",
            capsize=2,
            color=colors[agg],
            label=agg,
        )
    paths.set_yticks(range(len(refs)), ["P7 vs " + r for r in refs])
    paths.invert_yaxis()
    paths.axvline(0, color="#777777", linewidth=0.7)
    paths.axvline(2, color="#777777", linewidth=0.7, linestyle="--")
    paths.set_title("Path contrasts across light aggregations")
    paths.set_xlabel("ROI AP difference (percentage points)")
    paths.legend(frameon=False)
    for agg, color in colors.items():
        rows = read_csv(data / f"matrix-{agg}.csv")
        for method, style in (("P4", "--"), ("P7", "-")):
            values = [
                100
                * mean(
                    float(r["ap"])
                    for r in rows
                    if r["method"] == method and r["scenario"] == f"fixed{i}"
                )
                for i in (1, 4, 10)
            ]
            lamps.plot(
                [1, 4, 10],
                values,
                style,
                color=color,
                marker="o",
                markersize=4,
                label=f"{method} {agg}",
            )
    lamps.set_xlabel("Perturbed lights at fixed amplitude")
    lamps.set_ylabel("ROI AP (%)")
    lamps.set_xticks([1, 4, 10])
    lamps.set_title("Sensitivity to synthetic light coverage")
    lamps.legend(frameon=False, ncol=2, fontsize=8)
    with args.output.open("xb") as stream:
        figure.savefig(stream, format="pdf")


if __name__ == "__main__":
    main()
