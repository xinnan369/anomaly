"""Render fixed total-energy LRI comparisons and their object-level intervals."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.attribution.analyze import read_csv
from tools.comprehensive.offline import enable_offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    rows = read_csv(args.effects)
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(8, 4.8), layout="constrained"
    )
    for axis, (first, second, title) in zip(
        axes,
        (
            ("C5", "C4", "Full − diagonal"),
            ("C6", "C0_C4", "Full joint − diagonal joint"),
        ),
        strict=True,
    ):
        data = [
            row
            for row in rows
            if row["cohort"] == "main"
            and row["metric"] == "ap"
            and (row["candidate"], row["reference"]) == (first, second)
        ]
        y = np.arange(len(data))
        values, low, high = (
            np.array([float(row[key]) for row in data]) * 100
            for key in ("difference", "lower95", "upper95")
        )
        axis.axvline(0, color="#777777", linewidth=0.8)
        axis.axvline(2, color="#b55329", linewidth=0.8, linestyle="--")
        axis.errorbar(
            values,
            y,
            xerr=np.maximum(np.stack((values - low, high - values)), 0),
            fmt="o",
            color="#13656a",
            capsize=2,
        )
        axis.set_title(title)
        axis.set_xlabel("ROI average precision difference (pp)")
        axis.set_yticks(y, [row["category"] for row in data])
    axes[0].invert_yaxis()
    fig.suptitle("Block 8 · 1/2/4 lights, fixed total energy · 95% object bootstrap")
    with args.output.open("xb") as output:
        fig.savefig(output, format="pdf")


if __name__ == "__main__":
    main()
