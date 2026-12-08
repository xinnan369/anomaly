"""Render object-level observability effects and uncertainty."""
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
    parser.add_argument("--bounds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    rows = read_csv(args.bounds)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 4.2), layout="constrained")
    for axis, point, low, high, label in (
        (axes[0], "sparse_loss", "loss_low", "loss_high", "Sparse positive signal lost after averaging"),
        (axes[1], "rho", "rho_low", "rho_high", "Brightness contrast vs. response (Spearman)"),
    ):
        values = np.array([float(row[point]) for row in rows])
        interval = np.array([[float(row[low]), float(row[high])] for row in rows])
        axis.axvline(0, color="#888888", linewidth=.8)
        axis.errorbar(values, np.arange(len(rows)), xerr=np.abs(interval.T-values), fmt="o", color="#195b75", capsize=2)
        axis.set_xlabel(label)
    axes[0].set_yticks(range(len(rows)), [row["category"] for row in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Eight defect objects per category, descriptive bootstrap intervals")
    with args.output.open("xb") as stream:
        fig.savefig(stream, format="pdf")


if __name__ == "__main__":
    main()
