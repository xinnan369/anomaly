"""Render preregistered loop-dynamics contrasts."""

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
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    rows = read_csv(args.paired)
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(9, 4.7), layout="constrained"
    )
    for axis, (method, title) in zip(
        axes,
        (
            ("matched_old", "vs. ordinary layer dynamics"),
            ("no_dynamic", "vs. same appearance, no dynamics"),
        ),
        strict=True,
    ):
        data = [
            r
            for r in rows
            if (r["candidate"], r["reference"], r["scenario"], r["metric"])
            == ("A4", method, "primary", "ap")
        ]
        y = np.arange(len(data))
        effect, lo, hi = (
            100 * np.asarray([float(row[k]) for row in data])
            for k in ("effect", "low95", "high95")
        )
        axis.axvline(0, color="#737373", linewidth=0.8)
        axis.axvline(2, color="#a54d27", linewidth=0.8, linestyle="--")
        axis.errorbar(
            effect,
            y,
            xerr=np.maximum(np.stack((effect - lo, hi - effect)), 0),
            fmt="o",
            color="#235f73",
            capsize=2,
        )
        axis.set_yticks(y, [r["category"] for r in data])
        axis.set_title(title)
        axis.set_xlabel("ROI AP difference (pp)")
    axes[0].invert_yaxis()
    fig.suptitle("Damped K=2 with loop dynamics · paired 95% object intervals")
    with args.output.open("xb") as f:
        fig.savefig(f, format="pdf")


if __name__ == "__main__":
    main()
