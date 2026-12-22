"""Publication SVGs from the three machine-readable TASK-020 domains."""
from __future__ import annotations

import csv
import gzip
from collections import defaultdict

import numpy as np

C20 = "#087c77"
R20 = "#b05b2c"
INK = "#243549"
GRID = "#dce4e8"
BLUE = "#34688e"
RED = "#b74b45"


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_num(x):
    return float(x) if x is not None and str(x).strip() not in ("", "None", "NA", "null") else np.nan


def axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a6b3bd")
    ax.tick_params(axis="both", colors=INK, length=3)


def caption(fig, title, subtitle, foot):
    fig.text(.085, .947, title, color=INK, weight="bold", fontsize=14)
    fig.text(.085, .897, subtitle, color=INK, fontsize=8.6)
    fig.text(.085, .039, foot, color=INK, fontsize=8.2)


def save(fig, target):
    import matplotlib.pyplot as plt
    fig.savefig(target, format="svg", metadata={"Date": None, "Creator": "VICAD-Syn TASK-020"})
    plt.close(fig)


def design(out):
    import matplotlib.pyplot as plt
    rows_g = rows(out / "design-groups.csv")
    gs = {(r["category"], int(r["view"])): r for r in rows_g}
    atoms = defaultdict(list)
    for r in rows(out / "design-distributions.csv.gz"):
        g = (r["category"], int(r["view"]))
        den = float(gs[g]["balanced_mean"])
        if den > 0:
            atoms[r["distribution"]].append(float(r["q"]) / den)
    kinds = sorted(atoms, key=lambda k: len(atoms[k]))
    if len(kinds) != 2:
        raise ValueError("expected two finite design distributions")

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw={"width_ratios": [1.26, 1]})
    fig.subplots_adjust(left=.085, right=.969, bottom=.195, top=.807, wspace=.33)
    for k, name, color in zip(kinds, ("Optimal pairs (32 directions)", "All balanced (252 directions)"), (C20, R20)):
        x = np.sort(atoms[k])
        a.step(x, np.arange(1, len(x)+1) / len(x), where="post", color=color, label=name, lw=1.5)
    a.set_xlabel("Direction Q / group balanced mean")
    a.set_ylabel("Cumulative probability")
    a.legend(fontsize=7.4, loc="lower right", frameon=False)
    a.grid(axis="y", color=GRID, lw=.6)

    mean = [float(r["paired_mean"])/float(r["balanced_mean"]) for r in rows_g if float(r["balanced_mean"]) > 0]
    p95 = [float(r["paired_p95"])/float(r["balanced_p95"]) for r in rows_g if float(r["balanced_p95"]) > 0]
    worst = [float(r["paired_max"])/float(r["balanced_max"]) for r in rows_g if float(r["balanced_max"]) > 0]
    for j, (v, color) in enumerate(zip((mean, p95, worst), (C20, BLUE, R20))):
        b.scatter(v, j+(np.arange(len(v))%7-3)*.027, s=8, alpha=.33, color=color, linewidth=0, zorder=2)
        b.scatter([np.median(v)], [j], s=29, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
    b.set_yticks([0, 1, 2], ["Mean", "P95", "Worst"])
    b.invert_yaxis()
    b.axvline(1, color="#697d8c", linewidth=1, linestyle="--")
    b.set_xlabel("Optimal-pair / balanced statistic")
    for ax in (a, b):
        axes(ax)
    caption(fig, "Directional design error on normal fit",
            "120 category–view groups | F40 reference | Q is a squared node error",
            "A  Equal-weight mixture of group-normalized atoms.   B  Each dot is one group; open marker = median. No CI.")
    save(fig, out / "figure-1-design-distributions.svg")


def transfer(out):
    import matplotlib.pyplot as plt
    ap = rows(out / "ap_points.csv")
    ap = [r for r in ap if r["category"] not in ("MACRO", "ALL", "macro")]
    cats = [r["category"] for r in ap]
    lookup = {r["category"]: r for r in rows(out / "transfer_classes.csv")
              if r["stage"].lower() == "e3" and r["subset"] == "all" and
                 r["metric"] == "pixel_C20/pixel_R20"}
    if len(cats) != 10 or set(cats) != set(lookup):
        raise ValueError("unmatched category / E3 ratio figure inputs")
    y = np.arange(len(cats))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.9), sharey=True, gridspec_kw={"width_ratios": [1,1.2]})
    fig.subplots_adjust(left=.114, right=.97, bottom=.165, top=.813, wspace=.16)
    a.axvline(1, color="#697d8c", linestyle="--", linewidth=1)
    a.scatter([read_num(lookup[c]["point"]) for c in cats], y, color=C20, s=27, zorder=3)
    a.set_yticks(y, cats)
    a.set_xlabel("Pixel MSE ratio: C20 / R20")
    b.axvline(0, color="#697d8c", linestyle="--", linewidth=1)
    b.scatter([read_num(r["C20_minus_B_pp"]) for r in ap], y-.12, color=BLUE, s=26, label="C20 − B", zorder=3)
    b.scatter([read_num(r["C20_minus_R20_pp"]) for r in ap], y+.12, color=R20, marker="D", s=17, label="C20 − R20", zorder=3)
    b.set_xlabel("Class Pixel AP difference (percentage points)")
    b.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="none")
    a.invert_yaxis()
    for ax in (a, b):
        axes(ax)
        ax.grid(axis="y", color=GRID, lw=.6)
    caption(fig, "Closer to B40 does not by itself establish a localization benefit",
            "Seen E3 | frozen directions | ten categories reported separately",
            "A  Historical B40 pixel reference; ratio of category means.   B  Archived class Pixel AP points; no new scoring.")
    save(fig, out / "figure-2-transfer-and-ap.svg")


def fp(out):
    import matplotlib.pyplot as plt
    rr = [r for r in rows(out / "fp_decomposition.csv") if r["category"] == "ALL" and r["population"] == "all"]
    values = {r["metric"].lower(): r for r in rr}
    fields = ("Bcal_minus_P", "B40_minus_Bcal", "C20_minus_B40", "C20_minus_P")
    stages = ("Bcal − P", "B40 − Bcal", "C20 − B40", "C20 − P (net)")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    fig.subplots_adjust(left=.20, right=.973, bottom=.187, top=.812, wspace=.27)
    y = np.arange(4)
    for metric, a in zip(("fp", "tp"), axs):
        xx = [int(values[metric][k]) for k in fields]
        lim = max(map(abs, xx))
        a.barh(y, xx, color=[BLUE if x >= 0 else RED for x in xx], height=.50,
               alpha=.93 if metric=="fp" else .86)
        a.axvline(0, color=INK, lw=.75)
        a.set_xlim(min(0, *xx)-.26*lim, max(0, *xx)+.33*lim)
        for j, x in enumerate(xx):
            a.text(x+(.035 if x>=0 else -.035)*lim, j, f"{x:+,}", ha="left" if x>=0 else "right",
                   va="center", fontsize=8, color=INK, weight="bold" if j==3 else "normal")
        a.set_xlabel(metric.upper()+" count difference (pixels)")
        a.grid(axis="x", color=GRID, lw=.6)
        a.set_axisbelow(True)
        axes(a)
    axs[0].set_yticks(y, stages)
    axs[0].invert_yaxis()
    caption(fig, "Most fixed-point false-positive excess is already present at B40",
            "Seen E3, 699 objects | strict archived thresholds | micro-total signed differences",
            "Differing maps and thresholds; counts are differences, not sets of changed pixels. FP and TP axes differ.")
    save(fig, out / "figure-3-fp-tp-decomposition.svg")


def run(out):
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "svg.fonttype":"none",
                         "svg.hashsalt":"TASK-020", "axes.labelcolor":INK, "figure.facecolor":"white",
                         "axes.facecolor":"white"})
    design(out)
    transfer(out)
    fp(out)
