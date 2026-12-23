"""TASK-021 SVG figures from verified de-identified summaries, never from placeholders.

Inputs: timing summary from efficiency_stats; cost summary from efficiency_costs;
historical AP JSON mapping A/B/P/C20/B40 to macro Pixel AP in percentage points;
diagnostics JSON category -> method -> stage seconds for the designated first
normal development object. Stage names: io, preprocess, encode, reference, match,
fusion, sort. Use null for missing amounts, or zero for an observed zero-cost
stage / verified no-op. Optional transfer can be shown with a transfer value for
all classes of a method. Diagnostics are instrumented separately, not additive
estimates of the primary wall clock. Historical AP and live query time are not
measurements of the same population.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from tools.attribution.efficiency_stats import BUDGET, CATEGORIES, METHODS

STAGES = ("io", "preprocess", "transfer", "encode", "reference", "match", "fusion", "sort")
LABELS = ("Read / verify / decode", "Resize / shift", "Query transfer", "Encoder forward",
          "Reference access", "Local matching", "Fusion / readout", "Whole-object sort")
COLORS = {"A": "#757B87", "B": "#4A718A", "P": "#2C4257", "C20": "#A45537", "B40": "#78959F"}
MARKERS = {"A": "o", "B": "s", "P": "^", "C20": "D", "B40": "v"}


def _checked(v, strictly_positive=False, limit=None):
    if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (strictly_positive and v <= 0):
        raise ValueError("expected finite measured value")
    if limit is not None and v > limit:
        raise ValueError("value exceeds expected scale")
    return v


def _figure(name, out, caption, diagram):
    with plt.rc_context({
        "svg.fonttype": "none", "svg.hashsalt": "TASK-021", "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .65, "legend.frameon": False, "figure.facecolor": "white",
    }):
        fig = diagram()
        fig.text(.06, .035, caption, ha="left", va="bottom", fontsize=7, color="#4B515A")
        # Do not overwrite a produced figure or hide an incomplete prior run.
        with (out / name).open("xb") as f:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                fig.savefig(f, format="svg", metadata={"Date": None},
                            bbox_inches="tight", pad_inches=.10)
        plt.close(fig)


def render(timing, costs, historical, diagnostics, out):
    """Render three vector figures only when their required measurements exist.

    On incomplete real evidence, return precise statuses; do not fabricate output.
    If three figures cannot be rendered, keep affected claim/graphic blocked.
    """
    out = Path(out)
    if not out.is_dir():
        raise ValueError("pre-create the isolated plot directory")
    if timing.get("valid_timing_rows") != 1475 or timing.get("valid_objects") != 59:
        return {k: "BLOCKED_INCOMPLETE_PRIMARY" for k in ("accuracy_latency", "diagnostic_stages", "amortization")}
    delay = {m: _checked(timing["overall"][m]["mean_seconds"], True) for m in METHODS}
    completed = {}

    def ap_plot():
        fig, (ax, right) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.3, 1]})
        fig.subplots_adjust(left=.10, right=.98, bottom=.31, top=.87, wspace=.4)
        for m in METHODS:
            ax.scatter(delay[m], historical[m], color=COLORS[m], marker=MARKERS[m],
                       s=31, label=m, zorder=4)
            right.scatter(BUDGET[m] / 12, delay[m], color=COLORS[m], marker=MARKERS[m],
                          s=31, label=m, zorder=4)
        ax.set(xlabel="Localization wall time (s/object)", ylabel="Historical macro Pixel AP (%)",
               title="a  Accuracy and wall time")
        right.set(xlabel="Actual encoder inputs per view", ylabel="Localization wall time (s/object)",
                  title="b  Discrete measured budgets", xticks=(10, 20, 40))
        fig.legend(*right.get_legend_handles_labels(), loc="lower center",
                   bbox_to_anchor=(.5,.145), ncol=5, fontsize=8)
        return fig

    if set(historical) >= set(METHODS):
        for m in METHODS:
            _checked(historical[m], limit=100)
        _figure("figure-1-accuracy-latency.svg", out,
                "AP: TASK-019 previously seen cohort. Time: TASK-021, 59 normal development objects;\n"
                "class-balanced mean of object medians over 5 requests. Points are not interpolated.",
                ap_plot)
        completed["accuracy_latency"] = "MEASURED_TIMING_AND_HISTORICAL_AP"
    else:
        completed["accuracy_latency"] = "BLOCKED_MISSING_HISTORICAL_AP"

    stage_by_method = {}
    for m in METHODS:
        for k in STAGES:
            values = [diagnostics.get(c, {}).get(m, {}).get(k) for c in CATEGORIES]
            if any(v is None for v in values):
                continue
            stage_by_method[m, k] = mean(_checked(v) for v in values)

    def stages_plot():
        stages = [(k, label) for (k, label) in zip(STAGES, LABELS) if any((m,k) in stage_by_method for m in METHODS)]
        fig, ax = plt.subplots(figsize=(6.2, 3.7))
        fig.subplots_adjust(left=.26, right=.97, bottom=.25, top=.90)
        for j, m in enumerate(METHODS):
            points = [(stage_by_method[m,k], i + (j-2)*.115)
                      for i, (k, _) in enumerate(stages) if (m,k) in stage_by_method]
            ax.scatter([x for x,_ in points], [y for _,y in points],
                       color=COLORS[m], marker=MARKERS[m], s=21, label=m)
        ax.set(yticks=range(len(stages)), yticklabels=[label for _,label in stages],
               xlabel="Instrumented seconds per object (10-class mean)",
               title="First-object stage measurements")
        ax.invert_yaxis()
        ax.grid(axis="x", color="#E9ECF0", linewidth=.6)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.19), ncol=5, fontsize=8)
        return fig

    if stage_by_method:
        _figure("figure-2-stage-diagnostics.svg", out,
                "Separately instrumented requests, one normal development object per class.\n"
                "Missing stage/method combinations are not zero and are not plotted. Stage times are not summed.",
                stages_plot)
        completed["diagnostic_stages"] = "MEASURED_TEN_CLASS_CELLS"
    else:
        completed["diagnostic_stages"] = "BLOCKED_NO_COMPLETE_DIAGNOSTIC_CELL"

    x = (1, 10, 100, 1000)
    cost_rows = costs.get("by_category", {})

    def cost(method, category, volume=None):
        val = cost_rows.get(category, {}).get("methods", {}).get(method, {})
        if volume is None:
            v = val.get("setup_seconds")
        else:
            v = val.get("by_volume", {}).get(str(volume), {}).get("amortized_seconds_per_object")
        return None if v is None else _checked(v)

    setup_methods = [m for m in METHODS if all(cost(m,c) is not None for c in CATEGORIES)]
    volume_methods = [m for m in setup_methods if all(
        cost(m, c, n) is not None for c in CATEGORIES for n in x)]
    estimated_methods = {m for m in setup_methods if any(
        cost_rows[c]["methods"][m].get("setup_status") == "estimated" for c in CATEGORIES)}

    def cost_plot():
        fig, (ax, right) = plt.subplots(1, 2, figsize=(7.15, 3.05),
                                       gridspec_kw={"width_ratios": [.9, 1.25]})
        fig.subplots_adjust(left=.095, right=.98, bottom=.30, top=.88, wspace=.47)
        for m in setup_methods:
            y = mean(cost(m,c) for c in CATEGORIES)
            ax.scatter(y, METHODS.index(m), marker=MARKERS[m], s=36,
                       color=COLORS[m] if m not in estimated_methods else "white",
                       edgecolors=COLORS[m], zorder=3)
        ax.set(yticks=range(5), yticklabels=METHODS, xlabel="Setup wall time (s/class)",
               title="a  Standalone setup cost")
        ax.invert_yaxis()
        ax.grid(axis="x", color="#E9ECF0", linewidth=.6)
        for m in volume_methods:
            vals = [mean(cost(m,c,n) for c in CATEGORIES) for n in x]
            right.plot(x, vals, marker=MARKERS[m], markersize=4, color=COLORS[m],
                       linestyle="--" if m in estimated_methods else "-", linewidth=.9)
        right.set(xscale="log", yscale="log", xlabel="Objects per class",
                  ylabel="Amortized seconds per object", title="b  Setup plus measured queries", xticks=x)
        right.xaxis.set_major_formatter(ScalarFormatter())
        right.minorticks_off()
        right.grid(axis="y", color="#E9ECF0", linewidth=.6)
        return fig

    if setup_methods and volume_methods:
        _figure("figure-3-bank-and-amortized.svg", out,
                "Equal means across ten classes of each complete method. Open symbols and dashed lines include estimates.\n"
                "Unknown costs are not zero. Setup excludes common model startup; online transfer is included in query time.",
                cost_plot)
        completed["amortization"] = "COMPLETE_TEN_CLASS_METHODS:" + ",".join(volume_methods)
    else:
        completed["amortization"] = "BLOCKED_NO_COMPLETE_METHOD_SETUP"
    return completed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "costs", "historical_ap", "diagnostics", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args(argv)
    values = [json.loads(f.read_text(encoding="utf-8-sig"))
              for f in (a.timing,a.costs,a.historical_ap,a.diagnostics)]
    print(json.dumps(render(*values, a.out), indent=2))


if __name__ == "__main__":
    main()
