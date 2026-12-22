"""TASK-021: frozen timing schedule, validated public ledger and paired statistics.

Timing driver must produce one row per yielded schedule tuple (in execution order):
category,ordinal,round,position,method,seconds,reads,encoded
Indices are zero-based; ordinal is the normal whitelist position within its category.
Rows are emitted only for full requests, after device synchronization, using wall seconds.
A failed/nonfinite/partial/duplicate/out-of-order request is not a valid timing row.
Reference, prewarm, diagnostic and parity operations never appear in the main ledger.
The driver independently records and verifies ordered slice digests and real batch
shapes at encoder/matcher/library entries; these counters are not reconstructed here.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("A", "B", "P", "C20", "B40")
CATEGORIES = ("Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube")
COUNTS = {c: (5 if c == "Dice" else 6) for c in CATEGORIES}
BUDGET = dict(zip(METHODS, (120, 240, 240, 240, 480)))
FIELDS = ("category", "ordinal", "round", "position", "method", "seconds", "reads", "encoded")
ORDER_SEED = 420210
BOOTSTRAP_SEED = 420211
DRAWS = 10_000


def _counts(counts):
    # Small artificial designs are supported by the pure functions; the CLI has
    # no option to bypass the production cohort.
    if not counts or any(
        c not in CATEGORIES or type(n) is not int or n < 1 for c, n in counts.items()
    ):
        raise ValueError("invalid cohort")
    return {c: counts[c] for c in CATEGORIES if c in counts}


def schedule(counts=COUNTS):
    """Yield (category, ordinal, round, position, method) in frozen order."""
    rng = np.random.Generator(np.random.PCG64(ORDER_SEED))
    for category, n in _counts(counts).items():
        for obj in range(n):
            initial = rng.permutation(len(METHODS))
            for rep in range(len(METHODS)):
                for pos in range(len(METHODS)):
                    yield category, obj, rep, pos, METHODS[initial[(rep + pos) % len(METHODS)]]


def _int(value):
    if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdigit()):
        return int(value)
    raise ValueError("expected integer")


def validated_times(rows, counts=COUNTS):
    """Validate the complete ledger, then construct category × object × repeat × method."""
    counts = _counts(counts)
    out = {c: np.empty((n, 5, 5), dtype=np.float64) for c, n in counts.items()}
    rows = iter(rows)
    for expected in schedule(counts):
        row = next(rows, None)
        if row is None:
            raise ValueError(f"missing timing row: {expected}")
        if set(row) != set(FIELDS):
            raise ValueError("timing ledger schema mismatch")
        c, i, rep, pos, method = expected
        actual = (row["category"], _int(row["ordinal"]), _int(row["round"]),
                  _int(row["position"]), row["method"])
        if actual != expected:
            raise ValueError(f"unexpected row order or identity: expected {expected}")
        if _int(row["reads"]) != 120 or _int(row["encoded"]) != BUDGET[method]:
            raise ValueError(f"real request budget mismatch: {expected}")
        seconds = row["seconds"]
        if isinstance(seconds, (bool, np.bool_)):
            raise ValueError("invalid seconds")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"invalid wall seconds: {expected}")
        out[c][i, rep, METHODS.index(method)] = seconds
    sentinel = object()
    if next(rows, sentinel) is not sentinel:
        raise ValueError("extra timing row")
    return out


def _summary(x, weights=None):
    """Summarize object medians; overall distribution assigns equal mass to classes."""
    if weights is None:
        median, p95 = np.quantile(x, (0.5, 0.95), method="linear")
        mean = x.mean()
    else:
        # Inverse weighted empirical CDF, not interpolation between quantities
        # from unequal category sizes.
        idx = np.argsort(x, kind="stable")
        mass = np.cumsum(weights[idx], dtype=np.int64)
        total = int(mass[-1])
        thresholds = [(total + 1) // 2, (19 * total + 19) // 20]
        ix = np.searchsorted(mass, thresholds, side="left")
        median, p95 = x[idx[ix]]
        mean = np.dot(x, weights / total)
    return {
        "median_seconds": float(median), "p95_seconds": float(p95),
        "mean_seconds": float(mean), "serial_objects_per_second": float(1.0 / mean),
        "mean_seconds_per_view_equivalent": float(mean / 12),
    }


def _s(c20_b40):
    return float(100.0 * (1.0 - c20_b40[0] / c20_b40[1]))


def summarize(rows, counts=COUNTS):
    counts = _counts(counts)
    timings = validated_times(rows, counts)
    obj = {c: np.median(x, axis=1) for c, x in timings.items()}
    avg = np.stack([x.mean(axis=0) for x in obj.values()])
    overall = avg.mean(axis=0)
    cat_count = len(counts)
    joined = np.concatenate(list(obj.values()), axis=0)
    class_mass = math.lcm(*counts.values())
    weights = np.concatenate([np.full(n, class_mass // n, dtype=np.int64) for n in counts.values()])
    ci, bi = METHODS.index("C20"), METHODS.index("B40")
    both = (ci, bi)

    # One index array per category shared by all methods; selecting whole
    # objects commutes with taking medians within their five intact repeats.
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    bootstrap = np.zeros((DRAWS, len(METHODS)), dtype=np.float64)
    for c, x in obj.items():
        n = counts[c]
        sampled = rng.integers(0, n, size=(DRAWS, n))
        bootstrap += x[sampled].mean(axis=1)
    bootstrap /= cat_count
    low, high = np.quantile(100.0 * (1.0 - bootstrap[:, ci] / bootstrap[:, bi]),
                            (0.025, 0.975), method="linear")
    per = {}
    for (c, x), cat_mean in zip(obj.items(), avg):
        raw = timings[c]
        per[c] = {
            "objects": counts[c],
            "methods": {
                m: dict(_summary(x[:, j]),
                        repeat_round_mean_seconds=raw[:, :, j].mean(axis=0).tolist(),
                        within_object_max_over_min_median=float(np.median(
                            raw[:, :, j].max(axis=1) / raw[:, :, j].min(axis=1))),
                        max_all_repeats_seconds=float(raw[:, :, j].max()))
                for j, m in enumerate(METHODS)
            },
            "saving_pct": _s(cat_mean[list(both)]),
            "c20_faster": bool(cat_mean[ci] < cat_mean[bi]),
            "leave_this_category_out_saving_pct": (
                _s((avg.sum(axis=0) - cat_mean)[list(both)]) if cat_count > 1 else None
            ),
        }

    saving = _s(overall[list(both)])
    return {
        "valid_objects": sum(counts.values()), "valid_timing_rows": 25 * sum(counts.values()),
        "method_order": list(METHODS), "order_seed": ORDER_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
        "bootstrap_unit": "paired whole normal-development object, stratified by class",
        "median_p95_unit": "five-repeat object medians, per class linear quantile; overall equal-class weighted empirical CDF",
        "decision": "ENGINEERING_POINT_TARGET_MET" if saving >= 30.0 else "ENGINEERING_POINT_TARGET_NOT_MET",
        "saving_pct_c20_vs_b40": saving, "speedup_b40_over_c20": float(overall[bi] / overall[ci]),
        "saving_pct_paired_ci95": [float(low), float(high)],
        "ci_lower_meets_30pct": bool(low >= 30.0), "stable_saving_evidence": bool(low > 0.0),
        "overall": {m: _summary(joined[:, j], weights) for j, m in enumerate(METHODS)},
        "by_category": per,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    with args.ledger.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("timing CSV header mismatch")
        report = summarize(reader)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(rendered)


if __name__ == "__main__":
    main()
