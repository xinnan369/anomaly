"""Overlap-safe TASK-021 setup and query amortization.

Input one JSON object per category; keys A/B/P/C20/B40 and optional "shared"
registry. Methods supply bank_seconds, gamma_seconds, design_seconds, and
initial_load_seconds. Terms are numbers (measured), null/omitted (unknown),
{"status":"estimated"|"measured","seconds":value}, {"status":"not_applicable"}
or {"status":"included","in":"bank_seconds"|...} if already charged, e.g. one-time
initial load inside bank build. The per-request reference transfer is already
included in measured query time and must not be added to setup; mark initial
load not_applicable if there is no separate one-time load.

A term may be {"shared":"key"}; define its underlying term once under "shared".
A shared term is charged once per standalone deployment, can cancel from a
comparison, and is never counted repeatedly as summed experimental compute.
For example both B and P can point at one measured B/P bank build. Sharing must
refer to an identical process and charge; no guessing equality from equal values.
C20 design reports incremental full-phase fit/leave-one-out/optimization not
already charged in its deployment bank build. A separate verification run is not
a deployment cost and is not an input to this module. Additional raw measurements
and scope proofs belong in the bank/design receipt, not here.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

from tools.attribution.efficiency_stats import CATEGORIES, METHODS

TERMS = ("bank_seconds", "gamma_seconds", "design_seconds", "initial_load_seconds")
VOLUMES = (1, 10, 100, 1000)


def _seconds(value, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError("expected finite nonnegative seconds" if not positive else "expected finite positive query seconds")
    return Fraction(str(value))


def _term(raw, shared=False):
    if raw is None:
        return "unknown", None
    if type(raw) in (int, float):
        return "measured", _seconds(raw)
    if not isinstance(raw, dict):
        raise ValueError("invalid charge type")
    if not shared and set(raw) == {"shared"} and isinstance(raw["shared"], str) and raw["shared"]:
        return "shared", raw["shared"]
    status = raw.get("status")
    if status in ("measured", "estimated") and set(raw) == {"status", "seconds"}:
        return status, _seconds(raw["seconds"])
    if status in ("unknown", "not_applicable") and set(raw) == {"status"}:
        return status, None if status == "unknown" else Fraction(0)
    if not shared and status == "included" and set(raw) == {"status", "in"} and raw["in"] in TERMS:
        return status, raw["in"]
    raise ValueError("invalid charge declaration")


def _deployment(raw, registry):
    if not isinstance(raw, dict) or set(raw).difference(TERMS):
        raise ValueError("invalid deployment terms")
    entries = {name: _term(raw.get(name)) for name in TERMS}
    charges = {}
    for name, (kind, value) in entries.items():
        if kind == "included":
            seen = {name}
            while entries[value][0] == "included":
                if value in seen:
                    raise ValueError("setup charge inclusion cycle")
                seen.add(value)
                value = entries[value][1]
            if entries[value][0] == "not_applicable":
                raise ValueError("included charge points to a not-applicable charge")
        elif kind == "shared":
            if value not in registry:
                raise ValueError("undeclared shared setup charge")
            charges["shared", value] = registry[value]
        else:
            charges["term", name] = kind, value
    return charges


def _sum(charges):
    if any(amount is None for _, amount in charges.values()):
        return "unknown", None
    status = "estimated" if any(k == "estimated" for k, _ in charges.values()) else "measured_or_verified_not_applicable"
    return status, sum((amount for _, amount in charges.values()), Fraction(0))


def _comparison(cost_c20, cost_b40, c20_query, b40_query):
    common = {key for key in cost_c20.keys() & cost_b40.keys() if key[0] == "shared"}
    c_status, c_setup = _sum({k: v for k, v in cost_c20.items() if k not in common})
    b_status, b_setup = _sum({k: v for k, v in cost_b40.items() if k not in common})
    savings = b40_query - c20_query
    base = {
        "shared_charges_cancelled": sorted(key[1] for key in common),
        "steady_query_saving_seconds": float(savings),
        "first_integer_with_durable_saving": None,
        "last_integer_with_temporary_saving": None,
        "strict_criterion": "setup_C20 + N*time_C20 < setup_B40 + N*time_B40, N >= 1",
    }
    if c_setup is None or b_setup is None:
        return dict(base, status="unknown_setup", incremental_setup_seconds=None)
    delta = c_setup - b_setup
    result = dict(base, estimate_uses_unmeasured_cost=("estimated" in (c_status, b_status)),
                  incremental_setup_seconds=float(delta))
    if savings > 0:
        n = max(1, delta // savings + 1)
        return dict(result, status="durable_strict_saving", first_integer_with_durable_saving=n)
    if savings == 0 and delta < 0:
        return dict(result, status="durable_strict_saving", first_integer_with_durable_saving=1)
    if savings < 0 and delta < 0:
        bound = delta / savings  # N must be strictly less than this positive value.
        maximum = (bound.numerator - 1) // bound.denominator
        if maximum >= 1:
            return dict(result, status="temporary_only", last_integer_with_temporary_saving=maximum)
    return dict(result, status="no_strict_saving")


def summarize(ledger, timing):
    """Use a supplied independent benchmark summary; no workload multiplier invented."""
    if set(ledger) != set(CATEGORIES) or set(timing["by_category"]) != set(CATEGORIES):
        raise ValueError("the production cost report requires all ten classes")
    out = {}
    for cat in CATEGORIES:
        raw = ledger[cat]
        if not isinstance(raw, dict) or set(raw).difference((*METHODS, "shared")):
            raise ValueError("invalid category cost record")
        raw_shared = raw.get("shared", {})
        if not isinstance(raw_shared, dict):
            raise ValueError("invalid shared setup registry")
        registry = {k: _term(v, shared=True) for k, v in raw_shared.items()}
        deploy, query, results = {}, {}, {}
        for method in METHODS:
            deploy[method] = _deployment(raw.get(method, {}), registry)
            query[method] = _seconds(
                timing["by_category"][cat]["methods"][method]["mean_seconds"], positive=True
            )
            status, once = _sum(deploy[method])
            rows = {}
            for n in VOLUMES:
                total = None if once is None else once + n * query[method]
                rows[str(n)] = {
                    "total_seconds": None if total is None else float(total),
                    "amortized_seconds_per_object": None if total is None else float(total / n),
                }
            results[method] = {
                "setup_status": status,
                "setup_seconds": None if once is None else float(once),
                "query_seconds_per_object": float(query[method]),
                "unknown_charges": [
                    key[1] for key, (_, amount) in deploy[method].items() if amount is None
                ],
                "by_volume": rows,
            }
        out[cat] = {
            "methods": results,
            "c20_vs_b40": _comparison(deploy["C20"], deploy["B40"], query["C20"], query["B40"]),
        }
    return {
        "volumes_objects_per_class": list(VOLUMES), "by_category": out,
        "scope": "single method deployment with known class; model startup omitted as shared, "
                 "measured query includes actual reference transfer; null denotes unknown",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("charges", type=Path)
    p.add_argument("timing_summary", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    report = summarize(
        json.loads(args.charges.read_text(encoding="utf-8-sig")),
        json.loads(args.timing_summary.read_text(encoding="utf-8-sig")),
    )
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(content, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)


if __name__ == "__main__":
    main()
