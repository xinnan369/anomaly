"""Independent public-table audit for TASK-021 (no model, RGB, cache, or old runner)."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics
import subprocess

import numpy as np

PARENT = "b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
CLASSES = tuple("Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split())
METHODS = ("A", "B", "P", "C20", "B40")
N = {c: 5 if c == "Dice" else 6 for c in CLASSES}
FIELDS = ("category", "ordinal", "round", "position", "method", "seconds", "reads", "encoded")
FIT = "results/complementary_phases/normal-v1/fit"
ASSIGNMENTS = "results/multi_illumination_residual/assignments.csv"
AREAS = (1024, 992, 992, 961)
DRAWS = 10000


def require(ok, message):
    if not ok:
        raise ValueError("AUDIT: " + message)


def equal_num(a, b):
    return type(a) in (float, int) and math.isfinite(a) and math.isclose(
        a, b, abs_tol=2e-12, rel_tol=2e-12)


def public_blob(repo, p):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{PARENT}:{p}"], stderr=subprocess.DEVNULL)


def read_plan(repo):
    assignments = list(csv.DictReader(io.StringIO(public_blob(repo, ASSIGNMENTS).decode())))
    slices = public_blob(repo, FIT + "/slices.json")
    seal = json.loads(public_blob(repo, FIT + "/seal.json"))
    require(sha256(slices).hexdigest() == seal["outputs"]["slices.json"], "unsealed C20 plan")
    cuts = json.loads(slices)
    group = {}
    for row in assignments:
        if row["method"] == "M234":
            key = (row["category"], int(row["view_index"]), row["phase"])
            require(key not in group, "duplicated M234 plan phase")
            group[key] = [int(x) - 1 for x in row["lamps"].split()]
    require(len(group) == 360 and set(cuts) == set(CLASSES), "incomplete frozen plan")
    out = {}
    for c in CLASSES:
        for j in range(12):
            lamps = list(range(10))
            b = [lamps] + [group[c, j, p] for p in "hvd"]
            require([len(x) for x in b] == [10, 3, 3, 4] and
                    sorted(l for seq in b[1:] for l in seq) == lamps, "wrong M234 quota")
            selected = cuts[c][str(j)]["C20"]
            require(len(selected) == 20 and len({tuple(x) for x in selected}) == 20
                    and all(1 <= l <= 10 and p in "OHVD" and len(p) == 1 for l, p in selected),
                    "invalid C20 selection")
            cs = [[l - 1 for l, p in selected if p == q] for q in "OHVD"]
            require(all(len(x) == 5 and x == sorted(x) for x in cs) and
                    all({p for p, ll in enumerate(cs) if l in ll} in ({0, 3}, {1, 2}) for l in lamps),
                    "C20 canonical order or balance")
            a = [lamps, [], [], []]
            out[c, j] = {"A": a, "B": b, "P": b, "C20": cs, "B40": [lamps] * 4}
    return out


def position_sequence():
    rng = np.random.Generator(np.random.PCG64(420210))
    for c in CLASSES:
        for i in range(N[c]):
            sequence = [METHODS[k] for k in rng.permutation(5)]
            for r in range(5):
                for p, m in enumerate(sequence):
                    yield c, i, r, p, m
                sequence = sequence[1:] + sequence[:1]


def npy_bytes(k, p):
    h, w = ((32, 32), (32, 31), (31, 32), (31, 31))[p]
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {
        "descr": "<f2", "fortran_order": False, "shape": (18, k, h, w, 768)})
    return 18 * k * AREAS[p] * 768 * 2 + buf.tell()


def expect_trace(plan, c, m):
    key = [[j, p, lamps] for j in range(12)
           for p, lamps in enumerate(plan[c, j][m]) if lamps]
    return {
        "reads": 120,
        "encoded": sum(len(ll) for _, _, ll in key),
        "batch_shapes": [[len(ll), 3, 448, 448] for _, _, ll in key],
        "ordered_keys_sha256": sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest(),
        "referenced_bytes": sum(npy_bytes(len(ll), p) for _, p, ll in key),
    }


def read_rows(rows, budgets, plans):
    require(set(budgets) == set(CLASSES), "budget category keys")
    require(all(len(budgets[c]) == N[c] * 25 for c in CLASSES), "budget row counts")
    by = {(c, i, m): {} for c in CLASSES for i in range(N[c]) for m in METHODS}
    traces = {(c, m): expect_trace(plans, c, m) for c in CLASSES for m in METHODS}
    count = 0
    walked = dict.fromkeys(CLASSES, 0)
    reader = iter(rows)
    for c, i, r, p, m in position_sequence():
        row = next(reader, None)
        require(row is not None and set(row) == set(FIELDS), "missing or malformed timing row")
        actual = (row["category"], row["ordinal"], row["round"], row["position"], row["method"])
        require(actual == (c, str(i), str(r), str(p), m), "order or identity mismatch")
        b = budgets[c][walked[c]]
        expected = traces[c, m]
        require(all(b.get(k) == v for k, v in expected.items()), "budget or frozen phase trace mismatch")
        require(row["encoded"] == str(expected["encoded"]) and row["reads"] == "120",
                "timing row contradicts actual trace")
        require(all(type(b.get(s)) is int and b[s] >= 0 for s in ("allocated", "reserved", "host_rss"))
                and b["reserved"] >= b["allocated"] and b["host_rss"] > 0, "impossible memory counters")
        t = float(row["seconds"])
        require(math.isfinite(t) and t > 0 and r not in by[c, i, m], "invalid elapsed or duplicate repeat")
        by[c, i, m][r] = t
        walked[c] += 1
        count += 1
    require(next(reader, None) is None and count == 1475 and all(len(v) == 5 for v in by.values()),
            "extra/excluded timing row or missing repeat")
    return by


def reduce_statistics(by):
    values = {c: [[statistics.median(by[c, i, m].values()) for m in METHODS]
                  for i in range(N[c])] for c in CLASSES}
    class_means = {c: [statistics.fmean(col) for col in zip(*values[c])] for c in CLASSES}
    means = [statistics.fmean(col) for col in zip(*class_means.values())]
    saving = 100 * (1 - means[3] / means[4])
    rng = np.random.Generator(np.random.PCG64(420211))
    bs = np.zeros((DRAWS, 5), dtype=np.float64)
    for c, a in values.items():
        # Frequency weights independently reduce each whole-object paired draw,
        # rather than using the producer's indexed repeats/median path.
        draws = rng.integers(0, N[c], size=(DRAWS, N[c]))
        mass = np.column_stack([(draws == i).sum(axis=1) for i in range(N[c])])
        bs += mass @ np.asarray(a, dtype=np.float64) / N[c]
    seq = np.sort(100 * (1 - bs[:, 3] / bs[:, 4]))
    def linear(q):
        ix = q * (len(seq) - 1)
        lo = int(ix)
        return float(seq[lo] + (ix - lo) * (seq[lo + 1] - seq[lo]))
    ci = [linear(q) for q in (0.025, 0.975)]
    cats = {}
    for c in CLASSES:
        cm = class_means[c]
        other = [statistics.fmean(class_means[z][k] for z in CLASSES if z != c)
                 for k in (3, 4)]
        cats[c] = {
            "saving_pct": 100 * (1 - cm[3] / cm[4]), "c20_faster": cm[3] < cm[4],
            "leave_this_category_out_saving_pct": 100 * (1 - other[0] / other[1]),
        }
    return {
        "saving_pct_c20_vs_b40": saving, "speedup_b40_over_c20": means[4] / means[3],
        "saving_pct_paired_ci95": ci, "ci_lower_meets_30pct": bool(ci[0] >= 30),
        "stable_saving_evidence": bool(ci[0] > 0), "valid_objects": sum(N.values()),
        "valid_timing_rows": 1475,
        "decision": "ENGINEERING_POINT_TARGET_" + ("MET" if saving >= 30 else "NOT_MET"),
        "class_means": class_means, "macro_means": means, "by_category": cats,
    }


def compare_claim(actual, claimed):
    for k in ("valid_objects", "valid_timing_rows", "decision", "ci_lower_meets_30pct",
              "stable_saving_evidence"):
        require(type(actual[k]) is type(claimed[k]) and actual[k] == claimed[k],
                "claim disagree: " + k)
    require(claimed["method_order"] == list(METHODS)
            and [claimed[x] for x in ("order_seed", "bootstrap_seed", "bootstrap_draws")]
            == [420210, 420211, DRAWS], "reported method/seed mismatch")
    for k in ("saving_pct_c20_vs_b40", "speedup_b40_over_c20"):
        require(equal_num(claimed[k], actual[k]), "point estimate disagree: " + k)
    a, b = actual["saving_pct_paired_ci95"], claimed["saving_pct_paired_ci95"]
    require(type(b) is list and len(b) == 2 and all(equal_num(x, y) for x, y in zip(b, a)),
            "paired confidence interval disagrees")
    for c in CLASSES:
        got = claimed["by_category"][c]
        for k, v in actual["by_category"][c].items():
            require((type(got[k]) is bool and got[k] == v) if type(v) is bool
                    else equal_num(got[k], v), "class or leave-one claim disagrees")
        for m, y in zip(METHODS, actual["class_means"][c]):
            require(equal_num(got["methods"][m]["mean_seconds"], y), "class mean disagrees")
    for m, y in zip(METHODS, actual["macro_means"]):
        row = claimed["overall"][m]
        require(equal_num(row["mean_seconds"], y) and
                equal_num(row["serial_objects_per_second"], 1 / y) and
                equal_num(row["mean_seconds_per_view_equivalent"], y / 12),
                "seconds/throughput denominator disagrees")


def audit(repo, directory):
    plan = read_plan(repo)
    names = ("latency.csv", "budgets.json", "timings.json")
    raw = {n: (directory / n).read_bytes() for n in names}
    csv_rows = csv.DictReader(io.StringIO(raw[names[0]].decode("utf-8")))
    require(tuple(csv_rows.fieldnames) == FIELDS, "invalid CSV header")
    by = read_rows(csv_rows, json.loads(raw[names[1]]), plan)
    actual = reduce_statistics(by)
    compare_claim(actual, json.loads(raw[names[2]]))
    return {"status": "PASS", "inputs_sha256": {n: sha256(b).hexdigest() for n, b in raw.items()},
            "paired_statistics": actual, "schedule_rows_verified": 1475,
            "scope": "Public recorded execution budget and class-stratified paired latency only; no hardware or private-asset replay."}


def self_test(repo):
    plan = read_plan(repo)
    budgets = {c: [] for c in CLASSES}
    rows = []
    for c, i, r, p, m in position_sequence():
        trace = expect_trace(plan, c, m)
        budgets[c].append(dict(trace, allocated=4, reserved=8, host_rss=16))
        seconds = {"A": 2, "B": 5, "P": 6, "C20": 7, "B40": 10}[m]
        rows.append(dict(zip(FIELDS, map(str, (c, i, r, p, m, seconds, 120, trace["encoded"])))))
    first = read_rows(rows, budgets, plan)
    s = reduce_statistics(first)
    require(abs(s["saving_pct_c20_vs_b40"] - 30) < 1e-12 and
            all(abs(x - 30) < 1e-12 for x in s["saving_pct_paired_ci95"]), "known ratio fixture")
    d = budgets["Bird"][0]
    old = d["ordered_keys_sha256"]
    d["ordered_keys_sha256"] = "0" * 64
    try:
        read_rows(rows, budgets, plan)
    except ValueError as e:
        require("frozen phase trace" in str(e), "wrong reason for mutation failure")
    else:
        raise AssertionError("phase mutation was not detected")
    d["ordered_keys_sha256"] = old
    for wrong in (rows[:-1], rows + rows[:1], rows[1:] + rows[:1]):
        try:
            read_rows(wrong, budgets, plan)
        except ValueError:
            pass
        else:
            raise AssertionError("missing, extra or disordered row was accepted")
    return {"status": "PASS", "synthetic_only": True, "fixed_known_ratio": 30, "mutation_checks": 4}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--self-test", action="store_true")
    x = p.parse_args()
    if x.self_test == (x.directory is not None):
        p.error("choose either the public table directory or --self-test")
    result = self_test(x.repo) if x.self_test else audit(x.repo, x.directory)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
