"""Read-only cross-check of TASK-020 artifacts against pinned, sealed public tables.

Independent of the production section runners. No images, maps, private arrays,
bootstrap files, or experiment stage are touched. Counts are exact; rate and AP
comparisons use the registered absolute tolerance on the recorded scale.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import io
from itertools import combinations
from math import fsum, isfinite, sqrt
from pathlib import Path
import re

from . import pairing020 as p

TOL = 1e-10
CLASSES = p.CLASSES
AP_DELTAS = ("C20_minus_B_pp", "R20_minus_B_pp", "C20_minus_R20_pp")
PAIR_METHODS = ("P", "Bcal", "B40", "C20")
SEGMENTS = ("Bcal_minus_P", "B40_minus_Bcal", "C20_minus_B40", "C20_minus_P")
COUNTS = ("tp", "fp", "area")
SCOPES = ("all", "normal", "abnormal")
NEEDED = {
    "analysis.json", "inputs.json", "receipt.json", "design-groups.csv",
    "design-distributions.csv.gz", "design-fit-reconciliation.csv",
    "ap_points.csv", "ap_leave_one.csv", "ap_leave_two.csv",
    "transfer_summary.csv", "fp_decomposition.csv", "fp_objects.csv", "fp_views.csv",
}
LEDGER = "outputs.json"
HEX40 = re.compile(r"[a-f0-9]{40}")


def need(ok, what):
    if not ok:
        raise ValueError("TASK-020 independent audit: " + what)


def close(actual, expected, label):
    a, b = float(actual), float(expected)
    d = abs(a - b)
    need(isfinite(d) and d <= TOL, f"{label}, absolute error {d:.17g}")
    return d


def rows(raw):
    r = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    cols = r.fieldnames
    need(cols and len(set(cols)) == len(cols), "missing or duplicate CSV columns")
    out = list(r)
    need(out and all(None not in row and None not in row.values() for row in out),
         "empty or ragged CSV")
    return out


def unique(data, key):
    result = {}
    for row in data:
        k = key(row)
        need(k not in result, f"duplicate row key {k}")
        result[k] = row
    return result


def verified_outputs(path, required=NEEDED):
    path = Path(path)
    need(path.is_dir() and not path.is_symlink(), "expected a plain archive directory")
    all_paths = {q.name: q for q in path.iterdir()}
    need(LEDGER in all_paths and all(q.is_file() and not q.is_symlink() for q in all_paths.values()),
         "missing index, or non-regular / linked archive entries")
    manifest = p.parse(all_paths[LEDGER].read_bytes())
    need(isinstance(manifest, dict) and set(manifest) == set(all_paths) - {LEDGER}
         and set(required) <= set(manifest) and "failure.json" not in manifest,
         "output manifest inventory mismatch or incomplete run")
    content = {}
    for name, expected in manifest.items():
        data = all_paths[name].read_bytes()
        need(p.meta(data) == expected, "output byte count or checksum mismatch: " + name)
        content[name] = data
    return content


def ap_checks(content, src, result):
    source = unique(rows(src.bytes(p.E3 + "points.csv")), lambda r: (r["category"], r["method"]))
    need(set(source) == {(c, m) for c in CLASSES for m in p.METHODS}, "parent AP grid")
    classes = unique(rows(content["ap_points.csv"]), lambda r: r["category"])
    pairs = list(combinations(CLASSES, 2))
    one = unique(rows(content["ap_leave_one.csv"]), lambda r: r["omitted_category"])
    two = unique(rows(content["ap_leave_two.csv"]),
                 lambda r: (r["omitted_category_1"], r["omitted_category_2"]))
    need(tuple(classes) == CLASSES and tuple(one) == CLASSES and list(two) == pairs,
         "output AP class or exclusion inventory/order")

    def check_record(row, keep, tag):
        macro = {m: 100 * fsum(float(source[c, m]["AP"]) for c in keep) / len(keep)
                 for m in p.METHODS}
        deltas = {f"{m}_AP_pct": val for m, val in macro.items()}
        for k in row:
            if k.endswith("_pp"):
                left, right = k[:-3].split("_minus_")
                deltas[k] = macro[left] - macro[right]
        need(set(AP_DELTAS) <= row.keys() and set(deltas) <= row.keys(), "missing AP columns")
        for key, val in deltas.items():
            close(row[key], val, f"{tag} {key}")
        close(row[AP_DELTAS[0]], float(row[AP_DELTAS[1]]) + float(row[AP_DELTAS[2]]),
              f"{tag} AP telescoping identity")

    for c in CLASSES:
        check_record(classes[c], (c,), c)
        check_record(one[c], tuple(k for k in CLASSES if k != c), "omit " + c)
    for i, j in pairs:
        check_record(two[i, j], tuple(c for c in CLASSES if c not in (i, j)), f"omit {i}/{j}")
    check_record(result["macro"], CLASSES, "macro")
    for k in AP_DELTAS:
        for table, name in ((one, "leave_one_ranges_pp"), (two, "leave_two_ranges_pp")):
            vals = [float(row[k]) for row in table.values()]
            close(result[name][k][0], min(vals), name + " minimum")
            close(result[name][k][1], max(vals), name + " maximum")
        need(result["positive_classes"][k] == sum(float(row[k]) > 0 for row in classes.values()),
             "positive-class count " + k)
    hist = src.json(p.E3 + "summary.json")
    for k, historical in hist["comparisons"].items():
        key = "Cflip_minus_B_pp" if k == "Cflip-B" else f"C20_minus_{k}_pp"
        need(result["historical_ordinary_intervals_pp"][key] == historical,
             f"inconsistent historical AP interval: {key}")
    for k, name in (("CB", "B"), ("CB40", "B40"), ("CP", "P")):
        need(result["historical_adjusted_intervals_pp"][f"C20_minus_{name}_pp"] ==
             hist["main"][k]["adjusted"], "inconsistent adjusted AP interval " + k)
    return {"classes": len(classes), "leave_one": len(one), "leave_two": len(two),
            "C20_B_pp": result["macro"][AP_DELTAS[0]],
            "C20_R20_pp": result["macro"][AP_DELTAS[2]],
            "leave_two_C20_B_pp": result["leave_two_ranges_pp"][AP_DELTAS[0]]}


def signed(count):
    a, b, f, c = (count[k] for k in PAIR_METHODS)
    return dict(zip((*PAIR_METHODS, *SEGMENTS), (a, b, f, c, b-a, f-b, c-f, c-a), strict=True))


def fp_checks(content, src):
    class_fp = unique(rows(content["fp_decomposition.csv"]),
                      lambda r: (r["category"], r["population"], r["metric"]))
    item_fp = unique(rows(content["fp_objects.csv"]),
                     lambda r: (r["category"], int(r["object_index"])))
    view_fp = unique(rows(content["fp_views.csv"]),
                     lambda r: (r["category"], r["population"], r["metric"], int(r["view_index"])))
    fixed = unique(rows(src.bytes(p.E3 + "fixed.csv")), lambda r: (r["category"], r["method"]))
    need(set(class_fp) == {(c, s, k) for c in (*CLASSES, "ALL") for s in SCOPES for k in COUNTS}
         and set(view_fp) == {(*group, j) for group in class_fp for j in range(12)},
         "fixed-point group or view table key grid")
    by_class, by_view = defaultdict(Counter), defaultdict(Counter)
    object_count = Counter()
    position = set()
    for c in CLASSES:
        orig_obj = unique(rows(src.bytes(p.E3 + f"{c}-objects.csv")),
                          lambda r: (r["method"], int(r["identity"])))
        n = sum(m == "P" for m, _ in orig_obj)
        need(len(orig_obj) == n * len(p.METHODS) and
             set(orig_obj) == {(m, i) for m in p.METHODS for i in range(n)},
             f"{c}: original indexed object grid")
        source_views = unique(rows(src.bytes(p.E3 + f"{c}-views.csv")),
                              lambda r: (r["method"], int(r["identity"]), int(r["view"])))
        need(set(source_views) == {(*key, j) for key in orig_obj for j in range(12)},
             f"{c}: original indexed view grid")
        for i in range(n):
            lab = int(orig_obj["P", i]["label"])
            need(lab in (0, 1), f"{c}/{i}: unexpected label bit")
            scope = ("normal", "abnormal")[lab]
            object_count[scope] += 1
            position.add((c, i))
            got = item_fp[c, i]
            need(got["population"] == scope, f"{c}/{i}: fixed-point population")
            for k in COUNTS:
                out = {}
                for method in PAIR_METHODS:
                    m = "B" if method == "Bcal" else method
                    raw = orig_obj[m, i]
                    need(int(raw["label"]) == lab, f"{c}/{i}: object method labels")
                    val = int(raw[k])
                    out[method] = val
                    views = [int(source_views[m, i, j][k]) for j in range(12)]
                    need(0 <= min(views) and sum(views) == val, f"{c}/{i}: view rollup")
                    for s in (scope, "all"):
                        for cc in (c, "ALL"):
                            by_class[cc, s, k][method] += val
                            for j, vv in enumerate(views):
                                by_view[cc, s, k, j][method] += vv
                for field, value in signed(out).items():
                    need(int(got[f"{k}_{field}"]) == value, f"{c}/{i}: object {k}/{field}")
        for m in PAIR_METHODS:
            for k in COUNTS:
                need(int(fixed[c, m][k]) == by_class[c, "all", k][m],
                     f"{c}/{m}: raw fixed table {k}")
    need(set(item_fp) == position and object_count == {"normal": 200, "abnormal": 499},
         "fixed-point object coverage")
    for got, actual in ((class_fp, by_class), (view_fp, by_view)):
        for group, row in got.items():
            for field, value in signed(actual[group]).items():
                need(int(row[field]) == value, f"{group}: {field} mismatch")
    fp = signed(by_class["ALL", "all", "fp"])
    tp = signed(by_class["ALL", "all", "tp"])
    area = signed(by_class["ALL", "all", "area"])
    need(all(fp[k] + tp[k] == area[k] for k in fp), "global area identity")
    need(tuple(fp[k] for k in SEGMENTS) == (337209, 76536, -6522, 407223)
         and tuple(tp[k] for k in SEGMENTS) == (-131, 202, -7, 64), "prelisted signed deltas")
    normal = signed(by_class["ALL", "normal", "fp"])["C20_minus_P"]
    abnormal = signed(by_class["ALL", "abnormal", "fp"])["C20_minus_P"]
    need((normal, abnormal) == (4734, 402489), "prelisted FP population split")
    object_deltas = sorted((int(r["fp_C20_minus_P"]) for r in item_fp.values()), reverse=True)
    count_pos = sum(d > 0 for d in object_deltas)
    count_neg = sum(d < 0 for d in object_deltas)
    pos = sum(d for d in object_deltas if d > 0)
    neg = sum(d for d in object_deltas if d < 0)
    need(pos + neg == fp["C20_minus_P"], "sign concentration sums")
    return {"group_rows": len(class_fp), "view_rows": len(view_fp), "object_rows": len(item_fp),
            "global_fp_segments_plus_net": [fp[k] for k in SEGMENTS],
            "global_tp_segments_plus_net": [tp[k] for k in SEGMENTS],
            "normal_abnormal_fp_change": [normal, abnormal],
            "counts_positive_zero_negative": [count_pos, len(object_deltas)-count_pos-count_neg,
                                               count_neg],
            "net_positive_negative_pixels": [pos, neg],
            "top_positive_shares": [sum(object_deltas[:min(k, count_pos)]) / pos for k in (1, 5, 10)]}


def q_int(costs, positive):
    """Squared norm numerator over a common exact binary denominator."""
    positive = set(positive)
    return 2 * sum(v for (i, j), v in costs.items() if (i in positive) != (j in positive)) - sum(costs.values())


def p95(data):
    idx = .95 * (len(data) - 1)
    lo = int(idx)
    left = sorted(data)
    return left[lo] + (idx - lo) * (left[min(lo+1, len(left)-1)] - left[lo])


def design_checks(content, source, result):
    groups = unique(rows(content["design-groups.csv"]), lambda r: (r["category"], int(r["view"])))
    distribution = defaultdict(list)
    for row in rows(gzip.decompress(content["design-distributions.csv.gz"])):
        distribution[row["category"], int(row["view"]), row["distribution"]].append(row)
    fit = unique(rows(content["design-fit-reconciliation.csv"]),
                 lambda r: (r["category"], int(r["view"]), r["metric"]))
    check_keys = ("E_C", "E_R", "E_H", "E_V", "C20", "H20", "V20", "R20", "Cflip")
    fit_keys = set()
    want = [(c, v) for c in CLASSES for v in range(12)]
    need(list(groups) == want
         and set(distribution) == {(*k, name) for k in want for name in ("paired", "balanced")},
         "design group key grid or ordering")
    balanced = set(combinations(range(1, 11), 5))
    slices = source.json(p.NORMAL + "fit/slices.json")
    total_atoms = 0
    for c in CLASSES:
        definitions = source.json(p.NORMAL + f"fit/{c}.json")
        measurements = defaultdict(list)
        for row in rows(source.bytes(p.NORMAL + f"fit/{c}-errors.csv")):
            measurements[int(row["view"])].append(row)
        for v in range(12):
            archived = definitions[str(v)]["C"]
            edges = [tuple(e) for e in archived["edges"]]
            ratios = [float(d).as_integer_ratio() for d in archived["costs"]]
            common = max(den for _, den in ratios)
            scaled = {edge: num*(common//den) for edge, (num, den) in zip(edges, ratios, strict=True)}
            pairs = [tuple(x) for x in archived["pairs"]]
            q = {pos: q_int(scaled, pos) for pos in balanced}
            paired = {pos for pos in balanced if all((a in pos) != (b in pos) for a, b in pairs)}
            row = groups[c, v]
            stats = {}
            for name, allowed in (("paired", paired), ("balanced", balanced)):
                got = distribution[c, v, name]
                need([int(x["atom"]) for x in got] == list(range(len(allowed))) and
                     {tuple(map(int, x["positive_lamps"].split())) for x in got} == allowed,
                     f"{c}/{v}: wrong design atoms")
                for x in got:
                    pos = tuple(map(int, x["positive_lamps"].split()))
                    close(x["q"], q[pos]/(100*common), f"{c}/{v}/{pos}: exact Q")
                values = [q[pos]/(100*common) for pos in allowed]
                mean = fsum(values) / len(values)
                sd = sqrt(fsum((x - mean)**2 for x in values) / len(values))
                for metric, val in (("mean", mean), ("sd", sd), ("p95", p95(values)), ("max", max(values))):
                    close(row[name + "_" + metric], val, f"{c}/{v}: design {name} {metric}")
                stats[name] = sorted(q[pos] for pos in allowed)
                total_atoms += len(values)
                if name == "paired":
                    close(row["paired_variance_analytic"], sd**2, f"{c}/{v}: design variance")
            pr, br = stats["paired"], stats["balanced"]
            counts = Counter()
            for x in pr:
                b, e = bisect_left(br, x), bisect_right(br, x)
                counts["win"] += len(br) - e
                counts["tie"] += e - b
                counts["loss"] += b
            for k, val in counts.items():
                need(int(row[f"paired_{k}_count"]) == val, f"{c}/{v}: {k} count")
                close(row[f"paired_{k}_prob"], val/(32*252), f"{c}/{v}: {k} probability")
            need(int(row["shared_worst"]) == (pr[-1] == br[-1]), f"{c}/{v}: shared worst")
            for method, expected_sample in (("C20", pr), ("R20", br)):
                pos = tuple(lamp for lamp, phase in slices[c][str(v)][method] if phase == "O")
                val = q[pos]
                close(row["frozen_" + method], val/(100*common), f"{c}/{v}: frozen {method}")
                b, e = bisect_left(expected_sample, val), bisect_right(expected_sample, val)
                need([int(row[f"frozen_{method}_rank_{k}"]) for k in ("below", "equal", "above")]
                     == [b, e-b, len(expected_sample)-e], f"{c}/{v}: exact frozen rank")
            # Re-evaluate each group average from observed independent object rows.
            check = measurements[v]
            need(len(check) == 18 and [int(q["index"]) for q in check] == list(range(18)),
                 f"{c}/{v}: fit object coverage")
            for k in check_keys:
                key = (c, v, k)
                fit_keys.add(key)
                rec = fit[key]
                observed = fsum(float(q[k]) for q in check)/18
                need(int(rec["n"]) == 18, f"{key}: fit denominator")
                close(rec["observed"], observed, f"{key}: fit observed from object rows")
                close(rec["expected"], observed, f"{key}: fit identity")
                close(rec["abs_difference"], abs(float(rec["observed"])-float(rec["expected"])),
                      f"{key}: fit row residual")
    need(set(fit) == fit_keys and result["groups"] == len(groups) and
         result["distribution_rows"] == total_atoms, "design summary or fit row coverage")
    mean = {}
    for name in ("paired_mean", "balanced_mean", "paired_win_prob", "paired_tie_prob", "paired_loss_prob"):
        mean[name] = fsum(float(v[name]) for v in groups.values()) / len(groups)
        close(mean[name], result["average_of_group_statistics"][name], "design macro " + name)
    close(result["paired_to_balanced_mean"], mean["paired_mean"]/mean["balanced_mean"],
          "group design mean ratio")
    return {"groups": len(groups), "distribution_atoms": total_atoms, "fit_cells": len(fit),
            "ratio_of_group_mean_errors": result["paired_to_balanced_mean"]}


def transfer_checks(content, source, result):
    obs = unique(rows(content["transfer_summary.csv"]), lambda r: (r["stage"], r["subset"], r["metric"]))
    hist = source.json(p.E3 + "summary.json")
    archived = {"ER": "E_C/E_R", "EHV": "E_C/[(E_H+E_V)/2]", "MB": "M_C/M_B"}
    for name, metric in archived.items():
        v = result["transfer"]["e3"]["all"][metric]
        got = obs["e3", "all", metric]
        for k, expected in zip(("point", "lo95", "hi95"), hist["main"][name]["ordinary"], strict=True):
            close(v[k], expected, f"historical {name} ordinary {k}")
            close(got[k], expected, f"historical {name} CSV {k}")
        for x, y in zip(v["adjusted"], hist["main"][name]["adjusted"], strict=True):
            close(x, y, f"historical {name} adjusted")
    return {"historical_mechanism_matches": len(archived),
            "checks_reimplemented": "historical interval point/endpoint parity, not pixel scoring"}


def audit(archive):
    content = verified_outputs(archive)
    receipt = p.parse(content["receipt.json"])
    env = receipt["environment"]
    producer = env["git_producer"]
    need(isinstance(producer, str) and HEX40.fullmatch(producer), "non-canonical producer SHA")
    need(receipt["status"] == "COMPLETE_RETROSPECTIVE" and receipt["new_historical_attempts"] == 0
         and receipt["decision_override"] is False and receipt["metric_rescoring"] is False
         and receipt["external_experimental_download_bytes"] == 0 and env["device"] == "cpu"
         and env["git_dirty_at_start"] is False, "receipt scope, device or worktree status")
    f = p.freeze(producer)
    provenance = p.parse(content["inputs.json"])
    need(provenance["parent"] == p.PARENT, "parent commit")
    seen = provenance["actual_read"]
    need(isinstance(seen, dict) and set(seen) <= set(f["inputs"]), "input declaration mismatch")
    src = p.Source(f["inputs"])
    seal = p.sealed(src)
    need(seal == provenance["seal_audit"], "seal audit receipt drift")
    for path, expected in seen.items():
        need(p.meta(src.bytes(path)) == expected, "input byte count or checksum mismatch: " + path)
    r = p.parse(content["analysis.json"])
    need(set(r) == p.OUTPUTS, "missing analysis section")
    ap = ap_checks(content, src, r["transfer"]["ap"])
    fp = fp_checks(content, src)
    design = design_checks(content, src, r["design"])
    transfer = transfer_checks(content, src, r["transfer"])
    need(set(src.used) == set(seen), "required input missing from recorded reads")
    figs = [name for name in content if name.endswith(".svg")]
    need(len(figs) >= 3 and all(b"<svg" in content[name] and b"<image" not in content[name] for name in figs),
         "missing plot or non-vector image")
    return {"status": "PASS", "producer": producer, "parent": p.PARENT,
            "verified_outputs": len(content), "verified_inputs": len(seen), "vector_figures": len(figs),
            "ap": ap, "false_positive": fp, "design": design, "transfer": transfer,
            "historical_e3_attempts": seal["historical_e3_attempts"], "new_historical_attempts": 0}
