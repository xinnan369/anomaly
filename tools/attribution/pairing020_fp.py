"""TASK-020 fixed-point and matched-recall audit, using only sealed public tables.

Fixed-area differences are signed *counts*, not pixel-set overlaps, and are
descriptive at heterogeneous frozen thresholds. One resampled object carries
all its views and methods. No tuning, per-pixel scoring, or private data I/O.
"""
from __future__ import annotations

import csv
import io
import json
import math

import numpy as np


ROOT = "results/complementary_phases/e3-v1"
CUTS = "results/complementary_phases/normal-v1/calibration/thresholds.json"
CLASSES = ("Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube")
METHODS = ("A", "B", "P", "B40", "C20", "R20", "D20", "H20", "V20", "Cflip")
FIXED_METHODS = ("A", "Bcal", "B", *METHODS[2:])
CHAIN = ("P", "Bcal", "B40", "C20")
PAIRS = tuple(zip(CHAIN[1:], CHAIN[:-1])) + (("C20", "P"),)
SEGMENTS = tuple(f"{r}_minus_{l}" for r, l in PAIRS)
METRICS = ("fp", "tp", "area")
GROUPS = ((0, 0), (1, 3), (4, 6), (7, 10), (0, 3))
NVIEW = 12
VIEW_PIXELS = 224 * 224
OBJECT_PIXELS = NVIEW * VIEW_PIXELS
NBOOT = 10000
SCOPES = (("all", None), ("normal", 0), ("abnormal", 1))
KNOWN = {
    "fp": (337209, 76536, -6522, 407223),
    "tp": (-131, 202, -7, 64),
    "area": (337078, 76738, -6529, 407287),
}
INPUT_PATHS = (CUTS,) + tuple(
    f"{ROOT}/{name}" for name in
    ("fixed.csv", "points.csv", "groups.csv", "summary.json",
     *(f"{c}-{suffix}" for c in CLASSES for suffix in
       ("objects.csv", "views.csv", "near.csv", "lamps.csv", "diagnostics.json", "score.json")))
)


def need(ok, why):
    if not ok:
        raise ValueError(f"TASK-020 fixed-point audit: {why}")


def raw_method(name):
    return "B" if name == "Bcal" else name


def fixed_method(name):
    return "Bcal" if name == "B" else name


def csv_rows(src, name):
    reader = csv.DictReader(io.StringIO(src.bytes(f"{ROOT}/{name}").decode("utf-8")))
    need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
         f"{name} missing/duplicate columns")
    rows = list(reader)
    need(rows and all(None not in r and None not in r.values() for r in rows),
         f"{name} missing/extra values")
    return rows


def json_value(src, name):
    return json.loads(src.bytes(f"{ROOT}/{name}"))


def keyed(rows, keys, order, label):
    """Require both precise coverage and serialized ordering."""
    actual = [tuple(r[k] for k in keys) for r in rows]
    need(actual == list(order), f"{label} wrong order/coverage")
    return dict(zip(actual, rows, strict=True))


def write(out, name, rows):
    need(bool(rows), f"empty output {name}")
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def frac(n, d):
    return float(n) / float(d) if d else None


def different(a, b, why, tol=1e-10):
    need(a is not None and b is not None and math.isclose(a, b, rel_tol=0, abs_tol=tol), why)


def diff_counts(counts):
    d = {name: int(counts[name]) for name in CHAIN}
    d.update({key: d[r] - d[l] for key, (r, l) in zip(SEGMENTS, PAIRS, strict=True)})
    need(sum(d[k] for k in SEGMENTS[:-1]) == d[SEGMENTS[-1]], "signed difference identity")
    return d


def category_tables(src, c, fixed, points):
    scores = json_value(src, f"{c}-score.json")
    pop = scores["population"]
    n = int(pop["n"])
    need(pop["category"] == c and n == pop["normal"] + pop["abnormal"]
         and pop["views"] == n * NVIEW, f"{c} population")
    objects = csv_rows(src, f"{c}-objects.csv")
    views = csv_rows(src, f"{c}-views.csv")
    obj_order = [(c, k, str(i)) for k in METHODS for i in range(n)]
    view_order = [(cat, k, i, str(j)) for cat, k, i in obj_order for j in range(NVIEW)]
    keyed(objects, ("category", "method", "identity"), obj_order, f"{c} objects")
    keyed(views, ("category", "method", "identity", "view"), view_order, f"{c} views")
    label, gate, positive, regions, tiny = [], [], [], [], []
    for a in objects[:n]:
        label.append(int(a["label"]))
        need(a["gate"] in ("True", "False"), f"{c} gate value")
        gate.append(a["gate"] == "True")
        positive.append(int(a["positive"]))
        regions.append(int(a["regions"]))
        tiny.append(int(a["tiny"]))
    need(set(label) == {0, 1} and label.count(0) == pop["normal"]
         and sum(positive) == pop["positive"] and sum(regions) == pop["regions"]
         and sum(tiny) == pop["tiny"], f"{c} population totals")
    y, g, pos, reg, tiny_n = map(np.asarray, (label, gate, positive, regions, tiny))
    need(np.all((0 <= pos) & (pos <= OBJECT_PIXELS) & (0 <= tiny_n) & (tiny_n <= reg))
         and not (pos[~y.astype(bool)]).any()
         and not reg[~y.astype(bool)].any()
         and int(g[y == 0].sum()) == pop["fp"] and int((~g[y == 1]).sum()) == pop["fn"],
         f"{c} population gate/positive bounds")
    object_data, view_data = {}, {}
    for j, k in enumerate(METHODS):
        values = {name: [] for name in (*METRICS, "domains", "pro_sum", "tiny_sum")}
        by_view = {name: [] for name in METRICS}
        for i, a in enumerate(objects[j*n:(j+1)*n]):
            need(int(a["label"]) == y[i] and a["gate"] == str(bool(g[i]))
                 and int(a["positive"]) == pos[i] and int(a["regions"]) == reg[i]
                 and int(a["tiny"]) == tiny_n[i], f"{c} mismatched object metadata {k}/{i}")
            slice0 = (j*n+i) * NVIEW
            block = views[slice0:slice0+NVIEW]
            view_cols = {m: [int(v[m]) for v in block] for m in (
                *METRICS, "domains", "max_domain", "edge")}
            for vals in zip(*(view_cols[m] for m in ("tp", "fp", "area", "domains", "max_domain", "edge"))):
                tp, fp, area, domains, max_domain, edge = vals
                need(0 <= tp <= area <= VIEW_PIXELS and tp + fp == area
                     and 0 <= domains <= area and 0 <= max_domain <= area and 0 <= edge <= area,
                     f"{c} view count bounds {k}/{i}")
            for m in (*METRICS, "domains", "edge"):
                need(int(a[m]) == sum(view_cols[m]), f"{c} broken view sum {k}/{i}/{m}")
            need(int(a["max_domain"]) == max(view_cols["max_domain"])
                 and int(a["views"]) == sum(v > 0 for v in view_cols["area"]),
                 f"{c} broken view maximum/alarms {k}/{i}")
            tp, fp = int(a["tp"]), int(a["fp"])
            need(0 <= tp <= pos[i] and 0 <= fp <= OBJECT_PIXELS - pos[i],
                 f"{c} object count bounds {k}/{i}")
            pro, t = float(a["pro_sum"]), float(a["tiny_sum"])
            need(math.isfinite(pro) and math.isfinite(t) and 0 <= t <= tiny_n[i]
                 and t <= pro <= reg[i], f"{c} region coverage bounds {k}/{i}")
            for m in values:
                values[m].append(float(a[m]) if m.endswith("_sum") else int(a[m]))
            for m in by_view:
                by_view[m].append(view_cols[m])
        object_data[fixed_method(k)] = {m: np.asarray(v) for m, v in values.items()}
        view_data[fixed_method(k)] = {m: np.asarray(v) for m, v in by_view.items()}
        f = fixed[c, fixed_method(k)]
        for m in METRICS:
            need(int(f[m]) == sum(values[m]), f"{c} fixed count {k}/{m}")
        for m, value in (("normal_area", sum(object_data[fixed_method(k)]["area"][y == 0])),
                         ("normal_domains", sum(object_data[fixed_method(k)]["domains"][y == 0])),
                         ("normal_alarmed", sum(object_data[fixed_method(k)]["area"][y == 0] > 0)),
                         ("gate_fn", pop["fn"]), ("gate_fn_positive", sum(pos[(y == 1) & ~g])),
                         ("gate_fn_tp", sum(object_data[fixed_method(k)]["tp"][(y == 1) & ~g]))):
            need(int(f[m]) == value, f"{c} fixed normal/gate {k}/{m}")
        for metric, value in (("recall", frac(sum(values["tp"]), sum(pos))),
                              ("PRO", frac(sum(values["pro_sum"]), sum(reg))),
                              ("tiny", frac(sum(values["tiny_sum"]), sum(tiny_n)))):
            different(value, float(points[c, k][metric]), f"{c} points {k}/{metric}")
            different(value, scores["metrics"][k][metric]["point"], f"{c} score {k}/{metric}")
    return dict(n=n, labels=y, gate=g, positive=pos, regions=reg, tiny=tiny_n,
                objects=object_data, views=view_data)


def validate_diagnostics(src, c, f, groups, pop, cuts):
    ds = json_value(src, f"{c}-diagnostics.json")
    ds = keyed(ds, ("category", "method"), ((c, m) for m in METHODS), f"{c} diagnostics")
    lamps = keyed(csv_rows(src, f"{c}-lamps.csv"), ("method", "lo"),
                  ((m, str(lo)) for m in METHODS for lo, _ in GROUPS[:-1]), f"{c} lamps")
    lamp_positive = {}
    for m in METHODS:
        d = ds[c, m]
        j = f[c, m]  # B here is genuinely its original threshold; other counts as in object table.
        need(math.isfinite(d["threshold"]) and d["threshold"] == cuts[m],
             f"{c} diagnostics threshold {m}")
        for k in (*METRICS, "rejected_positive", "rejected_tp"):
            field = {"rejected_positive": "gate_fn_positive", "rejected_tp": "gate_fn_tp"}.get(k, k)
            need(d[k] == int(j[field]), f"{c} diagnostic count {m}/{k}")
        need(d["new_P"] - d["cleared_P"] == int(j["area_minus_P"]), f"{c} diagnostic area delta")
        # The lamp table is evaluated at Bcal when called B: do not use raw B TP.
        ff = f[c, fixed_method(m)]
        for lo, hi in GROUPS:
            u = groups[c, m, str(lo), str(hi)]
            ls = [lamps[m, str(l)] for l, _ in GROUPS[:-1] if lo <= l <= hi]
            np_, tp = (sum(int(r[k]) for r in ls) for k in ("positive", "tp"))
            need(0 <= tp <= np_ and np_ == int(u["positive"]) and tp == int(u["tp"]),
                 f"{c} group reconciliation {m}/{lo}/{hi}")
            if m == "A":
                lamp_positive[lo, hi] = np_
            else:
                need(lamp_positive[lo, hi] == np_, f"{c} group population {m}/{lo}/{hi}")
            if (lo, hi) == (0, 3):
                need(d["low_positive"] == np_ and (m == "B" or d["low_tp"] == tp),
                     f"{c} low-lamp diagnostics {m}")
        need(sum(lamp_positive[k] for k in GROUPS[:-1]) == sum(pop["positive"]),
             f"{c} lamp positive total")
        need(sum(int(lamps[m, str(lo)]["tp"]) for lo, _ in GROUPS[:-1]) == int(ff["tp"]),
             f"{c} lamp TP total {m}")
        if m == "B":
            need(0 <= d["low_tp"] <= d["low_positive"], f"{c} raw B low-lamp bounds")
    return ds


def near_table(src, records):
    targets = (0.5, 0.75, 0.9)
    radii = (7, 14)
    result, index = [], {}
    for c in CLASSES:
        rows = csv_rows(src, f"{c}-near.csv")
        nearby = keyed(rows, ("category", "method", "target", "radius"),
                       ((c, m, str(t), str(r)) for m in METHODS for t in targets for r in radii),
                       f"{c} near")
        positives = int(records[c]["positive"].sum())
        all_negative = records[c]["n"] * OBJECT_PIXELS - positives
        base_den = {r: int(nearby[c, "P", "0.5", str(r)]["denominator"]) for r in radii}
        need(0 <= base_den[7] <= base_den[14] <= all_negative, f"{c} near denominator bounds")
        for m in METHODS:
            last_cut, last_recall = math.inf, 0
            for t in targets:
                for r in radii:
                    z = nearby[c, m, str(t), str(r)]
                    cut, recall = float(z["cut"]), float(z["recall"])
                    hit, den = int(z["near"]), int(z["denominator"])
                    need(math.isfinite(cut) and cut <= last_cut and t <= recall <= 1
                         and recall >= last_recall and 0 <= hit <= den and den == base_den[r],
                         f"{c} matched-recall count/ordering {m}/{t}/{r}")
                    fpr = frac(hit, den)
                    if fpr is None:
                        need(z["near_fpr"] == "", f"{c} false near value at zero denominator")
                    else:
                        different(fpr, float(z["near_fpr"]), f"{c} near FPR {m}/{t}/{r}")
                    tp = round(recall * positives)
                    different(frac(tp, positives), recall, f"{c} near integer recall {m}/{t}/{r}")
                    if r != radii[0]:
                        prev = index[c, m, t, radii[0]]
                        need(prev["cut"] == cut and prev["recall"] == recall
                             and prev["near_fp"] <= hit, f"{c} matched threshold/radius {m}/{t}")
                    row = dict(category=c, aggregation="category", method=m, target=t, radius=r,
                               cut=cut, recall=recall, recall_tp=tp, recall_positive=positives,
                               near_fp=hit, near_negative=den, near_fpr=fpr, near_fpr_minus_P=None)
                    index[c, m, t, r] = row
                    result.append(row)
                    last_cut, last_recall = cut, recall
    for row in result:
        ref = index[row["category"], "P", row["target"], row["radius"]]["near_fpr"]
        if row["near_fpr"] is not None and ref is not None:
            row["near_fpr_minus_P"] = row["near_fpr"] - ref
    for m in METHODS:
        for t in targets:
            for r in radii:
                a = [index[c, m, t, r] for c in CLASSES]
                ref = [index[c, "P", t, r] for c in CLASSES]
                tot = lambda k, seq=a: sum(z[k] for z in seq)
                # Micro sums over category-specific ranked working points, not a single global cut.
                fp, negative, tp, positive = map(tot, ("near_fp", "near_negative", "recall_tp", "recall_positive"))
                fpr = frac(fp, negative)
                ref_micro = frac(tot("near_fp", ref), tot("near_negative", ref))
                ordinary = [z["near_fpr"] for z in a]
                delta = [z["near_fpr_minus_P"] for z in a]
                n = len(a)
                result.append(dict(category="ALL", aggregation="micro", method=m, target=t,
                                   radius=r, cut=None, recall=frac(tp, positive), recall_tp=tp,
                                   recall_positive=positive, near_fp=fp, near_negative=negative,
                                   near_fpr=fpr, near_fpr_minus_P=(
                                       fpr-ref_micro if fpr is not None and ref_micro is not None else None)))
                result.append(dict(category="ALL", aggregation="macro", method=m, target=t,
                                   radius=r, cut=None, recall=tot("recall") / n, recall_tp=None,
                                   recall_positive=None, near_fp=None, near_negative=None,
                                   near_fpr=sum(ordinary)/n if None not in ordinary else None,
                                   near_fpr_minus_P=sum(delta)/n if None not in delta else None))
    return result


def overall_fixed(f, rec, cuts):
    result, index = [], {}
    for c in CLASSES:
        positive = int(rec[c]["positive"].sum())
        for m in FIXED_METHODS:
            z = f[c, m]
            tp, fp, area = (int(z[q]) for q in ("tp", "fp", "area"))
            need(tp + fp == area and 0 <= tp <= positive and 0 <= fp <= rec[c]["n"]*OBJECT_PIXELS-positive,
                 f"{c} fixed {m} bounds")
            for base in ("P", "Bcal"):
                for k in METRICS:
                    need(int(z[f"{k}_minus_{base}"]) == int(z[k]) - int(f[c, base][k]),
                         f"{c} fixed differences {m}/{base}/{k}")
            if m == "B":
                need(all(z[a] == "" for a in ("normal_area", "normal_domains", "normal_alarmed")),
                     f"{c} original B invented normal fields")
            threshold = cuts[c][m]
            row = dict(category=c, aggregation="category", method=m, fixed_strict_cut=threshold,
                       tp=tp, fp=fp, alarm_area=area, positive=positive,
                       precision=frac(tp, area), recall=frac(tp, positive))
            index[c, m] = row
            result.append(row)
    for m in FIXED_METHODS:
        a = [index[c, m] for c in CLASSES]
        tp, fp, area, positive = (sum(z[q] for z in a) for q in ("tp", "fp", "alarm_area", "positive"))
        result.append(dict(category="ALL", aggregation="micro", method=m, fixed_strict_cut=None,
                           tp=tp, fp=fp, alarm_area=area, positive=positive,
                           precision=frac(tp, area), recall=frac(tp, positive)))
        av = lambda q: (sum(z[q] for z in a)/len(a) if all(z[q] is not None for z in a) else None)
        result.append(dict(category="ALL", aggregation="macro", method=m, fixed_strict_cut=None,
                           tp=None, fp=None, alarm_area=None, positive=None,
                           precision=av("precision"), recall=av("recall")))
    return result


def scoped_masks(labels):
    return ((name, np.ones(len(labels), dtype=bool) if label is None else labels == label)
            for name, label in SCOPES)


def decomposition(recs):
    result, view_results, by_object, index = [], [], [], {}
    for c, data in recs.items():
        y, obj, v = data["labels"], data["objects"], data["views"]
        for i, label in enumerate(y):
            row = dict(category=c, object_index=i, population="abnormal" if label else "normal")
            for m in METRICS:
                for k, d in diff_counts({name: obj[name][m][i] for name in CHAIN}).items():
                    row[f"{m}_{k}"] = d
            by_object.append(row)
        for population, mask in scoped_masks(y):
            for m in METRICS:
                vals = diff_counts({k: obj[k][m][mask].sum() for k in CHAIN})
                row = dict(category=c, population=population, metric=m, **vals)
                index[c, population, m] = row
                result.append(row)
                vtot = {k: v[k][m][mask, :].sum(0) for k in CHAIN}
                for j in range(NVIEW):
                    vv = diff_counts({name: vtot[name][j] for name in CHAIN})
                    view_results.append(dict(category=c, population=population, view_index=j,
                                             metric=m, **vv))
    for population, _ in SCOPES:
        for m in METRICS:
            vals = diff_counts({k: sum(index[c, population, m][k] for c in CLASSES) for k in CHAIN})
            index["ALL", population, m] = dict(category="ALL", population=population, metric=m, **vals)
            result.append(index["ALL", population, m])
            for j in range(NVIEW):
                vrows = [r for r in view_results if r["category"] != "ALL"
                         and r["population"] == population and r["view_index"] == j and r["metric"] == m]
                need(len(vrows) == len(CLASSES), f"view aggregate {population}/{m}/{j}")
                vv = diff_counts({k: sum(r[k] for r in vrows) for k in CHAIN})
                view_results.append(dict(category="ALL", population=population, view_index=j,
                                         metric=m, **vv))
    for c in (*CLASSES, "ALL"):
        for p, _ in SCOPES:
            for col in (*CHAIN, *SEGMENTS):
                need(index[c, p, "fp"][col] + index[c, p, "tp"][col] == index[c, p, "area"][col],
                     f"area TP+FP {c}/{p}/{col}")
                for m in METRICS:
                    rows = [r for r in view_results if (r["category"], r["population"], r["metric"]) == (c, p, m)]
                    need(index[c, p, m][col] == sum(r[col] for r in rows), f"view decomposition {c}/{p}/{m}/{col}")
                    if p == "all":
                        need(index[c, p, m][col] == index[c, "abnormal", m][col]+index[c, "normal", m][col],
                             f"population decomposition {c}/{m}/{col}")
    for m, expected in KNOWN.items():
        need(tuple(index["ALL", "all", m][k] for k in SEGMENTS) == expected, f"registered net {m}")
    need(index["ALL", "normal", "fp"]["C20_minus_P"] == 4734
         and index["ALL", "abnormal", "fp"]["C20_minus_P"] == 402489, "registered FP population split")
    return result, view_results, by_object, index


def concentration(rows):
    """Positive/negative portions of paired *count changes*, not image masks."""
    pos = sorted((r for r in rows if r["fp_C20_minus_P"] > 0),
                 key=lambda r: (-r["fp_C20_minus_P"], r["category"], r["object_index"]))
    negative = [r for r in rows if r["fp_C20_minus_P"] < 0]
    tot = sum(r["fp_C20_minus_P"] for r in pos)
    sub = sum(r["fp_C20_minus_P"] for r in negative)
    tp_down = [r for r in rows if r["tp_C20_minus_P"] < 0]
    fp_up_no_tp = [r for r in pos if r["tp_C20_minus_P"] <= 0]
    fp_up_tp_down = [r for r in pos if r["tp_C20_minus_P"] < 0]
    def impact(group):
        return (sum(r["fp_C20_minus_P"] for r in group), sum(r["tp_C20_minus_P"] for r in group))
    f1, t1 = impact(fp_up_no_tp)
    f2, t2 = impact(tp_down)
    f3, t3 = impact(fp_up_tp_down)
    out = dict(objects=len(rows), fp_up=len(pos), fp_tied=len(rows)-len(pos)-len(negative),
               fp_down=len(negative), fp_positive_pixels=tot, fp_negative_pixels=sub,
               fp_net=tot+sub,
               fp_up_tp_not_up=len(fp_up_no_tp), fp_up_tp_not_up_fp=f1, fp_up_tp_not_up_tp=t1,
               tp_down=len(tp_down), tp_down_fp=f2, tp_down_tp=t2,
               fp_up_tp_down=len(fp_up_tp_down), fp_up_tp_down_fp=f3, fp_up_tp_down_tp=t3)
    for n in (1, 5, 10):
        out[f"top{n}_share_of_positive"] = frac(sum(r["fp_C20_minus_P"] for r in pos[:n]), tot)
    return out, pos[:10]


def signed_redistribution(rows):
    out = []
    for metric in METRICS:
        for k in SEGMENTS:
            values = [r[f"{metric}_{k}"] for r in rows]
            pos = [n for n in values if n > 0]
            neg = [n for n in values if n < 0]
            out.append(dict(metric=metric, contrast=k, objects_up=len(pos), objects_down=len(neg),
                            objects_tied=len(values)-len(pos)-len(neg),
                            increase=sum(pos), decrease=sum(neg), net=sum(pos)+sum(neg)))
    return out


def coverage_tables(groups, records):
    out = []
    for c in (*CLASSES, "ALL"):
        cats = CLASSES if c == "ALL" else (c,)
        subsets = [records[cc] for cc in cats]
        for m in METHODS:
            k = fixed_method(m)
            for lo, hi in GROUPS:
                lk = str(lo), str(hi)
                tp = [int(groups[cc, m, *lk]["tp"]) for cc in cats]
                positive = [int(groups[cc, m, *lk]["positive"]) for cc in cats]
                n1, n2 = sum(tp), sum(positive)
                out.append(dict(category=c, aggregation="micro" if c == "ALL" else "category",
                                method=k, population="positive_pixel", lower_lamps=lo, upper_lamps=hi,
                                numerator=n1, denominator=n2, coverage=frac(n1, n2)))
                if c == "ALL":
                    ratios = [frac(x, y) for x, y in zip(tp, positive)]
                    out.append(dict(category=c, aggregation="macro", method=k, population="positive_pixel",
                                    lower_lamps=lo, upper_lamps=hi, numerator=None, denominator=None,
                                    coverage=sum(ratios)/len(cats) if None not in ratios else None))
            for name, num, den in (("region", "pro_sum", "regions"), ("tiny_region_lt_196", "tiny_sum", "tiny")):
                aa = [float(np.sum(q["objects"][k][num])) for q in subsets]
                bb = [int(np.sum(q[den])) for q in subsets]
                n1, n2 = sum(aa), sum(bb)
                out.append(dict(category=c, aggregation="micro" if c == "ALL" else "category",
                                method=k, population=name, lower_lamps=None, upper_lamps=None,
                                numerator=n1, denominator=n2, coverage=frac(n1, n2)))
                if c == "ALL":
                    ratios = [frac(x, y) for x, y in zip(aa, bb)]
                    out.append(dict(category=c, aggregation="macro", method=k, population=name,
                                    lower_lamps=None, upper_lamps=None, numerator=None, denominator=None,
                                    coverage=sum(ratios)/len(cats) if None not in ratios else None))
    return out


def times(w, values):
    return w @ np.asarray(values)


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def interval(result):
    """Identity then linear 2.5%/97.5% endpoints; NaN propagates to absent bounds."""
    point = float(result[0]) if np.isfinite(result[0]) else None
    if not np.isfinite(result[1:]).all():
        return point, None, None
    lo, hi = np.quantile(result[1:], (.025, .975), method="linear")
    return point, float(lo), float(hi)


def risk_bootstrap(records, weights, original):
    """Fixed conditions and historical strata; no draw-wise AP from count tables."""
    rates, counts, denominators = {}, {}, {}
    old_metrics = {m: [] for m in ("normal_pixels", "normal_objects", "recall", "tiny")}
    rows = []
    for c in CLASSES:
        d, w = records[c], weights[c]
        y, pos, obj = d["labels"], d["positive"], d["objects"]
        need(w.shape == (NBOOT+1, len(y)) and np.array_equal(w[0], np.ones(len(y), dtype=int))
             and w.dtype.kind in "iu" and (w >= 0).all(), f"{c} bootstrap shape/identity")
        for p, s in SCOPES[1:]:
            need(np.all(w[:, y == s].sum(1) == (y == s).sum()), f"{c}/{p} stratum size")
        for population, mask in scoped_masks(y):
            w0 = w[:, mask]
            denom = times(w0, OBJECT_PIXELS - pos[mask])
            denominators[c, population] = denom
            aa = times(w0, np.column_stack([obj[m]["fp"][mask] for m in CHAIN]))
            by_method = dict(zip(CHAIN, aa.T, strict=True))
            for segment, (r, l) in zip(SEGMENTS, PAIRS, strict=True):
                cc = by_method[r] - by_method[l]
                counts[c, population, segment] = cc
                rr = ratio(cc * 100., denom)
                rates[c, population, segment] = rr
                for metric, u in (("delta_fp_pixels", cc), ("delta_background_rate_pp", rr)):
                    point, lo, hi = interval(u)
                    rows.append(dict(category=c, aggregation="category", population=population,
                                     metric=metric, contrast=segment, background_denominator=int(denom[0]),
                                     point=point, lo95=lo, hi95=hi))
        w0 = w[:, y == 0]
        for k in ("normal_pixels", "normal_objects", "recall", "tiny"):
            def original_stat(m):
                if k == "normal_pixels":
                    return ratio(times(w0, obj[m]["fp"][y == 0]), w0.sum(1)*OBJECT_PIXELS)
                if k == "normal_objects":
                    return ratio(times(w0, obj[m]["area"][y == 0] > 0), w0.sum(1))
                if k == "recall":
                    return ratio(times(w, obj[m]["tp"]), times(w, pos))
                return ratio(times(w, obj[m]["tiny_sum"]), times(w, d["tiny"]))
            old_metrics[k].append((original_stat("C20") - original_stat("P")) * 100.)
    for population, _ in SCOPES:
        denominator = sum(denominators[c, population] for c in CLASSES)
        for segment in SEGMENTS:
            count = sum(counts[c, population, segment] for c in CLASSES)
            items = (("micro", "delta_fp_pixels", count, int(denominator[0])),
                     ("micro", "delta_background_rate_pp", ratio(100.*count, denominator), int(denominator[0])),
                     ("macro", "delta_background_rate_pp",
                      np.mean([rates[c, population, segment] for c in CLASSES], axis=0), None))
            for aggregation, metric, u, denom in items:
                point, lo, hi = interval(u)
                rows.append(dict(category="ALL", aggregation=aggregation, population=population,
                                 metric=metric, contrast=segment, background_denominator=denom,
                                 point=point, lo95=lo, hi95=hi))
    guard = {k: interval(np.mean(vals, axis=0)) for k, vals in old_metrics.items()}
    for k, recent in guard.items():
        for a, b in zip(recent, original[k], strict=True):
            different(a, b, f"frozen E3 {k} guard")
    return rows, guard


def run(src, out):
    from .pairing020_transfer import bootstrap_weights, CATEGORIES
    need(tuple(CATEGORIES) == CLASSES, "shared bootstrap class ordering")
    f = keyed(csv_rows(src, "fixed.csv"), ("category", "method"),
              ((c, m) for c in CLASSES for m in FIXED_METHODS), "fixed")
    pts = keyed(csv_rows(src, "points.csv"), ("category", "method"),
                ((c, m) for c in CLASSES for m in METHODS), "points")
    g = keyed(csv_rows(src, "groups.csv"), ("category", "method", "lo", "hi"),
              ((c, m, str(lo), str(hi)) for c in CLASSES for m in METHODS for lo, hi in GROUPS),
              "lamp groups")
    cuts = json.loads(src.bytes(CUTS))
    need(set(cuts) == set(CLASSES) and all(set(z) == set(FIXED_METHODS) for z in cuts.values()),
         "frozen calibration cut coverage")
    summary = json_value(src, "summary.json")
    records = {}
    for c in CLASSES:
        records[c] = category_tables(src, c, f, pts)
        validate_diagnostics(src, c, f, g, records[c], cuts[c])
    n = sum(z["n"] for z in records.values())
    normal = sum((z["labels"] == 0).sum() for z in records.values())
    sums = tuple(int(sum(z[k].sum() for z in records.values())) for k in ("positive", "regions", "tiny"))
    need((n, n*NVIEW, normal, n-normal, *sums) == (699, 8388, 200, 499, 88383, 5681, 5645),
         "registered population totals")
    need(sum(int(f[c, "P"]["area"]) for c in CLASSES) == 5581054
         and sum(int(f[c, "P"]["tp"]) for c in CLASSES) == 69136
         and sum(int(f[c, "P"]["normal_domains"]) for c in CLASSES) == 4433,
         "registered P baseline counts")
    need(sum(int(f[c, "P"]["gate_fn"]) for c in CLASSES) == 94
         and sum(int(d["gate"][d["labels"] == 0].sum()) for d in records.values()) == 20,
         "registered R0 gate counts")
    dec, vs, objs, stats = decomposition(records)
    work = overall_fixed(f, records, cuts)
    near = near_table(src, records)
    cov = coverage_tables(g, records)
    near_50 = next(r for r in near if r["category"] == "ALL" and r["aggregation"] == "macro"
                   and r["method"] == "C20" and r["target"] == .5 and r["radius"] == 7)
    different(100.*near_50["near_fpr_minus_P"], summary["guards"]["near_fpr_delta"],
              "frozen 50%/7px near contrast")
    terms, tops, signed = [], [], []
    for c in (*CLASSES, "ALL"):
        for p, _ in SCOPES:
            b = [r for r in objs if (c == "ALL" or c == r["category"])
                 and (p == "all" or p == r["population"])]
            result, top = concentration(b)
            for row in signed_redistribution(b):
                need(row["net"] == stats[c, p, row["metric"]][row["contrast"]],
                     f"signed positive/negative attribution {c}/{p}/{row['metric']}")
                signed.append(dict(category=c, population=p, **row))
            need(result["fp_net"] == stats[c, p, "fp"]["C20_minus_P"], f"concentration {c}/{p}")
            terms.append(dict(category=c, population=p, **result))
            if c == "ALL" and p == "all":
                tops = [dict(rank=i+1, **z) for i, z in enumerate(top)]
    w = bootstrap_weights({c: d["labels"] for c, d in records.items()}, draws=NBOOT)
    ci, guard = risk_bootstrap(records, w, summary["guard_intervals"])
    for d in ci:
        ref = stats[d["category"], d["population"], "fp"][d["contrast"]]
        if d["metric"] == "delta_fp_pixels":
            need(d["point"] == ref, "bootstrap point count")
    for name, rows in (("fp_decomposition", dec), ("fp_views", vs), ("fp_objects", objs),
                       ("fp_fixed_points", work), ("fp_near", near), ("fp_coverage", cov),
                       ("fp_concentration", terms), ("fp_top_objects", tops), ("fp_uncertainty", ci),
                       ("fp_signed_redistribution", signed)):
        write(out, name, rows)
    summary_methods = ("P", "Bcal", "B40", "C20", "B")
    return {
        "cohort": {"objects": n, "views": n*NVIEW, "normal": int(normal), "abnormal": int(n-normal),
                   "method_object_rows_verified": n*len(METHODS),
                   "method_view_rows_verified": n*NVIEW*len(METHODS), "positive_pixels": sums[0],
                   "regions": sums[1], "tiny_regions": sums[2]},
        "chain": {p: {m: stats["ALL", p, m] for m in METRICS} for p, _ in SCOPES},
        "fp_by_category": [r for r in dec if r["metric"] == "fp" and r["category"] != "ALL"],
        "concentration": {r["population"]: r for r in terms if r["category"] == "ALL"},
        "signed_redistribution": [r for r in signed if r["category"] == "ALL"],
        "top_objects": [dict(category=r["category"], object_index=r["object_index"],
                             population=r["population"], net_fp=r["fp_C20_minus_P"],
                             net_tp=r["tp_C20_minus_P"]) for r in tops],
        "largest_view_changes": sorted([r for r in vs if r["category"] == "ALL"
                                        and r["population"] == "abnormal" and r["metric"] == "fp"],
                                       key=lambda r: -r["C20_minus_P"]),
        "uncertainty": [r for r in ci if r["category"] == "ALL" and r["contrast"] == "C20_minus_P"],
        "guard_intervals_reconstructed": guard,
        "near": [r for r in near if r["aggregation"] == "macro" and r["method"] in ("P", "C20")],
        "fixed_points": [r for r in work if r["category"] == "ALL" and r["method"] in summary_methods],
        "coverage": [r for r in cov if r["category"] == "ALL" and (r["lower_lamps"] == 0
                     and r["upper_lamps"] == 3 or r["population"] == "tiny_region_lt_196")
                     and r["method"] in summary_methods],
        "notes": {
            "thresholds": "Fixed counts use strict >; B in object/view/lamp tables is Bcal. "
                          "B/raw t_B is class aggregate only. Near uses recall-specific >= cuts.",
            "fp_rate": "Denominator = available background pixels (objects × 12 × 224² minus actual "
                       "positive pixels), not predicted area. Macro averages category rates; "
                       "micro pools numerator and denominator. Per-view denominators absent.",
            "uncertainty": "Paired 10,000 draws and linear 95% descriptive percentiles on seen data; "
                           "no assignment/randomization or independent confirmation. No key-specific "
                           "pairwise mask overlaps inferred from counts.",
            "lighting": "0–3 is thresholded high-response lamp group, not physical defect visibility.",
            "near": "Class-specific ranked cuts can overshoot nominal target due to ties. "
                    "No per-object near data for bootstrap; macro/micro describe independently "
                    "attained category cuts, not an overall deployment threshold.",
            "regions": "Coverage averages per-region hit fraction; 'tiny' area lower than 196 px.",
        },
    }
