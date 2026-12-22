"""TASK-020 §2: de-identified view/object summaries; never scores pixels.

Pairing-design expectations and realized node errors target F40; realized
pixel errors target historical B40. Ratios are taken after averaging equal
views per object, equal objects per class, then equal classes. E3 resampling
conditions on the *single* frozen C20 and R20 draws: objects (with all their
views/methods), not directions, are resampled in normal/abnormal strata.
"""
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
from math import fsum, isfinite
from pathlib import Path

import numpy as np

CATEGORIES = ("Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube")
METHODS = ("A", "B", "P", "B40", "C20", "R20", "D20", "H20", "V20", "Cflip")
PREFIX = "results/complementary_phases/"
NORMAL = PREFIX + "normal-v1/"
E3 = PREFIX + "e3-v1/"
SEED = 420123
DRAWS = 10_000
NV = 12
PIXELS = 224**2
ATOL = 1e-10
FIT_COLS = (
    "E_C", "E_R", "E_H", "E_V", "C20", "H20", "V20", "R20", "D20", "Cflip",
    "pixel_C20", "pixel_H20", "pixel_V20", "pixel_R20", "pixel_D20", "pixel_Cflip",
)
ERROR_COLS = (*FIT_COLS, "M_C", "M_B")
RATIOS = {
    "E_C/E_R": ("E_C", ("E_R",)),
    "E_C/[(E_H+E_V)/2]": ("E_C", ("E_H", "E_V")),
    "C20/R20": ("C20", ("R20",)),
    "pixel_C20/pixel_R20": ("pixel_C20", ("pixel_R20",)),
    "M_C/M_B": ("M_C", ("M_B",)),
}
ORIGINAL = {
    "ER": "E_C/E_R",
    "EHV": "E_C/[(E_H+E_V)/2]",
    "MB": "M_C/M_B",
}
AP_DIFFS = (
    ("C20", "B"), ("R20", "B"), ("C20", "R20"), ("C20", "B40"),
    ("C20", "P"), ("C20", "D20"), ("C20", "H20"), ("C20", "V20"),
    ("C20", "Cflip"), ("Cflip", "B"), ("C20", "A"),
)
POS_AREAS = ("background", "edge", "positive", "tail")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(blob):
    """Strict enough to reject shifted, duplicate-header, and truncated tables."""
    table = csv.DictReader(io.StringIO(blob.decode("utf-8"), newline=""))
    header = table.fieldnames or []
    require(bool(header) and len(set(header)) == len(header), "ambiguous CSV header")
    rows = list(table)
    require(bool(rows) and all(None not in r and all(v is not None for v in r.values())
                               for r in rows), "empty or ragged CSV")
    return rows


def write_csv(path, rows):
    require(bool(rows), f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def nonnegative(x, what):
    try:
        v = float(x)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid value: {what}") from exc
    require(isfinite(v) and v >= 0, f"nonfinite or negative: {what}")
    return v


def subgroup_labels(labels, subset):
    if subset == "all":
        return np.ones(len(labels), dtype=bool)
    require(subset in ("normal", "abnormal"), "unknown subset")
    return np.asarray(labels) == int(subset == "abnormal")


def bootstrap_weights(labels_by_class, draws=DRAWS):
    """Regenerate the class-alphabetical historical paired weights in order.

    The archived private weights are not read. Full identity is row zero;
    new draw rows are conditional on observed class/normal/abnormal counts.
    """
    require(set(labels_by_class) == set(CATEGORIES), "ten frozen categories required")
    require(isinstance(draws, int) and draws > 0, "positive integer draw count required")
    out = {}
    subs = np.random.SeedSequence(SEED).spawn(len(CATEGORIES))
    for category, child in zip(CATEGORIES, subs, strict=True):
        labels = np.asarray(labels_by_class[category])
        require(labels.ndim == 1 and set(labels) == {0, 1},
                f"invalid/missing strata: {category}")
        rng = np.random.default_rng(child)
        weight = np.empty((draws + 1, len(labels)), dtype=np.int64)
        weight[0] = 1
        for label in (0, 1):
            idx = np.flatnonzero(labels == label)
            weight[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), draws)
            require(bool((weight[:, idx].sum(axis=1) == len(idx)).all()),
                    f"stratum total changed: {category}/{label}")
        out[category] = weight
    return out


def view_means(rows, category, n, *, view_major, fit=False):
    """Validate exact row sequence before reshaping; never sort away drift."""
    columns = FIT_COLS if fit else ERROR_COLS
    require(set(rows[0]) == {"category", "index", "view", *columns}, "wrong error schema")
    require(len(rows) == n * NV, f"wrong number of error views: {category}")
    keys = ((i, v) for v in range(NV) for i in range(n)) if view_major else (
        (i, v) for i in range(n) for v in range(NV)
    )
    x = np.empty((len(rows), len(columns)), dtype=np.float64)
    for j, (row, (i, v)) in enumerate(zip(rows, keys, strict=True)):
        require(set(row) == {"category", "index", "view", *columns}, "inconsistent error schema")
        require((row["category"], int(row["index"]), int(row["view"])) == (category, i, v),
                f"out-of-order error views: {category}/{i}/{v}")
        x[j] = [nonnegative(row[k], f"{category}/{i}/{v}/{k}") for k in columns]
        if not fit:
            require(float(row["M_C"]) == float(row["pixel_C20"]),
                    f"M_C must be pixel_C20: {category}/{i}/{v}")
    if view_major:
        x = x.reshape(NV, n, len(columns)).transpose(1, 0, 2)
    else:
        x = x.reshape(n, NV, len(columns))
    return {key: v for key, v in zip(columns, x.mean(axis=1).T, strict=True)}


def validate_e3_rollup(objects, views, population, category):
    """Join same category-local index, then check all 10 methods × 12 views."""
    n = population["n"]
    require(len(objects) == n * len(METHODS) and len(views) == n * len(METHODS) * NV,
            f"object/view count drift: {category}")
    labels, positive, regions, tiny, gate = [], [], [], [], []
    for j, (method, index) in enumerate((m, i) for m in METHODS for i in range(n)):
        row = objects[j]
        require((row["category"], row["method"], int(row["identity"])) == (category, method, index),
                f"out-of-order object: {category}/{method}/{index}")
        v_rows = views[NV * j:NV * (j + 1)]
        for v, a in enumerate(v_rows):
            require((a["category"], a["method"], int(a["identity"]), int(a["view"]))
                    == (category, method, index, v),
                    f"out-of-order score view: {category}/{method}/{index}/{v}")
            require(int(a["area"]) == int(a["tp"]) + int(a["fp"]) and
                    0 <= min(int(a["tp"]), int(a["fp"]), int(a["domains"]), int(a["edge"])) and
                    int(a["area"]) <= PIXELS, f"invalid score view: {category}/{method}/{index}/{v}")
        for k in ("area", "tp", "fp", "domains", "edge"):
            require(int(row[k]) == sum(int(a[k]) for a in v_rows),
                    f"score view/object sum drift: {category}/{method}/{index}/{k}")
        for values, field in ((labels, "label"), (positive, "positive"), (regions, "regions"),
                              (tiny, "tiny"), (gate, "gate")):
            v = row[field] if field == "gate" else int(row[field])
            if method == METHODS[0]:
                values.append(v)
            else:
                require(values[index] == v, f"shared object metadata drift: {category}/{index}/{field}")
        require(labels[index] in (0, 1) and gate[index] in ("False", "True") and
                0 <= int(row["tp"]) <= positive[index] <= NV * PIXELS and
                0 <= tiny[index] <= regions[index], f"invalid object totals: {category}/{index}")
        require(labels[index] != 0 or positive[index] == regions[index] == tiny[index] == 0,
                f"normal object has positives: {category}/{index}")
    pop = dict(n=n, category=category, normal=labels.count(0), abnormal=labels.count(1),
               positive=sum(positive), regions=sum(regions), tiny=sum(tiny), views=n * NV,
               fp=sum(a == 0 and b == "True" for a, b in zip(labels, gate, strict=True)),
               fn=sum(a == 1 and b == "False" for a, b in zip(labels, gate, strict=True)))
    require(pop == population, f"class population drift: {category}")
    return np.array(labels, dtype=np.int64)


def _class_means(data, labels, weight, subset):
    sel = subgroup_labels(labels, subset)
    require(sel.any(), f"empty class/role in {subset}")
    columns = tuple(data)
    x = np.array([data[k][sel] for k in columns]).T
    if weight is None:
        means = x.mean(0, keepdims=True)
    else:
        w = weight[:, sel]
        den = w.sum(1)
        require((den > 0).all(), "zero total resampling weight")
        means = (w @ x) / den[:, None]
    return dict(zip(columns, means.T, strict=True)), int(sel.sum())


def _ratio_series(by_class, included, metric):
    fields = RATIOS[metric]
    num, den = fields
    if any(not all(k in by_class[c] for k in (num, *den)) for c in included):
        return None
    def mean(k):
        return np.stack([by_class[c][k] for c in included]).mean(0)
    u = mean(num)
    v = np.stack([mean(k) for k in den]).mean(0)
    return np.divide(u, v, out=np.full_like(u, np.nan), where=(v > 0))


def interval(vals, alpha=0.025):
    """Identity point plus linear description of draws, without dropping NaN."""
    if vals is None:
        return [None, None, None]
    point = float(vals[0]) if np.isfinite(vals[0]) else None
    sample = vals[1:]
    if point is None or not len(sample) or not np.isfinite(sample).all():
        return [point, None, None]
    lo, hi = np.quantile(sample, [alpha, 1 - alpha], method="linear")
    return [point, float(lo), float(hi)]


def _direction(point):
    return ("undefined" if point is None else "lower" if point < 1 else
            "higher" if point > 1 else "tie")


def transfer_rows(data, labels, weights, stage, subset):
    by_class, sizes = {}, {}
    for c in CATEGORIES:
        by_class[c], sizes[c] = _class_means(data[c], labels[c],
                                             None if weights is None else weights[c], subset)
    global_rows, class_rows, loo_rows = [], [], []
    summaries = {}
    for metric in RATIOS:
        vals = _ratio_series(by_class, CATEGORIES, metric)
        point, lo, hi = interval(vals)
        base = dict(stage=stage, subset=subset, metric=metric)
        n_undefined = None if vals is None or weights is None else int((~np.isfinite(vals[1:])).sum())
        for c in CATEGORIES:
            pp, pl, ph = interval(_ratio_series(by_class, (c,), metric))
            class_rows.append(dict(**base, category=c, n_objects=sizes[c], n_views=NV * sizes[c],
                                   point=pp, lo95=pl, hi95=ph, direction=_direction(pp)))
        loo = []
        for c in CATEGORIES:
            kept = tuple(old for old in CATEGORIES if old != c)
            lp, ll, lh = interval(_ratio_series(by_class, kept, metric))
            loo_rows.append(dict(**base, omitted_category=c, point=lp, lo95=ll, hi95=lh))
            loo.append(lp)
        low, high = (None, None) if None in loo else (min(loo), max(loo))
        directions = Counter(row["direction"] for row in class_rows[-len(CATEGORIES):])
        row = dict(**base, n_objects=sum(sizes.values()), n_views=NV * sum(sizes.values()),
                   point=point, lo95=lo, hi95=hi, undefined_draws=n_undefined,
                   lower_classes=directions["lower"], equal_classes=directions["tie"],
                   higher_classes=directions["higher"], undefined_classes=directions["undefined"],
                   loo_min=low, loo_max=high, status=("AVAILABLE" if vals is not None else
                                                    "NOT_IDENTIFIABLE_MISSING_FIELD"))
        global_rows.append(row)
        summaries[metric] = {k: v for k, v in row.items() if k not in base}
        if metric in ORIGINAL.values() and stage == "e3" and subset == "all":
            summaries[metric]["adjusted"] = interval(vals, 1/240)
    return summaries, global_rows, class_rows, loo_rows


def _parity(a, b, where, discrepancies):
    require(isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b),
            f"archive parity shape: {where}")
    for x, y in zip(a, b, strict=True):
        if x is None or y is None:
            require(x is y, f"archive parity undefined: {where}")
        else:
            d = abs(float(x) - float(y))
            require(isfinite(d) and d <= ATOL, f"archive parity > {ATOL:g}: {where}: {d}")
            discrepancies.append(d)


def _ap_diff_key(a, b):
    return f"{a}_minus_{b}_pp"


def ap_tables(rows, scores, historical, discrepancies):
    expected = list((c, m) for c in CATEGORIES for m in METHODS)
    require([(r["category"], r["method"]) for r in rows] == expected, "AP point rows out of order")
    points = {c: {} for c in CATEGORIES}
    for row in rows:
        c, m = row["category"], row["method"]
        ap = nonnegative(row["AP"], f"{c}/{m}/AP")
        require(ap <= 1, f"AP out of range: {c}/{m}")
        _parity([ap], [scores[c]["metrics"][m]["AP"]["point"]], f"{c}/{m}/AP", discrepancies)
        points[c][m] = ap

    def one(keep):
        cell = {m: fsum(points[c][m] for c in keep) / len(keep) for m in METHODS}
        return {**{f"{m}_AP_pct": 100 * cell[m] for m in METHODS},
                **{_ap_diff_key(a, b): 100 * (cell[a] - cell[b]) for a, b in AP_DIFFS}}

    categories = [dict(category=c, **one((c,))) for c in CATEGORIES]
    macro = one(CATEGORIES)
    full = _ap_diff_key("C20", "B")
    rb = _ap_diff_key("R20", "B")
    cr = _ap_diff_key("C20", "R20")
    decomp = []
    for a in (macro, *categories):
        _parity([a[full]], [a[rb] + a[cr]], "AP identity", decomp)
    leave_one = [dict(omitted_category=c, **one(tuple(k for k in CATEGORIES if k != c)))
                 for c in CATEGORIES]
    leave_two = [
        dict(omitted_category_1=a, omitted_category_2=b,
             **one(tuple(k for k in CATEGORIES if k not in (a, b))))
        for a, b in combinations(CATEGORIES, 2)
    ]
    _parity([r[full] for r in categories], historical["class_c20_b"], "archived class AP", discrepancies)
    _parity([r[full] for r in leave_one], historical["leave_one"], "archived leave-one AP", discrepancies)
    n_pos = sum(a[full] > 0 for a in categories)
    require(n_pos == sum(x > 0 for x in historical["class_c20_b"]) and
            bool(n_pos >= 7) == historical["decision"]["parts"]["cb_categories"],
            "archived positive class count drift")
    require(sum(a["C20_minus_P_pp"] > 0 for a in categories) == historical["p_positive_classes"],
            "archived P positive class count drift")
    intervals = {}
    for field, line in historical["comparisons"].items():
        a, b = ("Cflip", "B") if field == "Cflip-B" else ("C20", field)
        key = _ap_diff_key(a, b)
        _parity([macro[key]], line[:1], f"archived AP point: {field}", discrepancies)
        intervals[key] = list(line)
    for field, b in (("CB", "B"), ("CB40", "B40"), ("CP", "P")):
        key = _ap_diff_key("C20", b)
        ordinary = historical["main"][field]["ordinary"]
        adj = historical["main"][field]["adjusted"]
        _parity(intervals[key], ordinary, f"archived AP ordinary: {field}", discrepancies)
        _parity([macro[key]], adj[:1], f"archived AP adjusted point: {field}", discrepancies)
    def ranges(point_rows):
        return {k: [min(r[k] for r in point_rows), max(r[k] for r in point_rows)]
                for k in macro if k.endswith("_pp")}

    return dict(macro=macro,
                positive_classes={k: sum(r[k] > 0 for r in categories)
                                  for k in macro if k.endswith("_pp")},
                leave_one_ranges_pp=ranges(leave_one), leave_two_ranges_pp=ranges(leave_two),
                minimum_leave_one_c20_b=min(leave_one, key=lambda r: r[full])["omitted_category"],
                minimum_leave_two_c20_b=[
                    min(leave_two, key=lambda r: r[full])[f"omitted_category_{j}"] for j in (1, 2)
                ],
                historical_ordinary_intervals_pp=intervals,
                historical_adjusted_intervals_pp={
                    _ap_diff_key("C20", b): historical["main"][field]["adjusted"]
                    for field, b in (("CB", "B"), ("CB40", "B40"), ("CP", "P"))
                },
                interval_scope="sealed TASK-019 summary; no reconstructed Pixel AP draws",
                decomposition_max_abs_pp=max(decomp)), categories, leave_one, leave_two


def verify_mse(rows, diagnostics, e3, discrepancies):
    require([(r["category"], r["method"]) for r in rows] ==
            list((c, m) for c in CATEGORIES for m in METHODS), "category MSE order")
    require(all([(a["category"], a["method"]) for a in diagnostics[c]] ==
                [(c, m) for m in METHODS] for c in CATEGORIES), "category diagnostic order")
    case_rows = []
    for j, r in enumerate(rows):
        c, m = r["category"], r["method"]
        diag = diagnostics[c][j % len(METHODS)]
        pair = {group: nonnegative(r[group], f"{c}/{m}/{group}") for group in POS_AREAS}
        for group, value in pair.items():
            n, sse = diag["errors"][group]
            require(n > 0, f"undefined MSE denominator: {c}/{m}/{group}")
            _parity([value], [sse/n], f"category MSE: {c}/{m}/{group}", discrepancies)
        node = e3[c].get(m)
        pix = e3[c].get("M_B" if m == "B" else f"pixel_{m}")
        for field, ser in (("node", node), ("pixel", pix)):
            if ser is None:
                require(r[field] == "", f"unexpected MSE field {c}/{m}/{field}")
            else:
                _parity([float(r[field])], [float(ser.mean())], f"category MSE: {c}/{m}/{field}",
                        discrepancies)
        case_rows.append(dict(category=c, method=m, **pair,
                              **{f"{g}_pixels": diag["errors"][g][0] for g in POS_AREAS}))
    ratios = []
    for i, c in enumerate(CATEGORIES):
        selected = case_rows[i*len(METHODS):(i+1)*len(METHODS)]
        by_method = {r["method"]: r for r in selected}
        for group in POS_AREAS:
            a, b = (by_method[m][group] for m in ("C20", "R20"))
            require(by_method["C20"][f"{group}_pixels"] == by_method["R20"][f"{group}_pixels"],
                    f"diagnostic MSE denominator drift: {c}/{group}")
            ratios.append(dict(category=c, region=group, C20_mse=a, R20_mse=b,
                               C20_div_R20=a/b if b > 0 else None,
                               pixels=by_method["C20"][f"{group}_pixels"]))
    macro = {}
    for group in POS_AREAS:
        selected = [row for row in ratios if row["region"] == group]
        a, b = (fsum(row[f"{m}_mse"] for row in selected) / len(CATEGORIES) for m in ("C20", "R20"))
        macro[group] = a/b if b > 0 else None
    return ratios, macro


def run(src, out):
    """Produce scoped evidence from parent-pinned files via src.bytes only."""
    def read_json(path):
        return json.loads(src.bytes(path))
    def read_csv(path):
        return csv_rows(src.bytes(path))

    group_labels = {}
    e3, scores, diagnostics = {}, {}, {}
    fit, development = {}, {}
    archived = read_json(E3 + "summary.json")
    dev_by_class = {c: [] for c in CATEGORIES}
    dev_errors = read_json(NORMAL + "development/errors.json")
    expected_group_order = []
    for row in dev_errors:
        category = row["category"]
        dev_by_class[category].append(row)
        if not expected_group_order or category != expected_group_order[-1]:
            expected_group_order.append(category)
    require(tuple(expected_group_order) == CATEGORIES, "development category order")
    for c in CATEGORIES:
        fit[c] = view_means(read_csv(NORMAL + f"fit/{c}-errors.csv"), c, 18, view_major=True, fit=True)
        n, rem = divmod(len(dev_by_class[c]), NV)
        require(rem == 0 and n > 0, f"bad development group size: {c}")
        development[c] = view_means(dev_by_class[c], c, n, view_major=True)
        score = scores[c] = read_json(E3 + f"{c}-score.json")
        diagnostics[c] = read_json(E3 + f"{c}-diagnostics.json")
        population = score["population"]
        require(set(score["metrics"]) == set(score["calls"]) == set(METHODS) and
                all(q["total_calls"] == DRAWS + 1 for q in score["calls"].values()),
                f"bad score method/draw coverage: {c}")
        require(0 < population["n"] <= 100, f"bad E3 category size: {c}")
        group_labels[c] = validate_e3_rollup(read_csv(E3 + f"{c}-objects.csv"),
                                             read_csv(E3 + f"{c}-views.csv"), population, c)
        e3[c] = view_means(read_csv(E3 + f"{c}-errors.csv"), c, population["n"], view_major=False)
    totals = {k: sum(scores[c]["population"][k] for c in CATEGORIES)
              for k in ("n", "normal", "abnormal", "views", "positive", "regions", "tiny", "fp", "fn")}
    require(totals == dict(n=699, normal=200, abnormal=499, views=8388, positive=88383,
                           regions=5681, tiny=5645, fp=20, fn=94) == archived["population"],
            "E3 population drift")
    require(sum(len(x["E_C"]) for x in development.values()) == 59, "wrong development object total")
    e3_weights = bootstrap_weights(group_labels)
    stages = (
        ("fit", ("normal",), fit, {c: np.zeros(18, dtype=int) for c in CATEGORIES}, None),
        ("development", ("normal",), development,
         {c: np.zeros(len(development[c]["E_C"]), dtype=int) for c in CATEGORIES}, None),
        ("e3", ("all", "normal", "abnormal"), e3, group_labels, e3_weights),
    )
    result = {}
    main_rows, class_rows, loo_rows = [], [], []
    for stage, subsets, data, labels, w in stages:
        stage_result = result[stage] = {}
        for subset in subsets:
            stage_result[subset], a, b, d = transfer_rows(data, labels, w, stage, subset)
            main_rows.extend(a)
            class_rows.extend(b)
            loo_rows.extend(d)

    ordinary, adjusted, ap_errors, mse_errors = [], [], [], []
    for old, new in ORIGINAL.items():
        v = result["e3"]["all"][new]
        _parity([v["point"], v["lo95"], v["hi95"]], archived["main"][old]["ordinary"],
                f"TASK-019 ordinary mechanism: {old}", ordinary)
        _parity(v["adjusted"], archived["main"][old]["adjusted"],
                f"TASK-019 adjusted mechanism: {old}", adjusted)
    ap, c_ap, ap_loo, ap_l2o = ap_tables(read_csv(E3 + "points.csv"), scores, archived, ap_errors)
    mse, mse_macro = verify_mse(read_csv(E3 + "mse.csv"), diagnostics, e3, mse_errors)

    out = Path(out)
    for name, rows in (
        ("transfer_summary", main_rows), ("transfer_classes", class_rows),
        ("transfer_leave_one", loo_rows), ("ap_points", c_ap), ("ap_leave_one", ap_loo),
        ("ap_leave_two", ap_l2o), ("transfer_mse_regions", mse),
    ):
        write_csv(out / (name + ".csv"), rows)
    return dict(
        transfer=result, ap=ap, diagnostic_category_mse_macro_ratios=mse_macro,
        checks=dict(
            e3_population=totals, e3_objects_method_rows=totals["n"]*len(METHODS),
            e3_views_method_rows=totals["views"]*len(METHODS),
            e3_weight_seed=SEED, e3_nonidentity_draws=DRAWS, e3_branch_local_rng="PCG64",
            e3_weights_sha256_le_i8_including_identity={
                c: sha256(w.astype("<i8", copy=False).tobytes()).hexdigest()
                for c, w in e3_weights.items()
            },
            e3_weight_scope="regenerated only; no private weights read; verified by public mechanism parity",
            mechanism_max_abs_with_archive={
                "ordinary": max(ordinary), "adjusted": max(adjusted)
            },
            ap_point_and_archive_max_abs=max(ap_errors), diagnostic_mse_max_abs=max(mse_errors),
            comparison_abs_tolerance=ATOL, design_uncertainty_in_bootstrap=False,
        ),
        scope_skips={
            "fit_M_C/M_B": "fit error CSVs lack historical-B40 M_C/M_B fields",
            "realized_direction_distribution": "one frozen realized direction per group, not identified",
            "new_AP_intervals": "pixel rankings are not reconstructible from these archived small tables",
            "diagnostic_category_mse": "pixel-weighted within class strata; no object-level CI from aggregates",
        },
    )
