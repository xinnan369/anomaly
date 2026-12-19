"""Verify the VICAD-Syn evidence from tracked tables only. Run from repo root.

Default is a read-only comparison. --emit writes a new, previously absent folder.
No model, evaluation masks, private arrays, network, or PyTorch needed.
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("results")
OUT = ROOT / "core_validation"
BASE = "4b1bd3934df687d4b572c901d9ca4737b1d7765a"
CATS = "Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split()
ABL = "comprehensive_evaluation/tables"
T = "st_nrc_real_defect"
R = "resolution_information"
M = "multi_illumination_residual"
F = "fixed_area_localization"
C = "bounded_area"
J = "paired_local_contrast"
Y = "connected_reconstruction/recovery"
X = "context_matching/recovery"
N = 12 * 224**2
SEED = 420123
DRAWS = 10000
HASHES = {}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def near(a, b, label, tol=1e-10):
    if not np.allclose(a, b, atol=tol, rtol=0):
        raise ValueError((label, a, b))


def data(d, name):
    p = ROOT / d / name
    payload = p.read_bytes().replace(b"\r\n", b"\n")
    h = hashlib.sha256(payload).hexdigest()
    check(HASHES.setdefault(p.as_posix(), h) == h, "changed input " + str(p))
    return payload.decode("utf-8-sig")


def records(d, name):
    return list(csv.DictReader(io.StringIO(data(d, name + ".csv"))))


def keyed(records, *keys):
    out = {}
    for row in records:
        k = tuple(row[f] for f in keys)
        check(k not in out, ("duplicate", k))
        out[k] = row
    return out


def verify_seals():
    for d, stage in [(s, "test") for s in (R, M, F, C, J, Y)] + [(X, "development")]:
        seal = json.loads(data(d, stage + "-seal.json"))
        for k, h in seal["outputs"].items():
            check(
                Path(k).name == k and k.endswith((".csv", ".json")), "unexpected source"
            )
            data(d, k)
            check(HASHES[(ROOT / d / k).as_posix()] == h, (d, k))
        if d == X:
            end = json.loads(data(d, "development-exit.json"))
            check(
                not end["test_access"]
                and end["exit"] == 0
                and seal["status"] == "STOP_DEV_FRAGMENTATION",
                "development status",
            )
            check(
                end["seal"] == HASHES[(ROOT / d / "development-seal.json").as_posix()],
                "exit",
            )
            check(not list((ROOT / X).glob("test-*")), "unexpected recovery test files")


def describe(delta):
    v = np.array(delta, dtype=float)
    check(v.shape == (10,) and np.isfinite(v).all(), "ten finite category contrasts")
    loo = (v.sum() - v) / 9
    return dict(
        delta_pp=float(v.mean()),
        positive=int((v > 0).sum()),
        negative=int((v < 0).sum()),
        ties=int((v == 0).sum()),
        delete_one_min_pp=float(loo.min()),
        delete_one_max_pp=float(loo.max()),
    )


def check_pairs(ab, rows):
    """Check point estimates and interval metadata, not the historical draws."""
    cis = keyed(rows, "category", "left", "right", "metric")
    expected = {
        (c, left, right, metric)
        for c in CATS
        for left, right in (("B2", "B1"), ("B4", "B2"), ("B6", "B4"), ("B7", "B4"))
        for metric in ("O-AUROC", "I-AUROC")
    }
    check(set(cis) == expected, "paired coverage")
    for (c, left, right, metric), row in cis.items():
        check(
            row["seed"] == "42"
            and row["valid_draws"] == "2000"
            and row["family_size"] == "80",
            "paired metadata",
        )
        bounds = [
            float(row[k])
            for k in (
                "simultaneous_lower_pp",
                "lower_95_pp",
                "upper_95_pp",
                "simultaneous_upper_pp",
            )
        ]
        check(
            np.isfinite(bounds).all() and bounds == sorted(bounds), "paired intervals"
        )
        near(
            float(ab[c, left][metric]) - float(ab[c, right][metric]),
            float(row["delta_pp"]),
            (c, left, right, metric),
        )


def ablations():
    ab = keyed(records(ABL, "ablation"), "category", "setting")
    check_pairs(ab, records(ABL, "component-ci"))
    settings = [f"B{i}" for i in range(10)]
    check(set(ab) == {(c, k) for c in CATS for k in settings}, "ablation coverage")
    metrics = ("O-AUROC", "I-AUROC", "AUPRO")
    macro = keyed(records(ABL, "macro-seed42"), "setting")
    baselines = keyed(records(ABL, "local-results"), "category", "method")
    for c in CATS:
        hashes = set()
        for k in settings:
            z = ab[c, k]
            check(z["status"] == "PASS" and z["seed"] == "42", "ablation status")
            hashes.add(z["checkpoint_sha256"])
        check(len(hashes) == 1 and len(hashes.pop()) == 64, "within-category binding")
    rows = []
    for metric in metrics:
        vals = {k: np.array([float(ab[c, k][metric]) for c in CATS]) for k in settings}
        for k, v in vals.items():
            check(((v >= 0) & (v <= 100)).all(), metric)
            near(v.mean(), float(macro[k,][metric]), k)
        for pair in (
            "B2-B1",
            "B3-B2",
            "B4-B2",
            "B4-B3",
            "B5-B4",
            "B6-B4",
            "B7-B4",
            "B8-B4",
            "B9-B4",
        ):
            a, b = pair.split("-")
            rows.append(
                dict(
                    contrast=pair,
                    metric=metric,
                    left_pct=vals[a].mean(),
                    right_pct=vals[b].mean(),
                    **describe(vals[a] - vals[b]),
                )
            )
        for k in ("INP-Former", "Dinomaly"):
            idx = []
            for i, c in enumerate(CATS):
                t = baselines[c, k]
                if (c, k) == ("Doll", "Dinomaly"):
                    check(t["identity"] == "OFFICIAL_FAILED" and not t[metric], "Doll")
                    continue
                check(
                    t["status"] == "PASS"
                    and t["identity"] == "OFFICIAL_CLEAN"
                    and t["seed"] == "42",
                    k,
                )
                idx.append(i)
            ref = np.mean([float(baselines[CATS[i], k][metric]) for i in idx])
            for model in ("B4", "B6"):
                val = vals[model][idx].mean()
                rows.append(
                    dict(
                        contrast=model + " vs " + k + " n=" + str(len(idx)),
                        metric=metric,
                        left_pct=val,
                        right_pct=ref,
                        delta_pp=val - ref,
                    )
                )
    return rows


def effects(d, c):
    return keyed(records(d, "test-effects-" + c), "method", "metric")


def ap_tables():
    old = keyed(records(T, "metrics"), "category", "method")
    scales = keyed(records(R, "test-effects"), "category", "method", "metric")
    phases = keyed(records(M, "test-effects"), "category", "method", "metric")
    loss = keyed(records(F, "test-diagnostics"), "category", "method")
    identity = keyed(records(F, "test-identity"), "category")
    results = []
    for c in CATS:
        current = effects(F, c)
        vals = {
            k: float(current[k, "AP"]["point"])
            for k in "A B P Q U V Bcal B40 Bbal M1 M4 M5".split()
        }
        for k in "ABPQUV":
            for radius in (7, 14, 28):
                total = sum(float(loss[c, k][g + str(radius)]) for g in "ABCD")
                near(1 - total, vals[k], (c, k, "AP accounting"))
        near(float(identity[c,]["equation"]), vals["P"] - vals["A"], "AP identity")
        near(vals["Bcal"], vals["B"], c)
        for k in ["R0", "R1", "R2"]:
            vals[k] = float(scales[c, k, "AP"]["point"])
        near(vals["R2"], vals["A"], c, 1e-7)
        for k, tag in [
            ("M0", "A"),
            ("M2", "B"),
            ("M1", "M1"),
            ("M4", "M4"),
            ("M5", "M5"),
        ]:
            near(float(phases[c, k, "AP"]["point"]), vals[tag], (c, k))
        for k in ("T0", "T1", "T2", "T3", "T4", "T5"):
            vals[k] = float(old[c, k]["pixel_ap"])
        for d in (C, J, Y):
            parent = effects(d, c)
            for k in "ABP":
                near(float(parent[k, "AP"]["point"]), vals[k], (d, c, k))
            if d == J:
                vals["J"] = float(parent["J", "AP"]["point"])
            if d == Y:
                near(float(parent["J", "AP"]["point"]), vals["J"], c)
                vals["R17"] = float(parent["R", "AP"]["point"])
        results.append(dict(category=c, **{k: v * 100 for k, v in vals.items()}))
    series = {
        k: np.array([z[k] for z in results]) for k in results[0] if k != "category"
    }
    master = effects(F, "macro")
    contrasts = []
    for pair in (
        "T1-T0",
        "T2-T1",
        "T3-T2",
        "T4-T3",
        "T5-T2",
        "R1-R0",
        "R2-R1",
        "R2-R0",
        "B-A",
        "P-A",
        "P-B",
        "P-U",
        "U-A",
        "V-A",
        "P-V",
        "Q-A",
        "B-Q",
        "P-Bcal",
        "Bbal-B",
        "M4-B",
        "M5-Bbal",
        "M1-B40",
        "J-P",
        "R17-J",
        "R17-P",
    ):
        a, b = pair.split("-")
        row = dict(contrast=pair, **describe(series[a] - series[b]))
        if (pair, "AP") in master:
            posted = master[pair, "AP"]
            near(row["delta_pp"], 100 * float(posted["point"]), pair)
            check(
                row["positive"] == int(posted["wins"])
                and int(posted["undefined"]) == 0,
                pair,
            )
            lo, hi = (
                ("lower975", "upper975") if pair in ("P-A", "P-B") else ("low", "high")
            )
            row.update(
                archived_level=97.5 if lo == "lower975" else 95,
                archived_lo_pp=100 * float(posted[lo]),
                archived_hi_pp=100 * float(posted[hi]),
            )
        contrasts.append(row)
    a, b, p, q = (series[k] for k in "ABPQ")
    rank = ((p - a) + (b - q)) / 2
    dist = ((q - a) + (b - p)) / 2
    near(rank + dist, b - a, "two-factor decomposition")
    for name, v in [
        ("rank", rank),
        ("distribution", dist),
        ("interaction", b - p - q + a),
    ]:
        near(v.mean(), float(master[name, "AP"]["point"]) * 100, name)
        contrasts.append(dict(contrast=name, **describe(v)))
    results.append(dict(category="macro", **{k: x.mean() for k, x in series.items()}))
    for z in records(T, "macro"):
        if z["method"] in series:
            near(100 * float(z["pixel_ap"]), series[z["method"]].mean(), z["method"])
    return results, contrasts


def draws(i, labels):
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(10)[i])
    w = np.ones((DRAWS + 1, len(labels)), dtype=np.float64)
    for group in (0, 1):
        idx = np.flatnonzero(labels == group)
        w[1:, idx] = rng.multinomial(len(idx), np.repeat(1 / len(idx), len(idx)), DRAWS)
    return w


def counts(c, split):
    areas = keyed(records(F, "test-area-" + c), "identity", "method")
    objs = keyed(records(F, "test-objects-" + c), "identity", "method")
    components = keyed(records(F, "test-components-" + c), "identity", "method")
    bounded = keyed(records(C, "test-area-" + c), "identity", "method")
    views = keyed(records(J, "test-views-" + c), "identity", "method", "view")
    ids = [u for u, k in objs if k == "A"]
    check(len(ids) == 70 - int(c == "Holder") and len(ids) == len(set(ids)), c)
    roles = sum(split.values(), [])
    check(
        len(roles) == len(set(roles)) == 30 - int(c == "Dice")
        and not set(ids).intersection(roles),
        c + " split",
    )
    check(
        set(areas)
        == set(components)
        == {(u, k) for u in ids for k in ("A", "P", "B", "V", "U", "Q", "Bcal")},
        c + " methods",
    )
    check(set(objs) == {(u, k) for u in ids for k in "ABPQVU"}, "object coverage")
    check(
        set(views)
        == {(u, k, str(j)) for u in ids for k in "ABPGHIJ" for j in range(12)},
        "view coverage",
    )
    check(
        all(
            z["category"] == c
            for mapping in (areas, objs, views, components, bounded)
            for z in mapping.values()
        ),
        "category",
    )
    labels = np.array([int(objs[u, "A"]["label"]) for u in ids])
    check(set(labels) == {0, 1} and (labels == 0).sum() == 20, c)
    total = Counter(
        objects=len(ids),
        views=len(ids) * 12,
        positive=0,
        **{
            k: 0
            for k in "gained lost gain_views loss_views changed_area_views gain_objects loss_objects gain_missed_gate gain_open_gate added_FP cleared_FP gate_FP gate_FN normal_alarm normal_area regions tiny positive_objects".split()
        },
    )
    for u, label in zip(ids, labels):
        a, p = areas[u, "A"], areas[u, "P"]
        for k in "ABPQVU":
            check(
                objs[u, k]["label"] == str(label)
                and objs[u, k]["trigger"] == objs[u, "A"]["trigger"]
                and objs[u, k]["raw_score"] == objs[u, "A"]["raw_score"],
                "gate",
            )
        for k in "APVU":
            check(
                areas[u, k]["K"] == a["K"]
                and objs[u, k]["peak"] == objs[u, "A"]["peak"],
                "area or peak",
            )
        check(areas[u, "Q"]["K"] == areas[u, "B"]["K"], "reverse budget")
        check(
            components[u, "A"]["areas"] == components[u, "V"]["areas"],
            "within-view budget",
        )
        for k in ("A", "B", "Bcal", "P", "Q", "U", "V"):
            z = areas[u, k]
            check(
                z["L"] == a["L"] and int(z["TP"]) <= min(int(z["L"]), int(z["K"])),
                "denominator",
            )
            ar = list(map(int, components[u, k]["areas"].split()))
            check(len(ar) == 12 and sum(ar) == int(z["K"]), "view areas")
            if k in ("A", "B", "Bcal", "P"):
                other = bounded[u, k]
                check(
                    all(z[h] == other[h] for h in ("K", "L", "TP"))
                    and int(other["label"]) == label,
                    "015 binding",
                )
                check(int(other["FP"]) + int(other["TP"]) == int(z["K"]), "FP")
            if not label:
                total[k + "_normal_domains"] += sum(
                    map(int, components[u, k]["counts"].split())
                )
                total[k + "_normal_views"] += sum(t > 0 for t in ar)
            if k in "APB":
                v = [views[u, k, str(j)] for j in range(12)]
                check(
                    ar == [int(r["K"]) for r in v]
                    and all(
                        sum(int(r[h]) for r in v) == int(z[h]) for h in ("TP", "L")
                    ),
                    "016 binding",
                )
        y = int(a["L"])
        check(label or y == 0, "mask on normal")
        gate = int(objs[u, "A"]["trigger"])
        total["gate_FP"] += int(not label and gate)
        total["gate_FN"] += int(label and not gate)
        total["normal_alarm"] += int(not label and int(a["K"]) > 0)
        if not label:
            total["normal_area"] += int(a["K"])
        total["positive_objects"] += int(y > 0)
        total["positive"] += y
        total["regions"] += int(bounded[u, "P"]["regions"])
        total["tiny"] += int(bounded[u, "P"]["tiny"])
        diff = int(p["TP"]) - int(a["TP"])
        total["gain_objects"] += int(diff > 0)
        total["loss_objects"] += int(diff < 0)
        total["gain_open_gate" if gate else "gain_missed_gate"] += diff
        if y > 0:
            total["a_missed_all"] += int(int(a["TP"]) == 0)
            total["p_missed_all"] += int(int(p["TP"]) == 0)
            total["new_detection"] += int(int(a["TP"]) == 0 < int(p["TP"]))
            total["lost_detection"] += int(int(p["TP"]) == 0 < int(a["TP"]))
        gained = lost = 0
        for j in range(12):
            v = views[u, "A", str(j)]
            pv = views[u, "P", str(j)]
            check(
                v["L"] == pv["L"] and v["TPP"] == pv["TP"] and v["KP"] == pv["K"],
                "paired view",
            )
            # Rows for A use P as the reference. Reverse the direction to get P minus A.
            added_tp, removed_tp = int(v["clearedTP"]), int(v["addedTP"])
            check(added_tp - removed_tp == int(pv["TP"]) - int(v["TP"]), "view delta")
            gained += added_tp
            lost += removed_tp
            total["positive_views"] += int(int(v["L"]) > 0)
            total["gain_views"] += int(added_tp > removed_tp)
            total["loss_views"] += int(removed_tp > added_tp)
            total["changed_area_views"] += int(v["K"] != pv["K"])
            total["added_FP"] += int(v["clearedFP"])
            total["cleared_FP"] += int(v["addedFP"])
        check(
            gained == int(bounded[u, "A"]["removedTP"])
            and lost == int(bounded[u, "A"]["addedTP"])
            and gained - lost == diff,
            c,
        )
        total.update(gained=gained, lost=lost)
    check(
        total["gained"] - total["lost"] == total["cleared_FP"] - total["added_FP"],
        c + " conservation",
    )
    for k in ("P", "A"):
        check(
            sum(int(objs[u, k]["trigger"]) for u in ids)
            == int(labels.sum()) + total["gate_FP"] - total["gate_FN"],
            "object gate",
        )
    return areas, bounded, ids, labels, total, objs


def object_pair(objs, areas, ids, left, right, category):
    """Relate object AP to observed TP direction. Remove empty masks, never count them as AP=0."""
    vals = []
    for u in ids:
        lrow, rrow = objs[u, left], objs[u, right]
        if int(areas[u, left]["L"]) == 0:
            check(lrow["ap"] == rrow["ap"] == "", "AP on empty mask")
            continue
        a, b = float(lrow["ap"]), float(rrow["ap"])
        check(0 <= a <= 1 and 0 <= b <= 1, "object AP")
        vals.append(
            (100 * (a - b), int(areas[u, left]["TP"]) - int(areas[u, right]["TP"]))
        )
    ap, tp = np.array(vals).T
    # Treat AP differences within 1e-12 in [0,1] units as numerical ties.
    sign = np.where(np.abs(ap) <= 1e-10, 0, np.sign(ap))
    cells = {
        f"ap_{d}_tp_{e}": int(((sign == i) & (np.sign(tp) == j)).sum())
        for i, d in ((1, "up"), (0, "tie"), (-1, "down"))
        for j, e in ((1, "up"), (0, "tie"), (-1, "down"))
    }
    check(sum(cells.values()) == len(vals), "object contingency")
    return dict(
        contrast=left + "-" + right,
        category=category,
        n=len(vals),
        avg_pp=ap.mean(),
        median_pp=np.median(ap),
        net_tp=int(tp.sum()),
        ap_up=int((sign > 0).sum()),
        ap_down=int((sign < 0).sum()),
        ap_tie=int((sign == 0).sum()),
        **cells,
    )


def endpoints():
    split = json.loads(data("mechanism_audit", "frozen-splits.json"))["folds"]
    macro = effects(F, "macro")
    keys = "A P B Bcal Q U V".split()
    block = []
    table = []
    summed = Counter()
    changes = []
    for i, c in enumerate(CATS):
        areas, reg, ids, y, tot, objs = counts(c, split[c])
        for left, right in ("PA", "BA", "PU", "PB", "PV", "VA"):
            record = object_pair(objs, areas, ids, left, right, c)
            check(record["n"] == tot["positive_objects"], "paired objects")
            if (left, right) == ("P", "A"):
                check(record["net_tp"] == tot["gained"] - tot["lost"], "TP movement")
            changes.append(record)
        w = draws(i, y)
        b = {}
        for k in keys:

            def vector(name, source=areas):
                return np.array([float(source[u, k][name]) for u in ids])

            K = vector("K")
            tp = vector("TP")
            den = w @ vector("L")
            check(den.min() > 0, c + " undefined")
            b[k, "recall"] = (w @ tp) / den
            b[k, "pixel"] = w[:, y == 0] @ K[y == 0] / (20 * N)
            if k in ("A", "P", "B", "Bcal"):
                for met, num, d in [
                    ("PRO", "PROsum", "regions"),
                    ("tiny", "tinysum", "tiny"),
                ]:
                    count = w @ vector(d, reg)
                    check(count.min() > 0, met)
                    b[k, met] = (w @ vector(num, reg)) / count
            tot[k + "_TP"] = int(tp.sum())
            tot[k + "_K"] = int(K.sum())
        summed.update(tot)
        table.append(dict(category=c, **tot))
        block.append(b)
    check(
        [
            summed[k]
            for k in (
                "objects",
                "views",
                "positive",
                "regions",
                "tiny",
                "positive_objects",
                "gate_FP",
                "gate_FN",
            )
        ]
        == [699, 8388, 88383, 5681, 5645, 431, 20, 94],
        "cohort",
    )
    check(summed["positive_views"] == 3260, "views")
    table.append(dict(category="all", **summed))
    out = []
    for pair in ("P-A", "P-U", "V-A", "P-V", "U-A", "P-Bcal", "P-B", "B-A", "Q-A"):
        a, b = pair.split("-")
        for met in ("recall", "pixel", "PRO", "tiny"):
            if (a, met) not in block[0] or (b, met) not in block[0]:
                continue
            diff = np.stack([z[a, met] - z[b, met] for z in block])
            macro_draw = diff.mean(0)
            low, high = np.quantile(macro_draw[1:], [0.025, 0.975], method="linear")
            ref = macro[pair, met]
            near(
                [macro_draw[0], low, high],
                [float(ref[k]) for k in ["point", "low", "high"]],
                (pair, met),
            )
            out.append(
                dict(
                    contrast=pair,
                    metric=met,
                    **describe(100 * diff[:, 0]),
                    lo95_pp=100 * low,
                    hi95_pp=100 * high,
                )
            )
    return table, out, changes


def fragmentation():
    summary = []
    for c in CATS:
        views = keyed(
            records(X, "development-views-" + c), "identity", "method", "view"
        )
        areas = keyed(records(X, "development-area-" + c), "identity", "method")
        role = json.loads(data("mechanism_audit", "frozen-splits.json"))["folds"][c][
            "development"
        ]
        check(set(role) == {i for i, k in areas if k == "P"}, "dev")
        part = Counter(
            {
                k: 0
                for k in (
                    "both_active_delta",
                    "new_domains",
                    "lost_domains",
                    "new_views",
                    "lost_views",
                    "X_more",
                    "X_fewer",
                    "P",
                    "X",
                    "P_K",
                    "X_K",
                )
            }
        )
        for u in role:
            for k in ["P", "Pn", "X", "L", "Z", "U", "H"]:
                z = areas[u, k]
                check(z["label"] == "0", "development role")
                for key in ["K", "domains"]:
                    check(
                        int(z[key])
                        == sum(int(views[u, k, str(v)][key]) for v in range(12)),
                        key,
                    )
            check(areas[u, "X"]["K"] == areas[u, "Pn"]["K"], "new anchor")
            for k in "PX":
                part[k] += int(areas[u, k]["domains"])
                part[k + "_K"] += int(areas[u, k]["K"])
            delta = int(areas[u, "X"]["domains"]) - int(areas[u, "P"]["domains"])
            part["X_more"] += int(delta > 0)
            part["X_fewer"] += int(delta < 0)
            for v in range(12):
                p, x = (int(views[u, k, str(v)]["domains"]) for k in "PX")
                if p and x:
                    part["both_active_delta"] += x - p
                if not p and x:
                    part.update(new_views=1, new_domains=x)
                if p and not x:
                    part.update(lost_views=1, lost_domains=p)
        check(
            part["both_active_delta"] + part["new_domains"] - part["lost_domains"]
            == part["X"] - part["P"],
            c,
        )
        summary.append(dict(category=c, **part))
    overall = {k: sum(z[k] for z in summary) for k in part}
    check(
        10 * overall["X"] > 11 * overall["P"]
        and overall["X_K"] == overall["P_K"] == 117830,
        "stop",
    )
    summary.append(dict(category="all", **overall))
    return summary


def decomposition():
    """Recover the difference in AP by background group, at all registered radii."""
    loss = keyed(records(F, "test-diagnostics"), "category", "method")
    out = []
    for a, b in [
        ("P", "A"),
        ("P", "U"),
        ("V", "A"),
        ("P", "V"),
        ("B", "A"),
        ("P", "B"),
    ]:
        for radius in (7, 14, 28):

            def delta(c, g):
                key = g + str(radius)
                # Less accumulated loss for the left method is a positive contribution.
                return 100 * (float(loss[c, b][key]) - float(loss[c, a][key]))

            per = np.array([[delta(c, g) for g in "ABCD"] for c in CATS])
            for c, vec in zip([*CATS, "macro"], [*per, per.mean(0)], strict=True):
                out.append(
                    dict(
                        contrast=a + "-" + b,
                        category=c,
                        radius=radius,
                        normal_pp=vec[0],
                        empty_abnormal_pp=vec[1],
                        far_pp=vec[2],
                        near_pp=vec[3],
                        total_pp=vec.sum(),
                    )
                )
    return out


def dev_contrasts():
    """Cross-check X against same-run and alternative controls. No test scores."""
    blocks = []
    by_class = {
        c: keyed(records(X, "development-views-" + c), "identity", "method", "view")
        for c in CATS
    }
    for k in ["P", "Pn", "L", "Z", "U", "H"]:
        categories = []
        for c in CATS:
            v = by_class[c]
            ids = sorted({u for u, m, _ in v if m == "X"})
            values = []
            for u in ids:

                def window(m):
                    return np.array(
                        [
                            [int(v[u, m, str(j)][n]) for j in range(12)]
                            for n in ("K", "domains")
                        ]
                    )

                (base_k, base), (xk, x) = window(k), window("X")
                if k != "P":
                    check(xk.sum() == base_k.sum(), (k, "equal area"))
                check(
                    np.array_equal(base_k > 0, base > 0)
                    and np.array_equal(xk > 0, x > 0),
                    "nonempty",
                )
                both = (x > 0) & (base > 0)
                gain = int(x[base == 0].sum())
                lost = int(base[x == 0].sum())
                together = int((x - base)[both].sum())
                diff = int(x.sum() - base.sum())
                check(diff == gain - lost + together, "domain balance")
                values.append(
                    [
                        int(base.sum()),
                        int(x.sum()),
                        diff,
                        int(diff > 0),
                        int(diff < 0),
                        int(diff == 0),
                        gain,
                        lost,
                        together,
                        int((x - base)[both & (xk > base_k)].sum()),
                        int((x - base)[both & (xk == base_k)].sum()),
                        int((x - base)[both & (xk < base_k)].sum()),
                    ]
                )
            categories.append(np.sum(values, axis=0))
        keys = "other X delta higher lower equal new_domains lost_domains both_delta both_more_area both_same_area both_less_area".split()
        for label, vec in zip(
            CATS + ["all"], categories + [np.sum(categories, axis=0)], strict=True
        ):
            check(vec[8] == sum(vec[9:]), "both split")
            blocks.append(
                dict(
                    contrast="X-" + k,
                    category=label,
                    **dict(zip(keys, vec, strict=True)),
                )
            )
    return blocks


def csv_text(table):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out,
        fieldnames=list(dict.fromkeys(k for r in table for k in r)),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in table:
        writer.writerow(
            {
                k: format(x, ".12g") if isinstance(x, (float, np.floating)) else x
                for k, x in row.items()
            }
        )
    return out.getvalue()


def verify():
    HASHES.clear()
    verify_seals()
    inputs = len(HASHES)
    syn = ablations()
    ap, pairs = ap_tables()
    counts_table, ops, changes = endpoints()
    frag = fragmentation()
    files = {
        "synergy.csv": syn,
        "ap-percent.csv": ap,
        "ap-effects.csv": pairs,
        "objects.csv": counts_table,
        "paired-objects.csv": changes,
        "operating-effects.csv": ops,
        "development-domains.csv": frag,
        "development-controls.csv": dev_contrasts(),
        "loss-accounting.csv": decomposition(),
    }
    info = dict(
        source_commit=BASE,
        stage_seals=7,
        stage_files_including_seals_and_exit=inputs,
        total_input_files=len(HASHES),
        peer_unit="object",
        sampling="normal and abnormal separately per category",
        seed=SEED,
        draws=DRAWS,
        query="tracked tables only",
        sha256_lf=dict(sorted(HASHES.items())),
    )
    return {
        "inputs.json": json.dumps(info, indent=2) + "\n",
        **{k: csv_text(v) for k, v in files.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=Path, help="Publish to a new directory only")
    target = parser.parse_args().emit
    result = verify()
    if target:
        target.mkdir(parents=True, exist_ok=False)
        for name, s in result.items():
            (target / name).write_bytes(s.encode())
    else:
        for name, s in result.items():
            check((OUT / name).read_text(encoding="utf-8") == s, "mismatch " + name)
    print("Verified", len(HASHES), "input digests,", len(result), "receipts")
