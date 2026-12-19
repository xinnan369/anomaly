"""Frozen TASK-018 comparisons. Only NumPy and the standard library."""

import csv, json, hashlib
from pathlib import Path
import numpy as np

R = Path("results/context_matching")
D = Path("results/connected_reconstruction/recovery")
METHODS = "A B P An Bn Pn X L Z U H F".split()
FIXED = "A B P An Pn X L Z U H".split()
PAIRS = ["X-P", "X-Pn", "F-Bn", "X-L", "X-Z", "X-U", "X-H", "An-A", "Bn-B", "Pn-P"]
EPS = 1e-12


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def previous():
    z = rows(D / "test-mechanism.csv")
    totals = {}
    for k in ("P", "R"):
        for group, lamps in [("weak", ["0-0", "1-3"]), ("strong", ["4-6", "7-10"])]:
            sel = [
                v
                for v in z
                if v["method"] == k and v["lamps"] in lamps and v["band"] == "positive"
            ]
            assert len(sel) == 20
            totals[k + "_" + group] = [
                sum(int(v[col]) for v in sel) for col in ("K", "n")
            ]
    assert (
        totals["P_weak"] == [1092, 10834]
        and totals["P_strong"] == [68044, 77549]
        and totals["R_weak"][0] == 1021
    )
    return totals


def decide(macro, near, loo, total):
    tests = [(k, "AP") for k in PAIRS[:6]] + [
        ("X-P", k) for k in ("recall", "tiny", "pro30", "pro05")
    ]
    if any(int(macro[k]["undefined"]) for k in tests):
        return {"defined": False}, "INCONCLUSIVE"
    delta = macro["X-P", "AP"]

    def positive(k):
        return float(macro[k, "AP"]["adjusted_low"]) > 0

    sel = {
        (v["category"], v["method"]): float(v["near_fpr"])
        for v in near
        if float(v["target"]) == 0.5
        and int(v["radius"]) == 7
        and v["method"] in ("P", "X")
    }
    diff = [v - sel[c, "P"] for (c, k), v in sel.items() if k == "X"]
    assert len(diff) == len(loo) == 10
    checks = dict(
        defined=True,
        point=float(delta["point"]) >= 0.005,
        wins=int(delta["wins"]) >= 7,
        **{k: positive(k) for k in PAIRS[:6]},
        tp=total["X_TP"] >= total["P_TP"],
        weak=total["X_weak"] >= 1092,
        fragmentation=10 * total["X_domains"] <= 11 * total["P_domains"],
        **{
            k: float(macro["X-P", k]["low"]) >= -0.01
            for k in ("recall", "tiny", "pro30", "pro05")
        },
        near=sum(diff) < 0 and sum(x < 0 for x in diff) >= 6,
        distributed=min(float(v["difference"]) for v in loo)
        >= float(delta["point"]) / 2,
    )
    order = [
        ("point wins X-P X-Pn", "STOP_CONTEXT_AP"),
        ("F-Bn", "INCONCLUSIVE_RAW_MATCHING"),
        ("X-L", "INCONCLUSIVE_CROSS_LIGHT"),
        ("X-Z", "INCONCLUSIVE_NEIGHBORHOOD"),
        ("X-U", "INCONCLUSIVE_REFERENCE_ID"),
        ("tp weak fragmentation", "STOP_CONTEXT_COST"),
        ("recall tiny pro30 pro05 near", "STOP_CONTEXT_GUARDRAIL"),
        ("distributed", "LIMITED_SINGLE_CATEGORY"),
    ]
    return checks, next(
        (stop for names, stop in order if not all(checks[n] for n in names.split())),
        "GO_CONTEXT_EXPLORATORY",
    )


def effects(blocks):
    for b in blocks.values():
        for pair in PAIRS:
            a, k = pair.split("-")
            for method, m in list(b):
                if method == a and (k, m) in b:
                    b[pair, m] = b[a, m] - b[k, m]
    macro = {
        k: np.mean([b[k] for b in blocks.values()], axis=0)
        for k in next(iter(blocks.values()))
    }
    out = []
    for c, b in [*blocks.items(), ("macro", macro)]:
        for (k, m), v in sorted(b.items()):
            q = (
                np.quantile(v[1:], [1 / 240, 0.025, 0.975, 239 / 240])
                if np.isfinite(v).all()
                else [None] * 4
            )
            d = (
                [r[k, m][0] for r in blocks.values()]
                if c == "macro" and "-" in k
                else []
            )
            out.append(
                dict(
                    category=c,
                    method=k,
                    metric=m,
                    point=float(v[0]) if np.isfinite(v[0]) else None,
                    adjusted_low=q[0],
                    low=q[1],
                    high=q[2],
                    adjusted_high=q[3],
                    undefined=int((~np.isfinite(v)).sum()),
                    wins=sum(x > 0 for x in d),
                    losses=sum(x < 0 for x in d),
                    ties=sum(x == 0 for x in d),
                )
            )
    return out


def totals(area, bands):
    z = {}
    for k in FIXED:
        a = [r for r in area if r["method"] == k]
        z[k + "_K"] = sum(int(r["K"]) for r in a)
        z[k + "_domains"] = sum(int(r["domains"]) for r in a if int(r["label"]) == 0)
        z[k + "_TP"] = sum(int(r["TP"]) for r in a)
        z[k + "_weak"] = sum(
            int(v["K"])
            for v in bands
            if v["method"] == k
            and v["band"] == "positive"
            and v["lamps"] in ["0", "1-3"]
        )
    return z


def audit(stage, root=R):
    seal = json.loads((root / f"{stage}-seal.json").read_bytes())
    assert seal["config"] == digest(root / "freeze.json")
    for name, d in seal["outputs"].items():
        assert digest(root / name) == d, name
    if stage not in ["development", "test"]:
        return

    def take(key):
        return [z for p in sorted(root.glob(f"{stage}-{key}-*.csv")) for z in rows(p)]

    area = take("area")
    by = {(v["category"], v["method"], v["metric"]): v for v in take("effects")}
    test = stage == "test"
    cats = sorted(set(v["category"] for v in area))
    assert len(cats) == 10
    blocks = {}
    for i, c in enumerate(cats):
        a = {(v["identity"], v["method"]): v for v in area if v["category"] == c}
        ids = [u for u, k in a if k == "A"]
        y = np.array([int(a[u, "A"]["label"]) for u in ids])
        w = np.zeros((10001, len(ids)))
        w[0] = 1
        rng = np.random.default_rng(
            np.random.SeedSequence(420123 if test else 420122).spawn(10)[i]
        )
        for l in np.unique(y):
            ix = np.where(y == l)[0]
            w[1:, ix] = rng.multinomial(len(ix), [1 / len(ix)] * len(ix), 10000)
        b = {}
        views = rows(root / f"{stage}-views-{c}.csv")
        assert len(views) == len(a) * 12
        sums = {}
        for v in views:
            key = v["identity"], v["method"]
            q = sums.setdefault(key, [0, 0, 0])
            for j, k in enumerate(["K", "TP", "domains"]):
                q[j] += int(v[k])
            assert int(v["K"]) == int(v["TP"]) + int(v["FP"])
        for (u, k), v in a.items():
            assert sums[u, k] == [int(v[m]) for m in ["K", "TP", "domains"]]
            if k not in ["A", "B", "P"]:
                assert v["K"] == a[u, "An"]["K"]
        for k in FIXED:

            def vec(key):
                return np.array([float(a[u, k][key]) for u in ids])

            normal = w[:, y == 0]
            b[k, "pixel"] = normal @ vec("K")[y == 0] / 602112 / normal.shape[1]
            b[k, "footprint"] = normal @ (vec("K")[y == 0] > 0) / normal.shape[1]
            if test:
                for m, n, d in [
                    ("recall", "TP", "L"),
                    ("PRO", "PROsum", "regions"),
                    ("tiny", "tinysum", "tiny"),
                ]:
                    den = w @ vec(d)
                    b[k, m] = np.divide(
                        w @ vec(n), den, out=np.full(len(w), np.nan), where=den > 0
                    )
        blocks[c] = b
    for r in effects(blocks):
        z = by[r["category"], r["method"], r["metric"]]
        for col in (
            "point",
            "low",
            "high",
            "adjusted_low",
            "adjusted_high",
            "undefined",
        ):
            assert (not z[col] and r[col] is None) or abs(
                float(z[col]) - r[col]
            ) < 1e-10
    macro = {(k, m): z for (c, k, m), z in by.items() if c == "macro"}
    for (k, m), z in macro.items():
        if z["point"]:
            v = [float(by[c, k, m]["point"]) for c in cats]
            assert abs(np.mean(v) - float(z["point"])) < 1e-10
            if "-" in k:
                l, r = k.split("-")
                assert np.allclose(
                    v,
                    [
                        float(by[c, l, m]["point"]) - float(by[c, r, m]["point"])
                        for c in cats
                    ],
                    rtol=0,
                    atol=1e-10,
                )
    bands = take("bands")
    total = totals(area, bands)
    if test:
        for k in FIXED:
            sel = [z for z in bands if z["method"] == k]
            assert sum(int(z["K"]) for z in sel) == total[k + "_K"]
            for ref in ["P", "Pn"]:
                assert (
                    sum(int(z["added_" + ref]) - int(z["cleared_" + ref]) for z in sel)
                    == total[k + "_K"] - total[ref + "_K"]
                )
        checks, state = decide(
            macro, rows(root / "test-near.csv"), rows(root / "test-loo.csv"), total
        )
        assert checks == {
            z["check"]: bool(int(z["pass_"])) for z in rows(root / "test-decision.csv")
        }
    else:
        state = dev(total, float(seal["max_g"]))
    assert seal["status"] == state and seal["summary"] == total
    print(stage, state, len(area), "object rows", len(by), "effect rows")


def dev(total, max_g):
    if 10 * total["X_domains"] > 11 * total["P_domains"]:
        return "STOP_DEV_FRAGMENTATION"
    return "STOP_NO_CONTEXT_SIGNAL" if max_g <= 1e-8 else "PASS"


if __name__ == "__main__":
    import sys

    print(previous())
    for s in sys.argv[1:]:
        audit(s)
