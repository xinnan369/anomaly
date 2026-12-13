"""Verify sealed TASK-010B outputs and tabulate descriptive contrasts without new scores."""

from tools.attribution.readout import (
    ap,
    np,
    R,
    CATS,
    ORACLE,
    MODELS,
    LAMPS,
    table,
    check,
    save,
    enable_offline,
)


def verify():
    enable_offline()
    ext = ap.read(R / "external.json")
    root = ap.Path(ext["root"])
    for rel, rec in ext["files"].items():
        p = root / rel
        check(p.stat().st_size == rec["bytes"] and ap.sha(p) == rec["sha256"], rel)
    run = ap.read(R / "run.json")
    check(run["start"] == ap.read(root / "start.json"), "start")

    def read(name):
        return ap.rows(R / (name + ".csv"))

    metrics = {(q["category"], q["method"]): q for q in read("metrics")}
    check(
        len(metrics) == 160
        and len(read("operating")) == 800
        and len(read("objects")) == 4194
        and len(read("cell_objects")) == 699,
        "coverage",
    )
    check(
        len(read(ORACLE)) == 30
        and all(q["method"].startswith(ORACLE) for q in read(ORACLE)),
        "isolation",
    )
    check(
        all(float(r["recall"]) >= float(r["target"]) for r in read("operating")),
        "recall",
    )
    for r in metrics.values():
        check(r["method"] in MODELS + LAMPS, "readouts")
        for radius in ("7", "14", "28"):
            check(
                abs(sum(float(r[g + radius]) for g in "ABCD") + float(r["ap"]) - 1)
                < 1e-10,
                "loss",
            )
    prior = {
        (q["category"], q["method"]): q
        for q in ap.rows(ap.R / "ap_diagnosis/tables/metrics.csv")
    }
    audit = ap.read(R / "assets.json")
    checks = []
    delta = []
    bins = []
    for c in CATS:
        f = root / c
        check(ap.read(f / "assets.json") == audit[c], "receipts")
        assets = audit[c]["assets"]
        check(
            sum(p.endswith(".npz") for p in assets) == 13
            and sum("/scores/" in p and p.endswith(".json") for p in assets) == 12,
            "bindings",
        )
        for rel, record in ap.read(f / "seal.json").items():
            check(record == ext["files"][c + "/" + rel], "seal")
        w = np.load(f / "weights.npy")
        check(
            w.shape == (10000, audit[c]["counts"]["objects"])
            and (w.sum(1) == w.shape[1]).all(),
            "objects",
        )
        for h, old in [("H0", "INP-Former"), ("H5", "raw_T2")]:
            for k, v in [
                ("ap", "ap"),
                ("within", "within_ap"),
                ("angle", "angle_ap"),
                ("peak_distance", "peak_mean"),
            ]:
                check(
                    abs(float(metrics[c, h][k]) - float(prior[c, old][v])) <= 1e-7,
                    (c, k),
                )
        for h in MODELS[:3]:
            values = np.load(f / (h + ".npy"))
            check(
                values.shape == (10001,)
                and np.isfinite(values).all()
                and abs(values[0] - float(metrics[c, h]["ap"])) < 1e-10,
                "draws",
            )
        checks.append(
            dict(
                category=c,
                weights=ap.sha(f / "weights.npy"),
                draws=len(w),
                objects=w.shape[1],
                lamp_error=audit[c]["error"],
                **{h: metrics[c, h]["direct"] for h in MODELS[:3]},
            )
        )
        cells = ap.rows(f / "cells.csv")
        for i in range(11):
            group = [r for r in cells if r.get("n95") == str(i)]
            bins.append(
                dict(
                    category=c,
                    lamps=i,
                    n=len(group),
                    raw_over_p95=sum(int(r["raw95"]) for r in group),
                )
            )
    for a, b in [("H0", "H1"), ("H0", "H2"), ("H0", "H3"), ("H5", "H4")]:
        for scope in CATS + ["macro", "withoutDoll"]:
            cats = [
                c
                for c in CATS
                if scope == c
                or scope == "macro"
                or (scope == "withoutDoll" and c != "Doll")
            ]
            row = dict(category=scope, compare=a + "-" + b)
            for k in [
                "ap",
                "within",
                "angle",
                "pro30",
                "pro05",
                "peak_distance",
                "hit14",
            ] + [g + r for g in "ABCD" for r in ("7", "14", "28")]:
                row[k] = float(
                    np.mean(
                        [
                            float(metrics[c, a][k]) - float(metrics[c, b][k])
                            for c in cats
                        ]
                    )
                )
            delta.append(row)
    for r in read("paired"):
        z = next(
            q
            for q in delta
            if q["category"] == r["category"] and q["compare"] == r["compare"]
        )
        check(abs(float(r["delta"]) - z["ap"]) < 1e-10, "AP sign")
        check(
            all(abs(float(r[k + "14"]) + z[k + "14"]) < 1e-10 for k in "ABCD"),
            "loss sign",
        )
    table(R / "contrasts.csv", delta)
    table(R / "weights.csv", checks)
    table(R / "lamp_counts.csv", bins)
    save(
        R / "verification.json",
        dict(
            files=len(ext["files"]),
            asset_records=sum(len(q["assets"]) for q in audit.values()),
            cells=len_total(bins),
            status="PASS",
            historical=["ap", "within", "angle", "peak_distance"],
            draws=10000,
        ),
    )


def len_total(rows):
    return sum(r["n"] for r in rows)


if __name__ == "__main__":
    verify()
