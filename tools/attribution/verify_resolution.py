"""Read-only verification of TASK-012B small tables and sealed statistical arrays."""

import sys
import numpy as np
from tools.attribution.resolution import (
    R,
    P,
    ROOT,
    STAGES,
    rows,
    read,
    sha,
    textsha,
    git,
    check,
)


def main():
    cfg = read(R / "frozen.json")
    history = git("rev-list", "--reverse", cfg["parent"] + "..HEAD").splitlines()
    for p, h in cfg["bindings"].items():
        check(git("rev-parse", "HEAD:" + p) == h, p)
    for i, stage in enumerate(STAGES):
        seal = read(R / (stage + "-seal.json"))
        check(
            seal["head"] == history[i] and seal["config"] == textsha(R / "frozen.json"),
            stage,
        )
        for k, h in seal["outputs"].items():
            check(textsha(R / k) == h, k)
        folder = ROOT / seal["attempt"]
        for k, v in seal["external"].items():
            check(
                (folder / k).stat().st_size == v["bytes"]
                and (
                    (
                        stage == "fit"
                        and v["bytes"] > 200000000
                        and "--full" not in sys.argv
                    )
                    or sha(folder / k) == v["sha256"]
                ),
                k,
            )
        print(stage, seal["status"], seal["resources"])
        if stage in ("calibration", "development", "test"):
            prior = rows(
                (R / "test-objects.csv")
                if stage == "test"
                else R / (stage + "-objects.csv")
            )
            for entry in rows(R / (stage + "-inputs.csv")):
                c = entry["category"]
                scores = np.load(folder / (c + "-scores.npy"))
                check(
                    scores.shape == (2, int(entry["n"]), 12, 1024)
                    and np.isfinite(scores).all(),
                    c,
                )
                for j, name in enumerate(["R1", "R2"]):
                    subset = [
                        r for r in prior if r["category"] == c and r["method"] == name
                    ]
                    cut = read(R / "thresholds.json")[c][name]
                    q = np.quantile(
                        scores[j].reshape(len(subset), -1),
                        0.99,
                        axis=1,
                        method="higher",
                    )
                    if stage == "calibration":
                        check(
                            q.max() == cut["patch"]
                            and cut["sources"]
                            == [
                                subset[u]["identity"]
                                for u in np.flatnonzero(q == q.max())
                            ],
                            c,
                        )
                    check(
                        np.array_equal(
                            (scores[j] > cut["patch"]).mean((1, 2)),
                            [float(z["patch"]) for z in subset],
                        ),
                        c,
                    )
    cats = sorted(v["category"] for v in rows(R / "test-population.csv"))
    orig = rows(P / "objects.csv")
    boot = []
    for i, c in enumerate(cats):
        labels = np.array([int(z["label"]) for z in orig if z["category"] == c])
        w = np.load(folder / (c + "-weights.npy"))
        g = np.random.default_rng(np.random.SeedSequence(420123).spawn(10)[i])
        for y in [0, 1]:
            n = int(sum(labels == y))
            check(
                np.array_equal(w[:, labels == y], g.multinomial(n, [1 / n] * n, 10000)),
                c,
            )
        boot.append(np.load(folder / (c + "-draws.npy")))
    a = np.stack(boot)
    check(a.shape == (10, 10001, 3, 6) and np.isfinite(a).all(), "complete draws")
    metrics = ["AP", "pro30", "pro05", "pixel", "patch", "rejection"]
    table = rows(R / "test-effects.csv")
    check(
        len(set((z["category"], z["method"], z["metric"]) for z in table))
        == len(table)
        == 432,
        "cells",
    )
    for c in cats + ["macro", "withoutDoll"]:
        ids = [
            j
            for j, k in enumerate(cats)
            if c == k or c == "macro" or (c == "withoutDoll" and k != "Doll")
        ]
        v = a[ids].mean(0)
        for z in table:
            if z["category"] != c:
                continue
            j = metrics.index(z["metric"])
            m = z["method"]
            k = int(m[-1])
            vals = v[:, k, j]
            if "-" in m:
                left = int(m[1])
                vals = v[:, left, j] - vals
                check(
                    int(z["wins"]) == int((a[ids, 0, left, j] > a[ids, 0, k, j]).sum()),
                    "wins",
                )
                if left == 2:
                    np.testing.assert_allclose(
                        np.percentile(vals[1:], [1.25, 98.75]),
                        [float(z[t]) for t in ["lower975", "upper975"]],
                        atol=1e-13,
                        rtol=0,
                    )
            np.testing.assert_allclose(
                [vals[0], *np.percentile(vals[1:], [2.5, 97.5])],
                [float(z[t]) for t in ["point", "low", "high"]],
                atol=1e-13,
                rtol=0,
            )
    for z in rows(R / "test-operating.csv"):
        check(float(z[z["base"] + "_fpr"]) <= float(z["budget"]), "budget")
    for z in rows(R / "test-diagnostics.csv"):
        if z["method"] == "R0":
            ref = next(
                v
                for v in rows(P / "maps.csv")
                if v["category"] == z["category"] and v["method"] == "H5"
            )
            check(
                abs(float(z["conditional"]) - float(ref["conditional"])) <= 1e-7,
                "conditional",
            )
    print(
        "PASS: bindings, seals, stratified weights, 432 estimates and intervals, budgets, conditional AP"
    )


if __name__ == "__main__":
    main()
