"""Read only. Check sealed artifacts, balanced inclusion and paired intervals."""

import hashlib
import csv
import json
from pathlib import Path
import numpy as np
from tools.attribution import miispr_math as mm

R = Path("results/multi_illumination_residual")
E = Path("/mnt/e/date/task-013")


def read(name):
    return json.loads((R / (name + ".json")).read_bytes())


def rows(name):
    with (R / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(cond, why):
    if not cond:
        raise ValueError(why)


def main():
    for stage in ["probe", "fit", "calibration", "development", "test"]:
        seal = read(stage + "-seal")
        for k, v in seal["outputs"].items():
            check(
                hashlib.sha256((R / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                == v,
                k,
            )
        folder = E / seal["attempt"]
        for k, v in seal["external"].items():
            file = folder / k
            with file.open("rb") as f:
                check(
                    file.stat().st_size == v["bytes"]
                    and hashlib.file_digest(f, "sha256").hexdigest() == v["sha256"],
                    k,
                )
        print(stage, seal["status"], len(seal["outputs"]), len(seal["external"]))
    population = rows("test-population")
    cats = sorted(z["category"] for z in population)
    cubes = []
    for i, c in enumerate(cats):
        objects = rows("test-objects-" + c)
        ids = [z["identity"] for z in objects if z["method"] == "M0"]
        for method in mm.KEYS:
            check(
                ids == [z["identity"] for z in objects if z["method"] == method], method
            )
        plans = read(c + "-design")
        for j, plan in enumerate(plans):
            with np.load(E / read("fit-seal")["attempt"] / f"{c}-{j}-lights.npz") as f:
                check(mm.design(f["0"], i, j) == plan["design"], "plan")
            mm.validate(plan["design"])
        labels = np.array([int(z["label"]) for z in objects if z["method"] == "M0"])
        rng = np.random.default_rng(np.random.SeedSequence(420123).spawn(10)[i])
        w = np.load(folder / (c + "-weights.npy"))
        for y in (0, 1):
            n = int((labels == y).sum())
            check(
                np.array_equal(
                    w[:, labels == y], rng.multinomial(n, [1 / n] * n, 10000)
                ),
                c,
            )
        cubes.append(np.load(folder / (c + "-draws.npy")))
    cube = np.stack(cubes)
    check(cube.shape == (10, 10001, 7, 6) and np.isfinite(cube).all(), "draws")
    effects = rows("test-effects")
    check(
        len({(v["category"], v["metric"], v["method"]) for v in effects})
        == len(effects)
        == 990,
        "effects",
    )
    for cat, a in zip(cats + ["macro"], cubes + [cube.mean(0)]):
        for v in effects:
            if v["category"] != cat:
                continue
            key = v["method"].split("-")
            i = ["AP", "pro30", "pro05", "pixel", "patch", "rejection"].index(
                v["metric"]
            )
            col = a[:, mm.KEYS.index(key[0]), i]
            if len(key) == 2:
                col = col - a[:, mm.KEYS.index(key[1]), i]
                if cat == "macro":
                    check(
                        int(v["wins"])
                        == sum(
                            cube[:, 0, mm.KEYS.index(key[0]), i]
                            > cube[:, 0, mm.KEYS.index(key[1]), i]
                        ),
                        "wins",
                    )
            np.testing.assert_allclose(
                [col[0], *np.quantile(col[1:], [0.025, 0.975, 0.0125, 0.9875])],
                [float(v[k]) for k in ["point", "low", "high", "lower975", "upper975"]],
                rtol=0,
                atol=1e-13,
            )
    for v in rows("test-operating"):
        check(float(v[v["base"] + "_fpr"]) <= float(v["budget"]), "FPR")
    print("PASS: 120 designs, weights, 990 intervals, FPR budgets")


if __name__ == "__main__":
    main()
