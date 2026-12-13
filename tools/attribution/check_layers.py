"""Post-seal verification of normal outputs only, including independent paired intervals."""

from tools.attribution.layer_match import (
    R,
    ROOT,
    t,
    n,
    check,
    enable_offline,
    METHODS,
    LAYERS,
    CATS,
    table,
)
import numpy as np


def main():
    enable_offline()
    hist = t.read(R / "audit.json")
    check(t.sha(ROOT / "audit1/audit.json") == t.sha(R / "audit.json"), "audit copy")
    check(len(hist["files"]) == 280 and len(hist["caches"]) == 20, "audit")
    total = 0
    comparison = []
    details = []
    dims = []
    dev = []
    cuts = t.read(R / "thresholds.json")
    folds = t.read(t.FOLDS)["folds"]
    for phase in t.ROLES:
        seal = t.read(R / (phase + "-seal.json"))
        folder = ROOT / seal["attempt"]
        for key, val in seal["external"].items():
            check(t.sha(folder / key) == val, key)
            total += 1
        for key, val in seal["outputs"].items():
            check(t.text_sha(R / key) == val, key)
        regress = t.records(R / (phase + "-regression.csv"))
        check(
            len(regress) == 10
            and all(
                v["rank"] == "True"
                and max(float(v["lamp_error"]), float(v["score_error"])) <= 2e-6
                for v in regress
            ),
            "regression",
        )
        fit = t.read(R / "fit.json")
        source = t.read(R / (phase + ".json"))
        for ci, c in enumerate(CATS):
            names = folds[c][phase]
            with np.load(folder / (c + ".npz")) as f:
                check(f["ids"].tolist() == names, "order")
                for k in LAYERS:
                    if k == "M8":
                        p, _ = t.verify_archive(phase, c, names)
                        with np.load(p) as z:
                            lamps = z["diagnostics"][..., 28:38]
                            check(
                                np.array_equal(f[k], z["raw"][:, :, 2]), "archive raw"
                            )
                    else:
                        lamps = np.load(folder / (c + "-" + k + "-lights.npy"))
                    err = float(abs(lamps.astype(float).mean(-1) - f[k]).max())
                    check(err <= 2e-6, "light mean")
                    dims.append(
                        dict(
                            category=c,
                            phase=phase,
                            method=k,
                            error=err,
                            scale=fit[c]["scale"][k],
                            seconds=source[c]["stats"][k]["seconds"],
                        )
                    )
                    if phase == "fit":
                        check(
                            fit[c]["scale"][k]
                            == max(1e-6, float(np.median(f[k].mean(-1)))),
                            "scale",
                        )
                check(
                    np.array_equal(f["Mavg"], (f["M4"] + f["M8"] + f["M12"]) / 3),
                    "average",
                )
                ref = fit[c]["scale"]
                check(
                    np.array_equal(
                        f["Mscale"],
                        ref["M8"] * (sum(f[k] / ref[k] for k in LAYERS) / 3),
                    ),
                    "scale mixture",
                )
                if phase == "fit":
                    continue
                risks = {}
                for k in METHODS:
                    x = f[k]
                    score = sum(x[:, j].max(1) for j in range(12)) / 12
                    check(np.array_equal(score, f[k + "_score"]), "ordered")
                    threshold = cuts[c][k]
                    if phase == "calibration":
                        check(
                            np.sort(x.reshape(6, -1), axis=1)[
                                :, int(np.ceil(0.99 * 3071))
                            ].max()
                            == threshold["patch"]
                            and score.max() == threshold["object"],
                            "cut",
                        )
                    p = (x > threshold["patch"]).sum((1, 2))
                    o = score > threshold["object"]
                    risks[k] = np.column_stack([p / 3072, o])
                    rows = [
                        v
                        for v in t.records(R / (phase + "-objects.csv"))
                        if v["category"] == c and v["method"] == k
                    ]
                    check(
                        len(rows) == len(names)
                        and all(
                            int(v["object"]) == o[i]
                            and int(v["patch_count"]) == p[i]
                            and v["identity"] == names[i]
                            for i, v in enumerate(rows)
                        ),
                        "risk",
                    )
                if phase != "development":
                    continue
                for i in np.where(risks["Mavg"][:, 1] != risks["M8"][:, 1])[0]:
                    for k in METHODS:
                        details.append(
                            dict(
                                category=c,
                                identity=names[i],
                                method=k,
                                score=f[k + "_score"][i],
                                cut=cuts[c][k]["object"],
                                exceeds=int(risks[k][i, 1]),
                            )
                        )
                w = np.load(folder / (c + "-weights.npy"))
                rng = np.random.default_rng(
                    np.random.SeedSequence(420104).spawn(10)[ci]
                )
                m = len(names)
                check(
                    np.array_equal(w, rng.multinomial(m, [1 / m] * m, 10000)), "weights"
                )
                diff = risks["Mavg"] - risks["M8"]
                dev.append(
                    np.vstack([diff.mean(0), np.einsum("ij,jk->ik", w, diff) / m])
                )
    rows = t.records(R / "intervals.csv")
    for c, sample in zip(CATS + ["macro"], dev + [np.mean(dev, axis=0)], strict=True):
        for j, key in enumerate(["patch", "object"]):
            v = next(v for v in rows if v["category"] == c and v["metric"] == key)
            observed = [sample[0, j], *np.percentile(sample[1:, j], [2.5, 97.5])]
            comparison.append(
                float(
                    abs(
                        np.array(observed)
                        - [float(v[k]) for k in ("delta", "lower", "upper")]
                    ).max()
                )
            )
    check(
        max(comparison) < 1e-12
        and rows[-1]["category"] == "macro"
        and float(rows[-1]["upper"]) > 0.05
        and seal["decision"] == "STOP_NORMAL_RISK",
        "decision",
    )
    table("changed-objects.csv", details)
    table("cost.csv", dims)
    n.write(
        R / "verification.json",
        dict(
            normal_files=total,
            intervals=len(comparison),
            error=max(comparison),
            normal_objects=299,
            status="PASS",
            decision=seal["decision"],
            E3="NOT_RUN",
        ),
    )


if __name__ == "__main__":
    main()
