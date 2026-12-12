"""Summarize sealed TASK-009A category outputs, with no score fitting."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from tools.attribution.ap_diagnosis import CATS, F, R, project, read, sha, rates


def table(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        w.writeheader()
        w.writerows(records)


def pooled(root, method):
    banks = [
        [np.load(root / c / f"{method}-{k}.npy", mmap_mode="r") for c in CATS]
        for k in range(7)
    ]
    sizes = np.array([sum(map(len, b)) for b in banks])

    def above(t):
        return np.array([sum(len(a) - a.searchsorted(t) for a in b) for b in banks])

    pos = np.sort(np.concatenate(banks[0]))[::-1]
    n = int(np.ceil(sizes.sum() * 0.01))
    best = np.empty(0, dtype=pos.dtype)
    for b in banks:
        for a in b:
            best = np.concatenate([best, a[-n:]])
            if len(best) > n:
                best = np.partition(best, -n)[-n:]
    ts = [pos[int(np.ceil(r * len(pos))) - 1] for r in F["recall"]] + [best.min()]
    return [
        dict(category="pool", method=method, target=r, **rates(above(t), sizes, t))
        for r, t in zip(F["recall"] + ["top1%"], ts, strict=True)
    ]


def effect(a, b, r):
    d = project(a - b, r)
    d[..., 0] *= -1
    assert np.max(abs(d[..., 1:].sum(-1) - d[..., 0])) < 1e-9
    return np.concatenate([d, d[..., 1:4].sum(-1, keepdims=True)], -1)


def summarize(root, out):
    out.mkdir()
    docs = {c: read(root / c / "done.json") for c in CATS}
    for c, d in docs.items():
        assert all(sha(root / c / p) == v for p, v in d["external"].items())
        d["receipt"] = sha(root / c / "done.json")
    assert [
        sum(d[k] for d in docs.values())
        for k in ("objects", "normal", "views", "pixels", "positive")
    ] == [699, 200, 8388, 420876288, 88383]
    assert sum(len(d["disagreements"]) for d in docs.values()) == 1820
    metrics = []
    ops = []
    regions = []
    loss = []
    contrasts = []
    ci = []
    pairs = []
    diff = []
    samples = {}
    for c, d in docs.items():
        a, b = [np.load(root / c / (k + ".npy")) for k in F["primary"]]
        samples[c] = a - b
        pairs.extend(dict(category=c, **row) for row in d.pop("paired"))
        diff.extend(
            dict(category=c, object_sha256=i, angle=j, metadata=z, nonempty=n)
            for i, j, z, n in d.pop("disagreements")
        )
        methods = d.pop("metrics")
        for k, v in methods.items():
            key = dict(category=c, method=k)
            ops.extend(dict(**key, **row) for row in v.pop("recalls"))
            ops.append(dict(**key, target="top1%", **v.pop("top")))
            regions.extend(
                dict(**key, limit=t, **row) for t, row in v.pop("region").items()
            )
            if "frozen" in v:
                regions.append(dict(**key, limit="frozen", **v.pop("frozen")))
            for r in F["radii"]:
                z = project(np.array(v["loss"]), r)
                sizes = project(np.array(d["sizes"]), r)
                loss.append(
                    dict(
                        **key,
                        radius=r,
                        **dict(zip("PABCD", z)),
                        **{"n" + j: int(s) for j, s in zip("PABCD", sizes)},
                    )
                )
            metrics.append(dict(**key, **{t: q for t, q in v.items() if t != "loss"}))
        for r in F["radii"]:
            for k, other in [("T2", "INP-Former"), ("T1", "T2")]:
                e = effect(
                    np.array(methods[k]["loss"]), np.array(methods[other]["loss"]), r
                )
                contrasts.append(
                    dict(
                        category=c,
                        radius=r,
                        contrast=other + "-" + k,
                        **dict(zip(["gap", "A", "B", "C", "D", "ABC"], e)),
                    )
                )
    for subset in ("all", "noDoll"):
        cats = [c for c in CATS if subset == "all" or c != "Doll"]
        for r in F["radii"]:
            e = np.stack([effect(samples[c], 0, r) for c in cats])
            avg = e.mean(0)
            for j, k in enumerate(["gap", "A", "B", "C", "D", "ABC"]):
                low, high = np.quantile(avg[1:, j], [0.025, 0.975])
                ci.append(
                    dict(
                        subset=subset,
                        radius=r,
                        term=k,
                        estimate=avg[0, j],
                        low=low,
                        high=high,
                        positive=int((e[:, 0, j] > 0).sum()),
                        valid=len(avg) - 1,
                        closure=np.max(abs(avg[:, 0] - avg[:, 1:5].sum(1))),
                    )
                )
        for k in sorted({v["method"] for v in metrics}):
            vals = [v for v in metrics if v["method"] == k and v["category"] in cats]
            metrics.append(
                dict(
                    category=subset,
                    method=k,
                    **{
                        j: np.mean([v[j] for v in vals])
                        for j in (
                            "ap",
                            "within_ap",
                            "angle_ap",
                            "peak_mean",
                            "hit14",
                            "peak_ties",
                        )
                    },
                )
            )
        for records, keys, values in [
            (loss, ["method", "radius"], list("PABCD")),
            (contrasts, ["contrast", "radius"], ["gap", "A", "B", "C", "D", "ABC"]),
        ]:
            for tags in sorted({tuple(v[k] for k in keys) for v in records}):
                vals = [
                    v
                    for v in records
                    if v["category"] in cats and tuple(v[k] for k in keys) == tags
                ]
                records.append(
                    dict(
                        category=subset,
                        **dict(zip(keys, tags)),
                        **{j: np.mean([v[j] for v in vals]) for j in values},
                    )
                )
    for k in F["primary"] + F["controls"]:
        ops.extend(pooled(root, k))
    for name, records in dict(
        metrics=metrics,
        operating=ops,
        regions=regions,
        loss=loss,
        contrasts=contrasts,
        intervals=ci,
        paired=pairs,
        disagreements=diff,
    ).items():
        table(out / (name + ".csv"), records)
    (out / "assets.json").write_text(json.dumps(docs, indent=2))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), R / "ap_diagnosis" / "tables")
