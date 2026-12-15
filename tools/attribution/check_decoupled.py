from pathlib import Path
import hashlib
import json
import csv
import numpy as np

p = Path("results/decoupled_endpoints")


def read(name):
    return list(csv.DictReader((p / (name + ".csv")).open()))


if __name__ == "__main__":
    s = json.loads((p / "test-seal.json").read_bytes())
    for name, h in s["outputs"].items():
        assert (
            hashlib.sha256((p / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == h
        )
    root = (
        Path("E:/date/task-011b")
        if Path("E:/").exists()
        else Path("/mnt/e/date/task-011b")
    ) / s["attempt"]
    for name, r in s["external"].items():
        b = (root / name).read_bytes()
        assert len(b) == r["bytes"] and hashlib.sha256(b).hexdigest() == r["sha256"]
    o = read("objects")
    assert len(o) == len({i["identity"] for i in o}) == 699
    assert all(
        int(i["trigger"]) == (float(i["score"]) > float(i["threshold"])) for i in o
    )
    c = read("coverage")
    for row in c:
        if row["category"] == "macro":
            continue
        sel = [i for i in o if row["category"] in ("micro", i["category"])]

        def value(i):
            k = row["metric"]
            return (
                (1 - int(i["label"]))
                if k == "fpr"
                else int(i["label"])
                if k == "recall"
                else int(i[k])
            )

        assert sum(value(i) for i in sel) == int(row["total"])
        assert sum(value(i) * int(i["trigger"]) for i in sel) == int(row["triggered"])
    for i in read("maps"):
        if i["category"] == "macro":
            continue
        assert float(i["rejection"]) <= float(i["maximum_recall"]) + 1e-12
        if i["conditional"]:
            assert (
                abs(
                    float(i["rejection"])
                    - float(i["maximum_recall"]) * float(i["conditional"])
                )
                < 1e-12
            )
    for i in read("operating"):
        assert float(
            i["normal_fpr" if i["base"] == "normal" else "background_fpr"]
        ) <= float(i["budget"])
        assert int(i["tp"]) <= int(i["positives"])

    def output(name, rows):
        if (p / name).exists():
            assert read(name[:-4]) == [{k: str(v) for k, v in r.items()} for r in rows]
            return
        with (p / name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    cats = sorted({v["category"] for v in o})
    summary = []
    for cat in cats + ["micro"]:
        sub = [i for i in o if cat == "micro" or i["category"] == cat]
        row = dict(category=cat)
        for y, gate, name in [(0, 0, "tn"), (0, 1, "fp"), (1, 0, "fn"), (1, 1, "tp")]:
            group = [
                i for i in sub if int(i["label"]) == y and int(i["trigger"]) == gate
            ]
            row[name] = len(group)
            if y:
                row[name + "_empty"] = sum(int(i["pixels"]) == 0 for i in group)
                for k in ["nonempty", "pixels", "all", "tiny", "small", "large"]:
                    row[name + "_" + k] = sum(int(i[k]) for i in group)
        row["normal_routed_pixels"] = row["fp"] * 12 * 224**2
        summary.append(row)
    print(summary[-1])
    output("confusion.csv", summary)
    points = []
    for method in ["H5", "H0"]:
        for base in ["normal", "background"]:
            for budget in [0.001, 0.01, 0.05]:
                group = [
                    i
                    for i in read("operating")
                    if i["base"] == base
                    and float(i["budget"]) == budget
                    and i["method"] == method
                ]
                assert len(group) == 10
                row = dict(
                    method=method,
                    base=base,
                    budget=budget,
                    all_admitted=sum(not i["strict_cut"] for i in group),
                )
                for k in ["normal_fpr", "background_fpr", "recall", "pro", "fraction"]:
                    row[k] = np.mean([float(i[k]) for i in group])
                points.append(row)
    output("operating-macro.csv", points)
    for cat in cats:
        with np.load(root / (cat + "-draws.npz")) as z:
            for i in read("paired"):
                if i["category"] != cat:
                    continue
                v = z[i["metric"]]
                draws = v[1:][np.isfinite(v[1:])]
                assert len(draws) == int(i["valid"])
                if len(draws):
                    np.testing.assert_allclose(
                        np.percentile(draws, [2.5, 97.5]),
                        [float(i["low"]), float(i["high"])],
                        atol=1e-12,
                    )
    print(
        "PASS", len(s["external"]), len(o), len(read("paired")), len(read("operating"))
    )
