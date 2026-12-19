"""CPU-only recovery audit. No test assets or torch required."""

from pathlib import Path
import numpy as np
from . import connected_reconstruction_verify as v
from .connected_reconstruction_verify import read, rows, sha, verify

R = v.R / "recovery"


def check_bands(records):
    groups = {(z["category"], z["method"], z["band"], z["lamps"]): z for z in records}
    verify(len(groups) == len(records) == 2700, "bands")
    for (c, m, b, l), row in groups.items():
        fields = ["n", "K", "added", "cleared", "added_J", "cleared_J"]
        for k in fields:
            verify(0 <= int(row[k]) <= int(row["n"]), "bounds")
            if l == "all":
                verify(
                    sum(
                        int(groups[c, m, b, j][k])
                        for j in ("0-0", "1-3", "4-6", "7-10")
                    )
                    == int(row[k]),
                    "lamps",
                )
        for ref, suf in (("P", ""), ("J", "_J")):
            verify(
                int(row["K"]) - int(groups[c, ref, b, l]["K"])
                == int(row["added" + suf]) - int(row["cleared" + suf]),
                "delta",
            )
        if m == "R":
            verify(int(row["added_J"]) == 0, "R subset")


def check_effects(path):
    macro = rows(path / "test-effects-macro.csv")
    cats = sorted(
        p.stem.split("-")[-1]
        for p in path.glob("test-effects-*.csv")
        if not p.stem.endswith("macro")
    )
    by = {
        c: {(r["method"], r["metric"]): r for r in rows(path / f"test-effects-{c}.csv")}
        for c in cats
    }
    verify(len(cats) == 10, "categories")
    for z in macro:
        k, m = z["method"], z["metric"]
        values = [by[c][k, m]["point"] for c in cats]
        if all(values):
            pts = np.array(values, float)
            verify(abs(pts.mean() - float(z["point"])) < 1e-10, "macro")
            if "-" in k:
                a, b = k.split("-")
                verify(
                    np.allclose(
                        pts,
                        [
                            float(by[c][a, m]["point"]) - float(by[c][b, m]["point"])
                            for c in cats
                        ],
                        atol=1e-10,
                        rtol=0,
                    ),
                    "pair",
                )
                verify(
                    int(z["wins"]) == sum(pts > 0) and int(z["losses"]) == sum(pts < 0),
                    "wins",
                )
    return len(macro)


def main():
    conf = read(R / "manifest.json")
    for p, d in conf["binding"].items():
        verify(sha(Path(p)) == d, p)
    seal = read(R / "test-seal.json")
    verify(
        seal["config"] == sha(R / "manifest.json") and seal["attempt"] == 2, "config"
    )
    verify(
        read(R / "launch.json")["input"] == seal["input"]
        and read(R / "launch.json")["manifest"] == seal["config"],
        "claim",
    )
    for k, d in seal["outputs"].items():
        verify(sha(R / k) == d, k)
    v.test_tables("development")
    v.R = R
    v.test_tables("test")
    check_bands(rows(R / "test-mechanism.csv"))
    print("macro rows", check_effects(R))
    for z in rows(R / "test-operating.csv"):
        for a, b, c in [
            ("tp", "positives", "recall"),
            ("fp", "background", "background_fpr"),
            ("normal_fp", "normal_pixels", "normal_fpr"),
        ]:
            verify(abs(int(z[a]) / int(z[b]) - float(z[c])) < 1e-12, c)
    print("PASS")


if __name__ == "__main__":
    main()
