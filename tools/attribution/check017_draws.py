"""Audit only the sealed second attempt. Never access raw test assets."""

import argparse
from pathlib import Path
import hashlib
import numpy as np
from .audit017 import R, read, rows, verify
from .connected_reconstruction_verify import interval


def check(folder):
    seal = read(R / "test-seal.json")
    cats = sorted(z["category"] for z in rows(R / "test-population.csv"))
    for name, d in seal["external"].items():
        p = folder / name
        with p.open("rb") as h:
            verify(
                p.stat().st_size == d["bytes"]
                and hashlib.file_digest(h, "sha256").hexdigest() == d["sha256"],
                name,
            )
    total = 0
    sums = {}
    for c in cats:
        with np.load(folder / (c + "-draws.npz")) as data:
            hist = rows(R / f"test-effects-{c}.csv")
            verify(len(hist) == len(data.files) == 198, c)
            for row in hist:
                k, m = row["method"], row["metric"]
                x = data[k + "_" + m]
                verify(x.shape == (10001,), c)
                interval(x, row)
                if "-" in k:
                    a, b = k.split("-")
                    verify(
                        np.array_equal(
                            x, data[a + "_" + m] - data[b + "_" + m], equal_nan=True
                        ),
                        k,
                    )
                sums.setdefault((k, m), np.zeros_like(x))[:] += x
                total += 1
        area = rows(R / f"test-area-{c}.csv")
        bands = [
            z
            for z in rows(R / "test-mechanism.csv")
            if z["category"] == c and z["lamps"] == "all"
        ]
        for k in "ABPJIMRUQ":
            a = [r for r in area if r["method"] == k]
            b = [r for r in bands if r["method"] == k]
            for field in ("K", "added", "cleared", "added_J", "cleared_J"):
                verify(
                    sum(int(r[field]) for r in a) == sum(int(r[field]) for r in b),
                    field,
                )
            verify(
                sum(int(r["TP"]) for r in a)
                == sum(int(r["K"]) for r in b if r["band"] == "positive"),
                k,
            )
        for z in rows(R / f"test-views-{c}.csv"):
            for suf, base in [("", "KP"), ("_J", "KJ")]:
                delta = int(z["K"]) - int(z[base])
                changes = sum(
                    int(z["added" + suf + "_" + q]) - int(z["cleared" + suf + "_" + q])
                    for q in ("TP", "FP")
                )
                verify(delta == changes, "view delta")
    for r in rows(R / "test-effects-macro.csv"):
        interval(sums[r["method"], r["metric"]] / 10, r)
        total += 1
    print("PASS", len(seal["external"]), "files", total, "effect rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
