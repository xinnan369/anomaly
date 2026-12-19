"""Run from repository root. Public evidence and NumPy only."""

from pathlib import Path
import json
import numpy as np
from tools.attribution import context_stats as st

R = st.R / "recovery"


def read(name):
    return json.loads((R / name).read_bytes())


def audit():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cfg = read("freeze.json")
    assert cfg["original"] == st.digest(st.R / "freeze.json")
    for name, h in cfg["binding"].items():
        assert st.digest(Path(name)) == h, name
    assert not list(R.glob("test-*"))
    for s, state in [
        ("fit", "PASS"),
        ("calibration", "PASS"),
        ("development", "STOP_DEV_FRAGMENTATION"),
    ]:
        st.audit(s, R)
        seal = read(s + "-seal.json")
        end = read(s + "-exit.json")
        assert (
            end["exit"] == 0
            and not end["test_access"]
            and len(set(end["completed"])) == 10
        )
        assert (
            end["seal"] == st.digest(R / (s + "-seal.json")) and seal["status"] == state
        )
        errors = st.rows(R / (s + "-error.csv"))
        assert len(errors) == 480 and max(float(r["maximum"]) for r in errors) <= 2e-4
        assert sum(float(r["mean"]) * int(r["n"]) for r in errors) <= 2e-6 * sum(
            int(r["n"]) for r in errors
        )
        assert len(st.rows(R / (s + "-regression.csv"))) == 480
        assert all(
            r["finite"] == "True"
            and float(r["maximum"]) <= 2e-6
            and r["diagonal_equal"] == "True"
            and int(r["choice_changes"]) == 0
            for r in st.rows(R / (s + "-regression.csv"))
        )
        if s == "fit":
            continue
        rows = [v for p in sorted(R.glob(s + "-area-*.csv")) for v in st.rows(p)]
        assert st.totals(rows, []) == seal["summary"]
        assert len(rows) == len(st.FIXED) * (59 if s == "development" else 60)
        assert seal["summary"]["P_K"] == (117830 if s == "development" else 103456)
        for k in st.FIXED:
            vals = [v for v in rows if v["method"] == k]
            print(
                s,
                k,
                sum(int(v["K"]) > 0 for v in vals),
                *(
                    sum(int(v[field]) for v in vals)
                    for field in ("views", "K", "domains", "edge")
                ),
                max(int(v["maximum"]) for v in vals)
            )
    for c in end["completed"]:
        print(
            c,
            *(
                sum(
                    int(v["domains"])
                    for v in rows
                    if v["category"] == c and v["method"] == k
                )
                for k in ("P", "Pn", "X")
            )
        )
    for k in ("Pn", "X"):
        records = [a for a in st.rows(R / "fit-timing.csv") if a["method"] == k]
        assert len(records) == 120 and all(
            int(float(a["images"])) == 20 for a in records
        )
        times = [
            sum(float(a["seconds"]) for a in records if int(a["repeat"]) == j)
            for j in range(10)
        ]
        print(k, min(times), np.median(times), max(times))


if __name__ == "__main__":
    audit()
