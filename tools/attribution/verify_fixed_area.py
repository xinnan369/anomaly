"""Read-only TASK-014 evidence check. Python standard library only, run in repo root."""

import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import mean

R = Path("results/fixed_area_localization")
H = Path("results/multi_illumination_residual")


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-10):
    if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0):
        raise ValueError((a, b))


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    if not __debug__:
        raise ValueError("Do not use optimized mode")
    cfg = read(R / "freeze.json")
    for p, d in cfg["binding"].items():
        assert digest(Path(p)) == d, p
    head = cfg["parent"]
    exe = "git"
    control = Path(".git")
    win_git = Path("/mnt/c/Program Files/Git/cmd/git.exe")
    if (
        control.is_file()
        and win_git.exists()
        and ":/" in control.read_text(encoding="utf8")
    ):
        exe = str(win_git)
    derived = read(R / "derived.json")
    assert derived["exporter"] == digest(Path("tools/attribution/export_fixed_area.py"))
    assert derived["test_seal"] == digest(R / "test-seal.json")
    for stage in ("probe", "fit", "calibration", "development", "test"):
        seal = read(R / (stage + "-seal.json"))
        assert seal["config"] == digest(R / "freeze.json")
        assert seal["stage"] == stage
        assert (
            subprocess.check_output(
                [exe, "rev-parse", seal["head"] + "~1"], text=True
            ).strip()
            == head
        )
        head = seal["head"]
        for f, h in seal["outputs"].items():
            assert digest(R / f) == h, f
        print(stage, seal["status"], len(seal["outputs"]))
        if stage != "test":
            assert seal["status"] == "PASS"
        if stage in ("probe", "fit"):
            continue
        effects = (
            {
                (r["category"], r["method"], r["metric"]): r
                for p in R.glob(stage + "-effects*.csv")
                for r in rows(p)
            }
            if stage != "calibration"
            else {}
        )
        for (c, k, m), z in effects.items():
            if c == "macro" and z["point"]:
                pts = [
                    float(b["point"])
                    for (cc, kk, mm), b in effects.items()
                    if cc != c and (kk, mm) == (k, m)
                ]
                assert len(pts) == 10
                close(z["point"], mean(pts))
                if z["wins"]:
                    assert int(z["wins"]) == sum(x > 0 for x in pts)
                if z["low"]:
                    assert (
                        float(z["lower975"])
                        <= float(z["low"])
                        <= float(z["high"])
                        <= float(z["upper975"])
                    )
        if effects:
            for k in ["point", "low", "high"]:
                close(effects["macro", "P-A", "pixel"][k], 0, 0)

        def combine(name):
            return {
                (z["identity"], z["method"]): z
                for f in R.glob(stage + "-" + name + "*.csv")
                for z in rows(f)
            }

        area = combine("area")
        comps = combine("components")
        ids = {u for u, k in area}
        assert len(ids) == dict(calibration=60, development=59, test=699)[stage]
        assert len(area) == len(ids) * 7 == len(comps)
        for u in ids:
            for k, ref in (("P", "A"), ("U", "A"), ("V", "A"), ("Q", "B")):
                assert area[u, k]["K"] == area[u, ref]["K"]
                if k == "V":
                    assert comps[u, k]["areas"] == comps[u, ref]["areas"]
                values = list(map(int, comps[u, k]["areas"].split()))
                assert len(values) == 12 and sum(values) == int(area[u, k]["K"])
                if stage == "test" and k in ("P", "V"):
                    row = area[u, k]
                    assert int(row["TP"]) <= int(row["view_cap" if k == "V" else "cap"])
    assert (
        digest(R / "test-effects-macro.csv") == read(R / "derived.json")["macro_sha256"]
    )
    parent = {
        (z["category"], z["method"], z["metric"]): z["point"]
        for z in rows(H / "test-effects.csv")
    }
    for z in rows(R / "test-identity.csv"):
        c = z["category"]

        def val(k, m="AP"):
            return float(effects[c, k, m]["point"])

        close(z["equation"], val("P") - val("A"))
        close(val("rank") + val("distribution"), val("B") - val("A"))
        close(val("Bcal"), val("B"))
        for k, old in (("A", "M0"), ("B", "M2")):
            for m in ("AP", "pro30", "pro05", "pixel", "rejection"):
                close(val(k, m), parent[c, old, m], 1e-7)
        for k in ("A", "B", "P", "Q", "U", "V", "Bcal"):
            part = [
                z
                for (_, method), z in area.items()
                if method == k and z["category"] == c
            ]
            close(
                val(k, "recall"),
                sum(int(r["TP"]) for r in part) / sum(int(r["L"]) for r in part),
            )
    for key in ("P-A", "P-B", "P-U"):
        print(key, effects["macro", key, "AP"])
    print(
        "PASS. Small tables only. External arrays and sampling intervals require WSL assets."
    )


if __name__ == "__main__":
    verify()
