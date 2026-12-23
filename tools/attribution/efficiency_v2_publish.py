"""Convert sealed TASK-021 V2 tables into audited setup summaries and SVGs.

Input: the production latency.csv, budgets.json, timings.json, costs.json,
diagnostics.json and warmups.json from one successful benchmark. The separate
independent audit runs first. No assets, reference arrays or images are read.
Raw ledgers are not rewritten. Output must not exist and is created by atomic
directory rename after the audit, normalization and rendering all succeed.
"""
import argparse
import csv
import io
import subprocess
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

from . import efficiency_costs as costs
from . import efficiency_figures as figures
from .efficiency_stats import BUDGET, CATEGORIES, METHODS

AP_COMMIT = "ec782275edfc92e64a13e619aecb1ea378333828"
AP_PATH = "results/complementary_phases/e3-v1/points.csv"
AP_SOURCE = f"https://github.com/xinnan369/anomaly/blob/{AP_COMMIT}/{AP_PATH}"
NAMES = ("latency.csv", "budgets.json", "timings.json", "costs.json", "diagnostics.json", "warmups.json",
         "bank-bindings.json", "bank-gate-bindings.json")
REQUIRED = set(figures.STAGES) - {"sort"}
NA = {"status": "not_applicable"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(v, label, *, positive=False):
    require(type(v) in (float, int) and math.isfinite(v) and
            (v > 0 if positive else v >= 0), f"invalid {label}")
    return v


def layout(raw):
    require(type(raw) is dict and set(raw) == set(CATEGORIES), "invalid class coverage")
    require(all(type(m) is dict and set(m) == set(METHODS) for m in raw.values()),
            "invalid method coverage")


def historical_ap(repo):
    """Reduce only the pinned public class-level point table, never model data."""
    raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{AP_COMMIT}:{AP_PATH}"])
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    found = {}
    for row in rows:
        c, m = row["category"], row["method"]
        if m not in METHODS:
            continue
        if c == "macro":
            # Never substitute a different aggregation for equal class weights.
            continue
        require(c in CATEGORIES and (c, m) not in found, "invalid historical AP cohort")
        ap = number(float(row["AP"]), "historical AP")
        require(ap <= 1, "historical AP scale")
        found[c, m] = ap
    require(len(found) == len(CATEGORIES) * len(METHODS), "incomplete historical AP cohort")
    return dict(source=AP_SOURCE, public_points_sha256=sha256(raw).hexdigest(),
                macro_pixel_ap_percent={m: 100 * math.fsum(found[c, m] for c in CATEGORIES)
                                        / len(CATEGORIES) for m in METHODS},
                scope="Historical TASK-019 already-seen data; never re-estimated by TASK-021")


def normalize_costs(raw, bindings=None):
    layout(raw)
    out = {}
    for category in CATEGORIES:
        rows = raw[category]
        for m, row in rows.items():
            number(row["bank_seconds"], "bank_seconds", positive=True)
            require(all(type(row[k]) is int and row[k] > 0 for k in
                        ("bank_bytes", "bank_reads", "bank_encoded", "bank_batches", "files")),
                    "invalid bank resource counts")
            require(row["bank_encoded"] == 18 * BUDGET[m] and row["bank_reads"] == 18 * 120,
                    "invalid bank image counts")
            hashes = row["bank_digests"]
            require(type(hashes) is list and len(hashes) == row["files"] and all(
                type(x) is list and len(x) == 2 and type(x[0]) is str and x[0]
                and "/" not in x[0] and chr(92) not in x[0]
                and type(x[1]) is str and len(x[1]) == 64
                and set(x[1]).issubset("0123456789abcdef") for x in hashes
            ) and len({x[0] for x in hashes}) == len(hashes), "invalid bank digest trace")
            if bindings is not None:
                registered = bindings[category][m]
                expected = {f"{r['view']:02d}-{r['phase']}.npy": r["sha256"] for r in registered}
                require(dict(hashes) == expected and row["bank_bytes"] == sum(r["bytes"] for r in registered),
                        "measured bank cost does not bind to validated library files")
            if m != "P":
                require(row.get("shared_with") is None, "unexpected shared bank source")
        p = {k: v for k, v in rows["P"].items() if k != "shared_with"}
        require(rows["P"].get("shared_with") == "B" and p == rows["B"],
                "P is not bound to the measured B bank")
        result = {"shared": {"bp_bank": rows["B"]["bank_seconds"],
                             "bp_gamma": rows["B"].get("gamma_seconds")}}
        if result["shared"]["bp_gamma"] is not None:
            number(result["shared"]["bp_gamma"], "B/P gamma time")
        for m, row in rows.items():
            entry = {
                "bank_seconds": {"shared": "bp_bank"} if m in ("B", "P") else row["bank_seconds"],
                # Streaming has no separate one-time load; query transfer remains in latency.
                "initial_load_seconds": NA,
                "design_seconds": NA,
                "gamma_seconds": {"shared": "bp_gamma"} if m in ("B", "P") else row.get("gamma_seconds"),
            }
            if m == "C20":
                d = row["fit_design"]
                measured = number(d["seconds"], "C20 fit design time", positive=True)
                require(row["design_seconds"] == measured, "C20 fit design disagreement")
                inner = number(d["gamma_seconds_shared"], "included gamma time")
                require(0 < inner <= measured and row.get("gamma_seconds") in (None, inner),
                        "C20 design gamma overlaps or disagrees")
                entry["design_seconds"] = measured
                entry["gamma_seconds"] = {"status": "included", "in": "design_seconds"}
            else:
                require(row.get("design_seconds", 0) == 0 and "fit_design" not in row,
                        "unexpected separate design time")
                if m not in ("B", "P") and entry["gamma_seconds"] is not None:
                    number(entry["gamma_seconds"], f"{m} gamma time")
            result[m] = entry
        out[category] = result
    return out


def frozen_configuration_only(charges):
    """Different scenario: supplied setup parameters, only rebuild selected bank."""
    return {c: {**{m: {**charges[c][m], "design_seconds": NA, "gamma_seconds": NA}
                    for m in METHODS},
                "shared": {"bp_bank": charges[c]["shared"]["bp_bank"]}} for c in CATEGORIES}


def normalize_diagnostics(raw):
    layout(raw)
    out = {}
    for c in CATEGORIES:
        out[c] = {}
        for m, row in raw[c].items():
            seg = row["segments"]
            require(type(seg) is dict and REQUIRED <= set(seg) <= set(figures.STAGES) and
                    (m != "P" or "sort" in seg), "missing split stage or legacy combined timing")
            require(m == "P" or seg.get("sort", 0) == 0, "unexpected whole-item sort")
            for k, v in seg.items():
                number(v, f"diagnostic stage {k}")
            wall = number(row["diagnostic_wall"], "diagnostic wall", positive=True)
            rem = number(row["unassigned"], "diagnostic unassigned")
            require(math.isclose(wall, sum(seg.values()) + rem, rel_tol=1e-9, abs_tol=5e-9),
                    "diagnostic wall identity mismatch")
            out[c][m] = dict(seg)
    return out


def normalize_warmups(raw):
    layout(raw)
    return {c: {m: number(r["seconds"], "excluded warmup wall", positive=True)
                for m, r in raw[c].items()} for c in CATEGORIES}


def _write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def publish(repo, source, output, *, audit_fn=None):
    """Only after independent audit; no fallback to unaudited figures."""
    source, output = Path(source), Path(output)
    require(not output.exists(), "refuse to overwrite existing publication")
    if audit_fn is None:
        from .efficiency_v2_audit import audit as audit_fn
    raw = {n: (source / n).read_bytes() for n in NAMES}
    receipt = audit_fn(Path(repo), source)
    require(receipt.get("status") == "PASS" and receipt.get("schedule_rows_verified") == 1475,
            "production independent audit did not pass")
    hash_index = {n: sha256(b).hexdigest() for n, b in raw.items()}
    require(all((source / n).read_bytes() == b for n, b in raw.items()),
            "sealed benchmark input changed during independent audit")
    require(all(hash_index.get(n) == digest for n, digest in receipt["inputs_sha256"].items()),
            "independent audit SHA-256 disagrees with publication snapshot")
    timing, bank, diag, warm, bindings = (json.loads(raw[n]) for n in NAMES[2:7])
    charges = normalize_costs(bank, bindings)
    split = normalize_diagnostics(diag)
    warmups = normalize_warmups(warm)
    amortization = costs.summarize(charges, timing)
    frozen_only = costs.summarize(frozen_configuration_only(charges), timing)
    frozen_only['scope'] = ('Already available frozen gamma and phase design. Rebuild bank only, then '
                            'measure queries; not a standalone from-scratch cost.')
    history = historical_ap(repo)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".publication-") as temp:
        staging = Path(temp) / "publication"
        staging.mkdir()
        files = {"independent-audit.json": receipt, "normalized-setup.json": charges,
                 "amortization-frozen-configuration.json": frozen_only,
                 "amortization.json": amortization, "split-stage-seconds.json": split,
                 "excluded-warmup-seconds.json": warmups, "historical-ap.json": history}
        for n, value in files.items():
            _write(staging / n, value)
        rendered = figures.render(timing, amortization, history['macro_pixel_ap_percent'], split, staging)
        detail = {"input_sha256": hash_index, "figures": rendered,
                  "output_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(staging.iterdir())}}
        _write(staging / "publication-receipt.json", detail)
        require(not output.exists(), "publication appeared during processing")
        staging.rename(output)
    return detail


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    x = p.parse_args(argv)
    print(json.dumps(publish(x.repo, x.source, x.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
