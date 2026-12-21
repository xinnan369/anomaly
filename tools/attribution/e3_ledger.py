"""Bounded E3 score ledger adapter. All generated ledgers are private."""
import gzip
import json

import numpy as np

from .e3_prepare import require
from .phase_evaluation import METHODS
from . import stable_e0


def check_row(row, weights, method, j):
    require(row["tag"] == f"{method}/{j}" and row["weights"] == weights.tolist(),
            "wrong method or paired draw")
    raw = row["official30"]
    trigger = row["trigger"]
    stable, small = row["stable30"], row["historical05"]
    require(np.isfinite([stable, small]).all() and
            np.allclose([stable, small], row["independent"], atol=1e-10, rtol=0),
            "integral disagreement")
    if trigger is True:
        z = row["cut"]
        require(raw == "nan" and len(row["trace"]) == len(row["warnings"]) == 1 and
                row["trace"][0]["rect_ratio"] == "nan" and
                row["warnings"][0][1] == 302 and z["width"] > 0 and
                z["left"][0] <= .30 < z["right"][0] and z["denominator"] == 0 and
                z["left"][1] == z["right"][1] == 0, "unqualified correction")
    else:
        require(trigger is False and raw == stable, "raw value not preserved")


def stream_method(path, method, hist, bounds, weights, check):
    """Use the unchanged CUDA evaluator for identity and every actual resample.

    weights includes identity. Caller retains class bounds and histograms privately.
    No fallback and no repairs here. v5 performs the full source/trace checks.
    """
    require(method in METHODS and weights.shape == (10001, len(hist)) and
            weights.dtype.kind in "iu" and weights.min() >= 0 and
            np.all(weights[0] == 1), "draw matrix")
    out = np.empty((len(weights), 4), dtype=np.float64)
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=1) as log:
        for j, w in enumerate(weights):
            check()
            rows = []
            try:
                stable_e0.score(hist, w.tolist(), "cuda", bounds, rows, f"{method}/{j}")
                row, = rows
                check_row(row, w, method, j)
            finally:
                for item in rows:
                    log.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
            out[j] = (float(row["official30"]), row["stable30"],
                      row["historical05"], int(row["trigger"]))
    return dict(official30=out[:, 0], pro30=out[:, 1], pro05=out[:, 2],
                trigger=out[:, 3].astype(bool))


def audit_log(path, method, weights):
    """Check row coverage and paired draw alignment. Not a pixel-level recomputation."""
    counts = dict(point=0, resamples=0, point_trigger=0, resample_trigger=0)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for j, (line, w) in enumerate(zip(stream, weights, strict=True)):
            row = json.loads(line)
            check_row(row, w, method, j)
            counts["resamples" if j else "point"] += 1
            counts["resample_trigger" if j else "point_trigger"] += int(row["trigger"])
    return counts
