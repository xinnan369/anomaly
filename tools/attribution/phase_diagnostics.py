"""Post-seal, evaluator-only TASK-019 diagnostics. No inference or asset I/O."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from types import MappingProxyType

import numpy as np


def _digest(maps):
    digest = sha256()
    for name in sorted(maps):
        a = maps[name]
        digest.update(repr((name, a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class PredictionSeal:
    maps: object
    sha256: str


def seal_predictions(maps):
    """Snapshot predictions (normally one object at a time)."""
    if not {"B", "B40", "C20"} <= set(maps):
        raise ValueError("missing reference or primary prediction")
    sealed = {}
    shape = None
    for name, value in maps.items():
        a = np.ascontiguousarray(value)
        if a.ndim < 2 or not a.size or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"invalid prediction {name}")
        if shape is not None and a.shape != shape:
            raise ValueError("inconsistent prediction shapes")
        shape = a.shape
        # Backed by immutable bytes, not just a write-disabled mutable view.
        sealed[name] = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(shape)
    return PredictionSeal(MappingProxyType(sealed), _digest(sealed))


def fit_o_p99(fit_lamp_maps):
    """Higher order statistic per view/lamp; input shape (fit, ..., 10, H, W)."""
    a = np.asarray(fit_lamp_maps)
    if a.ndim < 4 or a.shape[-3] != 10 or not a.size or not np.isfinite(a).all():
        raise ValueError("invalid fit lamp maps")
    return np.quantile(a, .99, axis=(0, -2, -1), method="higher")[..., None, None]


def _lamp_count(o, t, target):
    o, t = np.asarray(o), np.asarray(t)
    if (o.ndim != len(target) + 1 or o.shape[:-3] != target[:-2]
            or o.shape[-3] != 10 or not np.isfinite(o).all() or not np.isfinite(t).all()):
        raise ValueError("invalid historical lamp scores or thresholds")
    count = np.sum(o > t, axis=-3)
    if count.shape[-2:] == target[-2:]:
        return count
    if count.shape[-2:] == (32, 32) and target[-2:] == (224, 224):
        return np.repeat(np.repeat(count, 7, axis=-2), 7, axis=-1)
    raise ValueError("unexpected historical-to-evaluation grid mapping")


def retain_b40_gain(c20, b, b40):
    """AP recovery ratio; a nonpositive or undefined denominator remains undefined."""
    if any(x is None or not isfinite(x) for x in (c20, b, b40)) or b40 <= b:
        return None
    return float((c20 - b) / (b40 - b))


def ap_comparisons(ap):
    required = ("B", "B40", "P", "C20", "R20", "D20", "H20", "V20", "Cflip")
    def delta(a, b):
        x, y = ap.get(a), ap.get(b)
        return None if x is None or y is None or not isfinite(x) or not isfinite(y) else float(x - y)
    out = {f"C20-{k}": delta("C20", k) for k in required if k != "C20"}
    out["Cflip-B"] = delta("Cflip", "B")
    out["B40-gain-retained"] = retain_b40_gain(*(ap.get(k) for k in ("C20", "B", "B40")))
    return out


def diagnostics(seal, *, historical_o, fit_p99, positive, threshold, edge_px=7,
                tail_quantile=.99):
    """Evaluate sealed 224-scale maps; tail = at/above per-view B40 higher quantile.

    Emits numerator and denominator for each stratum. Accumulation across
    objects or a class is the caller's responsibility, not inferred here.
    """
    if not isinstance(seal, PredictionSeal) or _digest(seal.maps) != seal.sha256:
        raise ValueError("diagnostics require unchanged prediction seal")
    ref = np.asarray(seal.maps["B40"], dtype=np.float64)
    positive = np.asarray(positive)
    if positive.shape != ref.shape or positive.dtype.kind != "b":
        raise ValueError("positive mask must be aligned boolean")
    if not isinstance(edge_px, int) or edge_px < 1 or not 0 <= tail_quantile <= 1:
        raise ValueError("invalid diagnostic strata")
    lamps = _lamp_count(historical_o, fit_p99, ref.shape)
    h, w = ref.shape[-2:]
    distance = np.minimum.outer(np.minimum(np.arange(h), np.arange(h)[::-1]),
                                np.minimum(np.arange(w), np.arange(w)[::-1]))
    tail_at = np.quantile(ref, tail_quantile, method="higher", axis=(-2, -1), keepdims=True)
    regions = {"all": np.ones_like(positive), "tail": ref >= tail_at,
               "edge": np.broadcast_to(distance < edge_px, ref.shape),
               "positive": positive, "background": ~positive}
    grouped = {"0": lamps == 0, "1-3": (lamps >= 1) & (lamps <= 3),
               "4-6": (lamps >= 4) & (lamps <= 6), "7-10": lamps >= 7,
               "0-3": lamps <= 3}
    errors = {}
    for key in ("B", "C20", "B40"):
        sq = (seal.maps[key].astype(np.float64) - ref) ** 2
        errors[key] = {region: {"n": int(mask.sum()),
                                "sq_error_sum": float(sq[mask].sum())}
                       for region, mask in regions.items()}
    hits = {}
    for key, t in threshold.items():
        if key not in seal.maps or not np.isfinite(t):
            raise ValueError("threshold missing corresponding sealed prediction")
        flags = seal.maps[key] > t
        hits[key] = {g: {"positive_n": int(np.count_nonzero(positive & mask)),
                         "hit_n": int(np.count_nonzero(flags & positive & mask))}
                     for g, mask in grouped.items()}
    return {"prediction_sha256": seal.sha256, "error_vs_B40": errors, "lamp_groups": hits}
