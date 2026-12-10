"""Exact pooled pixel AP and fixed-bin ADEval region summaries."""

from time import perf_counter

import numpy as np
import torch

from vicad_syn.experiment import check


def ap_tables(maps, masks):
    """One key for each distinct positive score; negative-only thresholds add no AP."""
    check(maps.shape == masks.shape and maps.ndim >= 2, "missing or unaligned pixels")
    check(np.isfinite(maps).all(), "nonfinite score")
    check(np.isin(masks, (0, 1)).all(), "nonbinary mask")
    masks = masks.astype(bool, copy=False)
    keys = np.unique(maps[masks])
    positives = np.zeros((len(maps), len(keys)), np.int32)
    total = np.zeros_like(positives)
    if not len(keys):
        return positives, total
    for i, (values, labels) in enumerate(zip(maps, masks, strict=True)):
        bins = np.searchsorted(keys, values.reshape(-1), side="right")
        size = len(keys) + 1
        positives[i] = np.bincount(bins[labels.reshape(-1)], minlength=size)[1:]
        counts = np.bincount(bins, minlength=size)[1:]
        total[i] = np.cumsum(counts[::-1])[::-1]
    return positives[:, ::-1].copy(), total[:, ::-1].copy()


def ap_from_tables(positive, total, weights, device="cpu", batch=32, deadline=None):
    """Nonnegative integer copies share threshold keys, including zero-weight ties."""
    check(
        positive.shape == total.shape
        and weights.ndim == 2
        and weights.shape[1] == positive.shape[0],
        "missing or misaligned objects",
    )
    check(
        np.isfinite(weights).all()
        and (weights >= 0).all()
        and (weights == np.floor(weights)).all(),
        "invalid copy counts",
    )
    pixels = max(int(total.max(initial=0)), 1)
    check(
        int(weights.max(initial=0)) * positive.shape[0] * pixels < 2**53,
        "counts exceed exact binary64 integer capacity",
    )
    if positive.shape[1] == 0:
        return np.full(len(weights), np.nan)
    p = torch.as_tensor(positive, dtype=torch.float64, device=device)
    t = torch.as_tensor(total, dtype=torch.float64, device=device)
    results = []
    for i in range(0, len(weights), batch):
        if deadline is not None and perf_counter() > deadline:
            raise TimeoutError("exact AP exceeded frozen budget")
        w = torch.as_tensor(weights[i : i + batch], dtype=torch.float64, device=device)
        delta = w @ p
        tp = delta.cumsum(1)
        recall_total = tp[:, -1]
        intersection = w @ t
        value = (delta * tp / intersection.clamp_min(1)).sum(1) / recall_total
        results.append(value.cpu().numpy())
    return np.concatenate(results)


def pooled_ap(maps, masks):
    p, t = ap_tables(maps, masks)
    return float(ap_from_tables(p, t, np.ones((1, len(maps)), dtype=np.int64))[0])


def bootstrap_weights(labels, rng, draws):
    labels = np.asarray(labels)
    check(labels.ndim == 1 and set(labels) == {0, 1}, "missing object stratum")
    weights = np.zeros((draws, len(labels)), dtype=np.int16)
    for value in (0, 1):
        members = np.flatnonzero(labels == value)
        weights[:, members] = rng.multinomial(
            len(members), np.full(len(members), 1 / len(members)), size=draws
        )
    return weights


def integrate_histograms(positive, negative, limit):
    """ADEval histogram order with linear interpolation at the requested FPR."""
    fpr = np.cumsum(negative[..., ::-1], axis=-1)[..., :-1] / negative.sum(
        axis=-1, keepdims=True
    )
    pro = np.cumsum(positive[..., ::-1], axis=-1)[..., :-1] / positive.sum(
        axis=-1, keepdims=True
    )
    # Ascending FPR order. Upcoming vertices with the same FPR contribute zero area.
    lo, hi = fpr[..., :-1], fpr[..., 1:]
    left, right = pro[..., :-1], pro[..., 1:]
    width = hi - lo
    cut = np.clip(limit - lo, 0, width)
    fraction = np.divide(cut, width, out=np.zeros_like(cut), where=width > 0)
    return ((left + left + (right - left) * fraction) * cut / 2).sum(axis=-1) / limit


def region_histograms(maps, masks, device):
    """Use the pinned CUDA accumulator at common class bounds for every object."""
    from adeval.iterative_cuda import EvalAccumulator

    low, high = float(maps.min()) - 1e-9, float(maps.max()) + 1e-9
    acc = EvalAccumulator(0.0, 1.0, low, high, nstrips=50)
    pos, neg = [], []
    full = EvalAccumulator(0.0, 1.0, low, high, nstrips=50)
    for array, label in zip(maps, masks, strict=True):
        acc.reset()
        acc.add_anomap_batch(
            torch.as_tensor(array, device=device),
            torch.as_tensor(label, dtype=torch.uint8, device=device),
        )
        curve = acc._pixel_acc
        pos.append(curve.weighted_pos_stat.cpu().numpy().copy())
        neg.append(curve.weighted_neg_stat.cpu().numpy().copy())
        for key in ("weighted_pos_stat", "weighted_neg_stat"):
            getattr(full._pixel_acc, key).add_(getattr(curve, key))
    pos, neg = np.stack(pos), np.stack(neg)
    official = full._aupro()
    reconstructed = integrate_histograms(pos.sum(0), neg.sum(0), 0.3)
    check(
        np.isfinite(official) and abs(official - reconstructed) < 1e-10,
        "ADEval curve integral mismatch",
    )
    return pos, neg, float(official)
