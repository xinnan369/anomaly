"""Normal-only E0 acceptance checks and exact statistics resource probe."""

from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
import torch

from tools.attribution.path_fusion import packet, score
from tools.attribution.p2_metrics import (
    ap_from_tables,
    ap_tables,
    integrate_histograms,
    region_histograms,
)
from tools.attribution.p2_run import prefetch, resize
from vicad_syn.experiment import check


def ap_regression():
    scores = np.array(
        [[0.5, 0.5, 0.1, 0.3], [0.5, 0.1, 0.2, 0.3], [0.5, 0.2, 0.5, 0.5]], np.float32
    )
    masks = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 1, 1]], np.uint8)
    weights = np.array(
        [[1, 1, 1], [2, 0, 1], [0, 7, 0], [0, 0, 0], [10000, 0, 1], [0, 0, 3]]
    )
    p, t = ap_tables(scores, masks)
    expected = []
    for w in weights:
        a = np.repeat(scores, w, axis=0).ravel()
        b = np.repeat(masks, w, axis=0).ravel()
        expected.append(average_precision_score(b, a) if b.any() else np.nan)
    by_device = {}
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        actual = ap_from_tables(p, t, weights, device)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)
        by_device[device] = len(weights)
    return by_device


def pro_regression():
    rng = np.random.default_rng(42010)
    maps = rng.random((2, 2, 32, 32), dtype=np.float32)
    masks = np.zeros(maps.shape, np.uint8)
    masks[0, 0, 2:8, 2:8] = 1
    masks[0, 0, 11:13, 11:13] = 1
    masks[1, 1, 10:14, 12:15] = 1
    pos, neg, official = region_histograms(maps, masks, "cuda")
    weights = np.array([2, 3])
    _, _, explicit = region_histograms(
        np.repeat(maps, weights, axis=0), np.repeat(masks, weights, axis=0), "cuda"
    )
    paired = integrate_histograms(weights @ pos, weights @ neg, 0.3)
    check(abs(explicit - paired) < 1e-10, "ADEval weighted copies differ")
    px, nx, _ = region_histograms(
        np.repeat(maps, weights, axis=0), np.repeat(masks, weights, axis=0), "cuda"
    )
    low = integrate_histograms(weights @ pos, weights @ neg, 0.05)
    low_copy = integrate_histograms(px.sum(0), nx.sum(0), 0.05)
    check(
        abs(low - low_copy) < 1e-10 and 0 <= low <= 1, "low FPR copy equivalence failed"
    )
    return {
        "official_point": official,
        "explicit_copy_error": float(abs(explicit - paired)),
        "low_FPR_explicit_copy_error": float(abs(low - low_copy)),
        "fixed_histogram_bounds": True,
    }


def exercise(model, args, names, paths, categories, registry, pool):
    rows, _, fold = categories["Car"]
    use = [
        item for item in rows if item.identity in fold["fit"] and item.view == "000"
    ][:2]
    groups = list(prefetch(pool, args.initial, use))
    peak = []
    errors = []
    readout = []
    for _, images in groups:
        images = images.cuda()
        packed = packet(model.encoder, images, names, 0.5)
        ids = [names.index(name) for name in ("b4", "b8", "b12")]
        expected = model(images).permute(1, 0, 2, 3).half()
        error = float((packed[ids].float() - expected.float()).abs().max())
        check(error == 0, "exact ordinary path e0 failed")
        a2_names = [*names, "loop8", "loop12", "cycle"]
        existing = packet(model.encoder, images, a2_names, 0.5)
        replay_error = float(
            (existing[: len(names)].float() - packed.float()).abs().max()
        )
        check(replay_error == 0, "exact A2 candidate path replay failed")
        errors.append(
            {"ordinary_fp16_max_abs": error, "shared_path_fp16_max_abs": replay_error}
        )
        ref = packed.float()
        stats = dict.fromkeys(names, (0.0, 1.0))
        maps, _ = score(packed, ref, stats, names, paths)
        peak.append(sum(abs(v).max() for v in maps.values()).item())
        readout.append(expected[1, :, :, :].float().mean(dim=-1).mean(0))
    ap = ap_regression()
    pro = pro_regression()
    # Benchmark pool-scale, synthetic masks and jitter; no test objects or labels.
    rng = np.random.default_rng(42010)
    size = (70, 12, 224, 224)
    tiles = resize(torch.stack(readout)).cpu().numpy()
    mock = np.broadcast_to(np.resize(tiles, size), (70, 12, 224, 224)).copy()
    mock += rng.random(size, dtype=np.float32) * 0.005
    label = np.zeros(size, dtype=np.uint8)
    label[20:, :, 48:72, 48:72] = 1
    started = perf_counter()
    p, t = ap_tables(mock, label)
    prepare = perf_counter() - started
    w = np.ones((64, 70), dtype=np.int16)
    started = perf_counter()
    v = ap_from_tables(p, t, w, "cuda")
    seconds = perf_counter() - started
    check(np.isfinite(v).all(), "invalid stress AP")
    return {
        "normal_objects": [g.identity for g, _ in groups],
        "regression": errors,
        "AP_toy": ap,
        "PRO_toy": pro,
        "normal_score_readout_checks": len(peak),
        "probe": {
            "pixels": mock.size,
            "positive_thresholds": p.shape[1],
            "preparation_seconds": prepare,
            "draws": len(w),
            "draw_seconds": seconds,
            "table_bytes": p.nbytes + t.nbytes,
            "linear_10000_draw_seconds": seconds * 10000 / len(w),
        },
        "resources": registry["resources"],
        "no_new_test_scores": True,
    }
