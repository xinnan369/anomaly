"""Frozen ST-NRC distance bank and paired normal-development effects."""

import numpy as np

SEED = 42012
OFFSETS = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)])
CENTER = 4
RING = (OFFSETS**2).sum(axis=1)
TOL = 2e-6
METHODS = (
    "T0",
    "T1",
    "T2",
    "T3",
    "T4",
    "r0_shared",
    "C_id",
    "C_spatial",
    "T6_E_id",
    "T6_E_joint",
    "T6_C_id",
    "T6_C_spatial",
    "T7_E_joint",
    "T7_C_spatial",
    "T7_ring_joint",
)
CALIBRATED = METHODS[:8]
FUSED = ("T5", "T5_without_id", "T5_without_spatial", "T6_T5", "T7_T5")


def offsets(patches, width=16):
    points = np.stack(np.divmod(patches, width), axis=-1)[:, None, :] + OFFSETS
    legal = ((points >= 0) & (points < width)).all(axis=-1)
    return np.where(legal, points[..., 0] * width + points[..., 1], 0), legal


def reference_indices(bank_ids, query_id, fit):
    if len(bank_ids) != len(set(bank_ids)) or (query_id in bank_ids) != fit:
        raise ValueError("query and reference roles differ from frozen membership")
    return np.array([i for i, ident in enumerate(bank_ids) if ident != query_id])


def normalize(block):
    values = np.asarray(block, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1)
    if not np.isfinite(norms).all() or np.any(norms < 1e-6):
        raise ValueError("nonfinite or degenerate cache patch")
    return values / norms[..., None], norms


def squared_distances(query, reference, patches, width=16):
    """Return [patch, light, reference, offset], with invalid slots finite until reduction."""
    indices, legal = offsets(patches, width)
    result = np.zeros((*query.shape[:2], reference.shape[2], 9), dtype=np.float32)
    for slot in range(9):
        valid = legal[:, slot]
        left = query[valid, :, None, :]
        right = reference[indices[valid, slot]]
        product = (left @ right.swapaxes(-1, -2)).squeeze(-2)
        distance = 2.0 - 2.0 * product
        if np.any(distance < -TOL) or not np.isfinite(distance).all():
            raise ValueError("dot distance outside numerical tolerance")
        result[valid, :, :, slot] = np.maximum(distance, 0)
    return result, legal


def nonnegative(delta):
    if np.any(delta < -TOL) or not np.isfinite(delta).all():
        raise ValueError("constraint ordering violated")
    return np.maximum(delta, 0)


def decompose(bank):
    by_id = bank.min(axis=-1)
    ind = by_id.min(axis=-1).mean(axis=1)
    shared = by_id.mean(axis=1).min(axis=-1)
    joint = bank.mean(axis=1).min(axis=(-1, -2))
    cid = nonnegative(shared - ind)
    csp = nonnegative(joint - shared)
    if np.any(np.abs(ind + cid + csp - joint) > TOL):
        raise ValueError("decomposition failed")
    return ind, shared, joint, cid, csp


def derangement(rng, count):
    source = np.arange(count)
    while True:
        permutation = rng.permutation(count)
        if np.all(source != permutation):
            return permutation


def offset_types(width=16):
    _, mask = offsets(np.arange(width**2), width)
    return sorted(set(tuple(np.flatnonzero(row)) for row in mask))


def permutations(categories):
    identity_rng, offset_rng, ring_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(SEED).spawn(3)
    )
    identity = {}
    for category in sorted(categories):
        names = ["full", *categories[category]]
        identity[category] = {
            key: [
                [
                    derangement(identity_rng, 18 if key == "full" else 17).tolist()
                    for _ in range(10)
                ]
                for _ in range(10)
            ]
            for key in names
        }
    spatial = {}
    for slots in offset_types():
        rings = [
            np.array([i for i, slot in enumerate(slots) if RING[slot] == r])
            for r in (1, 2)
        ]
        full, control = [], []
        for _ in range(100):
            full.append(derangement(offset_rng, len(slots)).tolist())
            constrained = np.arange(len(slots))
            for indices in rings:
                if indices.size > 1:
                    constrained[indices] = indices[derangement(ring_rng, len(indices))]
            control.append(constrained.tolist())
        key = ",".join(map(str, slots))
        spatial[key] = {"full": full, "ring": control}
    return {"seed": SEED, "identity": identity, "spatial": spatial}


def counterfactuals(bank, identity, spatial):
    """Bank has no invalid slots. Flatten repeat-major/target-light-minor."""
    patch, lights, refs, slots = bank.shape
    id_map = np.asarray(identity).reshape(100, refs)
    sp_map = np.asarray(spatial["full"]).reshape(100, slots)
    ring_map = np.asarray(spatial["ring"]).reshape(100, slots)
    totals = np.zeros((4, patch), dtype=np.float64)
    by_id = bank.min(axis=-1)
    for light in range(lights):
        sample = bank[:, light]
        other_lamps = np.arange(lights) != light
        rest = bank[:, other_lamps].sum(axis=1)
        by_id_rest = by_id[:, other_lamps].sum(axis=1)
        id_rows = id_map[light::lights]
        sp_rows = sp_map[light::lights]
        ring_rows = ring_map[light::lights]
        id_dist = sample[:, id_rows, :]
        sp_dist = sample[:, :, sp_rows].transpose(0, 2, 1, 3)
        ring_dist = sample[:, :, ring_rows].transpose(0, 2, 1, 3)
        totals[0] += (
            (by_id[:, light, :][:, id_rows] + by_id_rest[:, None])
            .min(axis=2)
            .sum(axis=1)
        )
        for branch, altered in enumerate((id_dist, sp_dist, ring_dist), 1):
            totals[branch] += (rest[:, None] + altered).min(axis=(-1, -2)).sum(axis=1)
    return totals / (lights * 100)


def score(query, reference, gamma, identity, spatial, batch=64):
    patch_count = query.shape[0]
    scores = np.empty((len(METHODS), patch_count), dtype=np.float64)
    diagnostics = np.zeros((patch_count, 38), dtype=np.float64)
    for start in range(0, patch_count, batch):
        patch = np.arange(start, min(start + batch, patch_count))
        raw, legal = squared_distances(query[patch], reference, patch)
        center = raw[..., CENTER]
        proto, _ = normalize(reference[patch].mean(axis=2))
        scores[0, patch] = ((query[patch] - proto) ** 2).sum(axis=-1).mean(axis=-1)
        scores[1, patch] = center.min(axis=-1).mean(axis=1)
        scores[5, patch] = center.mean(axis=1).min(axis=-1)
        penalized = raw + np.float32(gamma) * RING.astype(np.float32)
        for slots in offset_types():
            chosen = (legal == np.isin(np.arange(9), slots)).all(axis=1)
            dest = patch[chosen]
            if not dest.size:
                continue
            bank = penalized[chosen][..., slots]
            ind, shared, joint, cid, csp = decompose(bank)
            t6_id, t6_joint, t7_joint, t7_ring = counterfactuals(
                bank, identity, spatial[",".join(map(str, slots))]
            )
            for index, values in zip(
                (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                (
                    ind,
                    shared,
                    joint,
                    cid,
                    csp,
                    t6_id,
                    t6_joint,
                    nonnegative(t6_id - ind),
                    nonnegative(t6_joint - t6_id),
                    t7_joint,
                    nonnegative(t7_joint - shared),
                    t7_ring,
                ),
                strict=True,
            ):
                scores[index, dest] = values
            best = bank.reshape(len(dest), 10, -1).argmin(axis=-1) % len(slots)
            move = RING[np.array(slots)[best]]
            diagnostics[dest, :6] = np.stack(
                (
                    (move == 0).mean(axis=1),
                    np.sqrt(move).mean(axis=1),
                    np.full(len(dest), len(slots)),
                    cid == 0,
                    csp == 0,
                    np.full(
                        len(dest),
                        sum(
                            np.count_nonzero(RING[list(slots)] == RING[s]) == 1
                            for s in slots
                        )
                        / len(slots),
                    ),
                ),
                axis=1,
            )
            joint_slot = bank.mean(axis=1).reshape(len(dest), -1).argmin(axis=1) % len(
                slots
            )
            diagnostics[dest, 6] = RING[np.array(slots)[joint_slot]] == 0
            diagnostics[dest, 7] = (move > 0).sum(axis=1)
            diagnostics[dest, 8:18] = move == 0
            diagnostics[dest, 18:28] = np.sqrt(move)
            diagnostics[dest, 28:38] = bank.min(axis=(-1, -2))
    if (scores[2] > scores[1] + TOL).any():
        raise ValueError("r1 excluded the zero-offset minimum")
    return scores, diagnostics


def effects(by_class, comparisons, repetitions=10000):
    rng = np.random.default_rng(SEED)
    sampled = {}
    for category, values in sorted(by_class.items()):
        sampled[category] = values[
            rng.integers(len(values), size=(repetitions, len(values)))
        ].mean(axis=1)
    result = {}
    for name, base, alternative, sign, target in comparisons:
        points, boot = {}, []
        for category, values in sorted(by_class.items()):
            baseline = values[:, base].mean()
            samples = sampled[category][:, base]
            if baseline <= 0 or (samples <= 0).any():
                break
            points[category] = float(
                sign * (values[:, alternative].mean() - baseline) / baseline
            )
            boot.append(sign * (sampled[category][:, alternative] - samples) / samples)
        if len(points) != len(by_class):
            result[name] = {"decision": "UNDETERMINED_ZERO_BASELINE", "classes": points}
            continue
        macro = float(np.mean(list(points.values())))
        draws = np.mean(boot, axis=0)
        adjusted = np.quantile(draws, [0.0083333333, 0.9916666667]).tolist()
        positive = sum(value > 0 for value in points.values())
        result[name] = {
            "macro_relative": macro,
            "positive_classes": positive,
            "classes": points,
            "adjusted_interval": adjusted,
            "descriptive_95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "decision": "PASS"
            if macro >= target and positive >= 7 and adjusted[0] > 0
            else "FAIL",
        }
    return result
