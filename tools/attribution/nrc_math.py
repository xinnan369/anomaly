"""NRC scores on distances only. This module does not load any features."""

import numpy as np


def logsumexp(values, axis):
    peak = np.max(values, axis=axis, keepdims=True)
    return (peak + np.log(np.exp(values - peak).sum(axis=axis, keepdims=True))).squeeze(
        axis
    )


def scores(distances, tau, lamp, permutation=None):
    """Keep target and 9-way context separate even when their identities are mismatched."""
    if distances.ndim < 2 or distances.shape[1] != 10 or not 0 <= lamp < 10:
        raise ValueError("expect [references, ten lights, ...] and a valid target")
    if (
        not np.isfinite(distances).all()
        or (distances < 0).any()
        or not np.isfinite(tau)
        or tau < 1e-6
    ):
        raise ValueError("invalid distance or temperature")
    n = distances.shape[0]
    if n < 2:
        raise ValueError("need at least two legal references")
    target = distances[:, lamp]
    if permutation is not None:
        if not np.array_equal(np.sort(permutation), np.arange(n)):
            raise ValueError("invalid identity permutation")
        target = target[permutation]
    context = np.concatenate(
        (distances[:, :lamp], distances[:, lamp + 1 :]), axis=1
    ).mean(axis=1)
    raw = -target / tau
    support = -context / tau
    relative = raw - raw.max(axis=0)
    p = relative - logsumexp(relative, axis=0)
    support -= support.max(axis=0)
    q = support - logsumexp(support, axis=0)
    a = -tau * (logsumexp(raw, axis=0) - np.log(n))
    agreement = np.log(n) + logsumexp(p + q, axis=0)
    c = np.maximum(0.0, -agreement)
    conditional = -tau * logsumexp(q + raw, axis=0)
    return {
        "p": p,
        "q": q,
        "A": a,
        "L": agreement,
        "C": c,
        "conditional": conditional,
        "minimum": target.min(axis=0),
    }
