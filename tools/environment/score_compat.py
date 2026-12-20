"""Fixed fixtures only: production scoring reductions plus device/dtype smoke."""
from __future__ import annotations
import argparse
from pathlib import Path

from . import fingerprint as f

FIXTURE = {
    "scores": [[[.9, .6], [.6, .1]], [[.8, .6], [.4, .2]]],
    "mask": [[[True, True], [False, False]], [[False, False], [True, False]]],
    "weights": [[1, 1], [2, 1]],
    "positive_bins": [[50, 3], [45, 1]],
    "negative_bins": [[50, 1], [45, 3], [20, 6]],
    "limits": [.30, .05],
    "prng": "LCG32:1664525,1013904223; first four residues mod 16 + 1",
    "seed": 420190,
}
# Analytical, not baselines estimated from observing outputs. Prefix is a sum of
# integers divided by 128, exactly representable in both supported dtypes.
GOLDENS = {"pixel_ap_unweighted": 19 / 30, "pixel_ap_weighted": 32 / 45,
           "region_integral_030": 49 / 72, "region_integral_005": 3 / 16,
           "normalized_prefix_index2": None, "nonfinite_rejected": 1}


def seeded_values(seed):
    result = []
    for _ in range(4):
        seed = (1664525 * seed + 1013904223) % (2**32)
        result.append(seed % 16 + 1)
    return result


GOLDENS["normalized_prefix_index2"] = sum(seeded_values(FIXTURE["seed"])[:3]) / 128


def matches_golden(out, policy):
    return (out.keys() == GOLDENS.keys() == policy["tolerance"].keys() and
            all(f._numeric(value) and abs(value - GOLDENS[k]) <=
                max(policy["tolerance"][k]["atol"],
                    policy["tolerance"][k]["rtol"] * max(abs(value), abs(GOLDENS[k])))
                for k, value in out.items()))


def score(device, dtype):
    import numpy as np
    from tools.attribution.phase_evaluation import (
        ap_draws, ap_tables, independent_ap, region_integral,
    )
    if dtype not in ("float32", "float64"):
        raise ValueError("fixture supports float32 or float64")
    values = np.array(seeded_values(FIXTURE["seed"]), dtype=dtype)
    if device == "cpu":
        prefix = np.cumsum(values, dtype=values.dtype) / 128
    elif device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested; no CPU fallback")
        vec = torch.as_tensor(values, device=device)
        prefix = (vec.cumsum(0) / 128).cpu().numpy()
        if not vec.is_cuda or prefix.dtype != values.dtype:
            raise ValueError("device or dtype mismatch")
    else:
        raise ValueError("unsupported device")

    scores = np.array(FIXTURE["scores"], dtype=dtype)
    masks = np.array(FIXTURE["mask"], dtype=bool)
    weights = np.array(FIXTURE["weights"], dtype=np.float64)
    _, pos, total = ap_tables(scores, masks)
    ap = ap_draws(pos, total, weights, np.ones(len(scores), dtype=bool), lambda: None)[:, 0]
    alt = independent_ap(scores, masks, weights, lambda: None)
    if not np.allclose(ap, alt, rtol=0, atol=1e-12):
        raise ValueError("production AP paths disagree")

    hpos, hneg = (np.zeros(52, dtype=dtype) for _ in range(2))
    for hist, key in ((hpos, "positive_bins"), (hneg, "negative_bins")):
        for i, value in FIXTURE[key]:
            hist[i] = value
    integrals = [float(region_integral(hpos, hneg, lim)) for lim in FIXTURE["limits"]]

    checks = 0
    for field in (0, 1):
        for nonfinite in (np.nan, np.inf, -np.inf):
            bad = [hpos.copy(), hneg.copy()]
            bad[field][45] = nonfinite
            for lim in FIXTURE["limits"]:
                try:
                    region_integral(*bad, lim)
                except ValueError:
                    checks += 1
    if checks != 12:
        raise ValueError("nonfinite histogram not rejected by production guard")
    return dict(zip(GOLDENS, (float(ap[0]), float(ap[1]), *integrals,
                               float(prefix[2]), 1), strict=True))


def receipt(profile, policy, root):
    f.validate(profile)
    if Path(root).resolve() != Path(__file__).resolve().parents[2]:
        raise ValueError("run from the same checkout as the bound scoring module")
    ex = profile["execution"]
    check = f.capture(root, root, profile["executor"], profile["environment_type"],
                      ex["device"], ex["dtype"], ex["seed"], ex["determinism"], policy)
    # Ignore sample time and live disk/RAM counters, but no runtime/commit substitution.
    for k in ("git", "bindings", "platform", "packages", "gpu", "execution", "policy_sha256"):
        if check[k] != profile[k]:
            raise ValueError(f"fingerprint differs from live collector: {k}")
    if profile["git"]["dirty"] is not False:
        raise ValueError("compatibility evidence needs clean committed source")
    if ex["seed"] != FIXTURE["seed"] or ex["seed"] != policy["seed"] or ex["determinism"] != "on":
        raise ValueError("tested fixtures require the frozen seed and determinism")
    out = score(ex["device"], ex["dtype"])
    return {"schema_version": 1, "profile_sha256": f.digest(profile),
            "policy_sha256": f.digest(policy), "fixture_sha256": f.digest(FIXTURE),
            "output_sha256": f.digest(out), "case": "t019-fixed-v1",
            "device": ex["device"], "dtype": ex["dtype"], "seed": ex["seed"],
            "status": "PASS" if matches_golden(out, policy) else "FAIL", "metrics": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile")
    p.add_argument("output")
    p.add_argument("--root", default=".")
    p.add_argument("--policy", type=Path, default=f.POLICY)
    a = p.parse_args()
    try:
        out = receipt(f.read_json(a.profile), f.load_policy(a.policy), a.root)
        f.write_new(a.output, out)
        return 0 if out["status"] == "PASS" else 1
    except (ImportError, RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
        p.exit(2, f"incompatible or unverified: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
