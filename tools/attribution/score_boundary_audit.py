"""Read-only post-stop arithmetic evidence. No new thresholds or dev access."""

import sys
import numpy as np
from tools.attribution.score_calibration import (
    A,
    R,
    S,
    OUT,
    Budget,
    read,
    rows,
    save,
    sha,
    transform,
    need,
    risk,
    threshold,
    tails,
)


def main():
    guard = Budget()
    guard.check()
    need(
        not (OUT / "development").exists() and not (R / "calibration.json").exists(),
        "unexpected later phase",
    )
    old = read(A / "calibration.json")["classes"]
    results = {}
    for c in ("Bird", "Car", "Cube"):
        guard.check()
        src = A / f"calibration-{c}-maps.npz"
        need(sha(src) == read(S / "external-hashes.json")[src.name]["sha256"], "hash")
        with np.load(src) as f:
            d = f["raw"][:, :, 2]
            saved = f["standardized"][:, :, 2]
        x, z = transform(d, read(R / "fit.json")[c], "C2")
        need(np.array_equal(saved, z), "z differs")
        t = [old[c][k][2] for k in ("patch", "object")]
        current = threshold(x)
        a, b = risk(z, t)
        u, v = risk(x, current)
        history = [r for r in rows(A / "calibration-objects.csv") if r["category"] == c]
        archived = np.array([float(r["T2_normal_object_score"]) for r in history])
        peaks = z.max(-1)
        sequential = peaks.T.copy().mean(0)
        collapsed = tails(z)[1]
        result = dict(
            z_equal=True,
            patch_differences=int((a != u).sum()),
            object_differences=int((b != v).sum()),
            strided_equal_count=int((archived == sequential).sum()),
            historical_max=t[1],
            replay_max=collapsed.max(),
            max_error=float(abs(collapsed - archived).max()),
        )
        if c == "Cube":
            (i,) = np.flatnonzero(b != v)
            need(
                archived[i] == sequential[i] == t[1]
                and collapsed[i] > t[1]
                and not v[i],
                "failure not reproduced",
            )
            result.update(
                identity=history[i]["object_sha256"],
                peaks=peaks[i].tolist(),
                archived=archived[i],
                sequential=sequential[i],
                contiguous=collapsed[i],
                ulps=float((collapsed[i] - t[1]) / np.spacing(t[1])),
                mapped_object=tails(x)[1][i],
                mapped_max=current[1],
                historical_exceed=False,
                replay_exceed=True,
                mapped_exceed=False,
            )
        results[c] = result
        guard.check()
    save(
        R / "blocked.json",
        dict(
            status="BLOCKED_C2_REGRESSION",
            command="python -B -m tools.attribution.score_calibration calibration",
            exit_code=1,
            error="ValueError: C2 decisions",
            execution_commit="64575536caef28b9b542dc87aadc3bdc7ef70a93",
            failed_at="Cube",
            calibration_sealed=False,
            development_scores_opened=False,
            diagnostic_only=results,
            diagnostic_resources=guard.report(),
        ),
    )
    guard.check()


if __name__ == "__main__":
    sys.addaudithook(
        lambda event, args: need(
            event not in ("socket.connect", "socket.getaddrinfo"), "offline"
        )
    )
    main()
