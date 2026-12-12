"""Independent sklearn check at every threshold that has nonzero recall increment."""

import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from tools.attribution.ap_diagnosis import BANK, CATS, R, read, sha, st
from tools.attribution.ap_summary import table


def compressed_ap(p, neg):
    # Collapse only negative-only runs onto the next lower positive threshold.
    # They change no recall and are all included there, including exact ties.
    key, n = np.unique(p, return_counts=True)
    count = sum(len(x) - x.searchsorted(key) for x in neg)
    fp = np.diff(np.r_[0, count[::-1]])[::-1]
    return average_precision_score(
        np.repeat([1, 0], len(key)), np.tile(key, 2), sample_weight=np.r_[n, fp]
    )


def audit(root):
    fit = read(R / "st_nrc_mechanism/fit.json")["classes"]
    records = []
    for cat in CATS:
        base = root / cat
        d = read(base / "done.json")

        def checked(path):
            assert sha(path) == d["assets"][str(path)]
            return np.load(path)

        with checked(BANK / (cat + "-targets.npz")) as t:
            m = t["masks"]
        raw = []
        cal = []
        for j in range(12):
            with checked(BANK / "scores" / cat / f"view-{j:02d}.npz") as a:
                raw.append(a["raw"])
                cal.append(a["calibrated"])
        raw = np.stack(raw, 1)
        cal = np.stack(cal, 1)
        for k, v in d["metrics"].items():
            row = dict(category=cat, method=k)
            if (base / (k + "-0.npy")).exists():
                b = [np.load(base / f"{k}-{j}.npy") for j in range(7)]
                ap = compressed_ap(b[0], b[1:])
            else:
                patch = (
                    raw[:, :, st.score.RAW.index(k[4:])]
                    if k.startswith("raw_")
                    else cal[:, :, st.score.ALIASES.index(k)]
                )
                x = st.resize(patch)
                ap = compressed_ap(x[m], [np.sort(x[~m])])
                del x
            if k in ("T2", "T3", "T4"):
                idx = int(k[1])
                scales = [s["mad"][idx] for s in fit[cat]]
                assert min(scales) > 0
                # Verify the archived affine identity without generating any new score map.
                row.update(
                    min_mad=min(scales),
                    max_mad=max(scales),
                    identity_error=max(
                        float(
                            abs(
                                cal[:, j, idx] * s["mad"][idx]
                                + s["median"][idx]
                                - raw[:, j, idx]
                            ).max()
                        )
                        for j, s in enumerate(fit[cat])
                    ),
                )
                prior = d["metrics"]["raw_" + k]
                for field in ("ap", "angle_ap", "within_ap", "positive_ties"):
                    row["cal_minus_raw_" + field] = v[field] - prior[field]
            if k.startswith(("raw_T6", "raw_T7")):
                for q in ("T2", "T3", "T4"):
                    row["minus_raw_" + q] = ap - d["metrics"]["raw_" + q]["ap"]
            row.update(sklearn=ap, absolute_error=abs(ap - v["ap"]))
            assert row["absolute_error"] < 1e-9
            records.append(row)
        print(cat, "PASS")
    table(R / "ap_diagnosis" / "crosscheck.csv", records)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
