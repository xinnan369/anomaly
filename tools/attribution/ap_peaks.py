"""Export per-view peak distances, verifying the frozen class summaries."""

import sys
from pathlib import Path
import numpy as np
from tools.attribution.ap_diagnosis import (
    CATS,
    H,
    R,
    VIEWS,
    groups,
    historical,
    inputs,
    read,
    rows,
    st,
)
from tools.attribution.ap_summary import table


def peaks(cat, root):
    d = read(root / cat / "done.json")
    assets = {}
    ids, m, y, _, names, cal, raw, _, _ = inputs(cat, assets)
    _, dist = groups(m, y)
    records = [dict(category=cat, object_sha256=ids[i], view=VIEWS[j]) for i, j in dist]
    hist = {
        r["reference"]: r for r in rows(H / "historical.csv") if r["category"] == cat
    }
    for k, v in d["metrics"].items():
        if k in hist:
            x = historical(cat, k, names, m, y, assets, hist[k])
        elif k.startswith("raw_"):
            x = st.resize(raw[:, :, st.score.RAW.index(k[4:])])
        else:
            x = st.resize(cal[:, :, st.score.ALIASES.index(k)])
        for row, ((i, j), distance) in zip(records, dist.items(), strict=True):
            a = x[i, j].ravel()
            p = int(a.argmax())
            row[k + "_px"] = float(distance.ravel()[p])
            row[k + "_tie"] = int(np.count_nonzero(a == a[p]) > 1)
        for suffix, field in [("_px", "peak_mean"), ("_tie", "peak_ties")]:
            assert abs(np.mean([r[k + suffix] for r in records]) - v[field]) < 1e-12
        assert np.mean([r[k + "_px"] <= 14 for r in records]) == v["hit14"]
        del x
    assert assets == d["assets"]
    table(R / "ap_diagnosis" / "peaks" / (cat + ".csv"), records)
    print(cat, len(records))


if __name__ == "__main__":
    from multiprocessing import get_context

    (R / "ap_diagnosis" / "peaks").mkdir()
    with get_context("spawn").Pool(2) as pool:
        pool.starmap(peaks, [(c, Path(sys.argv[1])) for c in CATS])
