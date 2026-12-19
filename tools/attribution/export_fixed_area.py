"""Recreate the macro rows omitted by the category-only CSV writer."""

from collections import defaultdict
import numpy as np
from .fixed_area import (
    R,
    ROOT,
    read,
    rows,
    table,
    summarize,
    verified,
    require,
    textsha,
)


def main():
    seal = read(R / "test-seal.json")
    for name, digest in seal["outputs"].items():
        require(textsha(R / name) == digest)
    logs = defaultdict(list)
    logs["population"] = rows(R / "test-population.csv")
    blocks = {}
    for p in logs["population"]:
        c = p["category"]
        for k in list(p):
            if k not in ("category", "oauc"):
                p[k] = int(p[k])
        for z in rows(R / f"test-objects-{c}.csv"):
            logs["objects"].append({"method": z["method"], "ap": z["ap"] or None})
        name = c + "-draws.npz"
        path = verified(ROOT / "test" / name, seal["external"][name], logs["files"])
        with np.load(path) as arr:
            blocks[c] = {tuple(key.split("_")): arr[key] for key in arr.files}
        require(all(x.shape == (10001,) for x in blocks[c].values()))
    status = summarize(blocks, logs, "test")
    require(status == seal["status"])
    for c in blocks:
        actual = [z for z in logs["effects"] if z["category"] == c]
        old = rows(R / f"test-effects-{c}.csv")
        for a, b in zip(actual, old, strict=True):
            require(all(("" if v is None else str(v)) == b[k] for k, v in a.items()))
    macro = [z for z in logs["effects"] if z["category"] == "macro"]
    table(R / "test-effects-macro.csv", macro)
    print(status, len(macro), "macro rows, all category rows match")


if __name__ == "__main__":
    main()
