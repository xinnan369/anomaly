"""Use the official Invariant filter as a descriptive reference for E3."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools.attribution.analyze import CATEGORIES, csv_write, read_csv
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "details", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(digest(args.manifest) == MANIFEST, "manifest hash mismatch")
    manifest = read_json(args.manifest)
    light_rows = [row for row in read_csv(args.details) if row["cohort"] == "defect"]
    output = []
    for category in CATEGORIES:
        index = {(g.identity, g.view, row["illumination"]): row["detectable"]
                 for g in groups(manifest["test"][category], category) for row in g.records}
        counts = Counter(value is not False for value in index.values())
        observations = defaultdict(list)
        for row in light_rows:
            if row["category"] == category:
                included = index[row["object"], row["view"], row["light"]] is not False
                observations[included].append(row)
        for included in (True, False):
            selected = observations[included]
            output.append({"category": category, "official_invariant_included": int(included),
                           "manifest_test_images": counts[included], "E3_sample_lights": len(selected),
                           **{key: float(np.mean([float(row[key]) for row in selected])) if selected else None
                              for key in ("brightness_contrast", "B4_margin")}})
    csv_write(args.output, output)


if __name__ == "__main__":
    main()
