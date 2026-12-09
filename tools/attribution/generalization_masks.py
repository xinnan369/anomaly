"""Bind existing raw and fused mask pixels to pinned manifest identities. No scoring."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, roots
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, read_json, write_json

RAW_COLUMNS = {
    "cls_names": "cls_name",
    "obj_names": "object_name",
    "object_anomalys": "object_anomaly",
    "view_list": "view",
    "illumination_list": "illumination",
    "image_anomalys": "image_anomaly",
}
FUSED_COLUMNS = ("cls_names", "names", "anomalys", "masks")
SIZE = (224, 224)


def pixels(path):
    with Image.open(path) as source:
        binary = (np.asarray(source.convert("L")) > 0).astype(np.uint8) * 255
        return (
            np.asarray(Image.fromarray(binary).resize(SIZE, Image.Resampling.BILINEAR))
            == 255
        )


def signature(mask):
    return sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def compare(rows, raw, fused, get_mask):
    keys = tuple(RAW_COLUMNS.values())
    expected = {tuple(row[field] for field in keys): row for row in rows}
    check(len(expected) == len(rows), "duplicate manifest row")
    check(len(raw["imgs_masks"]) == len(rows), "raw mask count differs")
    observed = zip(*(raw[n] for n in RAW_COLUMNS), raw["imgs_masks"], strict=True)
    expected_fused = Counter()
    views = defaultdict(list)
    raw_errors = 0
    for *key, mask in observed:
        row = expected.pop(tuple(key), None)
        check(row is not None, "raw object/view/light identity differs")
        target = get_mask(row)
        check(mask.shape == (1, *SIZE), "raw mask shape differs")
        raw_errors += not np.array_equal(mask[0], target)
        views[tuple(key[:4])].append((int(key[-1]), target))
    check(not expected, "missing raw identities")
    for (cls, obj, anomaly, view), entries in views.items():
        label = max(label for label, _ in entries)
        mask = np.logical_or.reduce([mask for _, mask in entries])
        expected_fused[cls, f"{obj}_{view}", label, signature(mask)] += 1
    found = Counter()
    for cls, name, label, mask in zip(*(fused[n] for n in FUSED_COLUMNS), strict=True):
        check(
            mask.shape == SIZE and np.all((mask == 0) | (mask == 1)),
            "invalid fused mask",
        )
        found[str(cls), str(name), int(label), signature(mask)] += 1
    return {
        "raw_identities": len(rows),
        "raw_mask_mismatches": raw_errors,
        "fused_views": len(views),
        "fused_missing": (expected_fused - found).total(),
        "fused_unexpected": (found - expected_fused).total(),
    }


def audit(rows, dataset, saved):
    evidence = read_json(saved / "predictions.json")
    fingerprints = {}

    def array(scope, key):
        file = saved / scope / (key + ".npy")
        checksum = digest(file)
        registered = evidence[scope][file.name]
        check(
            file.stat().st_size == registered["bytes"]
            and checksum == registered["sha256"],
            "saved identity column or mask differs from its receipt",
        )
        fingerprints[scope + "/" + file.name] = checksum
        return np.load(file, mmap_mode="r", allow_pickle=False)

    original_mask = lru_cache(maxsize=None)(lambda path: pixels(dataset / path))
    empty = np.zeros(SIZE, dtype=bool)
    for row in rows:
        check(
            not row["image_anomaly"] or row["mask_path"],
            "positive metadata row without mask path",
        )
    raw = {key: array("raw", key) for key in (*RAW_COLUMNS, "imgs_masks")}
    fused = {key: array("fused", "view_instance_" + key) for key in FUSED_COLUMNS}
    result = compare(
        rows,
        raw,
        fused,
        lambda row: original_mask(row["mask_path"]) if row["image_anomaly"] else empty,
    )
    return {
        **result,
        "mask_pngs_decoded": original_mask.cache_info().currsize,
        "predictions_receipt_sha256": digest(saved / "predictions.json"),
        "checked_array_sha256": fingerprints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "task002",
        "task005",
        "output",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    enable_offline()
    check(digest(a.manifest) == MANIFEST, "manifest differs")
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = read_json(a.manifest)
    for category in manifest["test"]:
        parent = a.task002 if category in ("Car", "Cube", "Doll", "Ring") else a.task005
        folder = parent / "inpformer" / category
        rows = [
            row
            for group in groups(manifest["test"][category], category)
            for row in group.records
        ]
        result = audit(rows, roots(category, a.initial, a.bird, a.holdout), folder)
        write_json(a.output / (category + ".json"), result)
        print(
            category,
            {
                key: result[key]
                for key in (
                    "raw_identities",
                    "raw_mask_mismatches",
                    "fused_views",
                    "fused_missing",
                    "fused_unexpected",
                )
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
