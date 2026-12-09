"""Cross-check P0 audit artifacts and publish compact, blinded evidence."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from random import Random
from pathlib import Path

from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def control_cases(ledger):
    for item in ledger:
        if item["official_group"] != "test_good":
            continue
        identity = item["object_sha256"]
        for view in ("000", "180"):
            seed = int.from_bytes(
                sha256(f"42010:{identity}:{view}".encode()).digest()[:8], "little"
            )
            rng = Random(seed)
            lamps = rng.sample(range(1, 11), 10)
            yield {
                "category": item["category"],
                "object_sha256": identity,
                "view": view,
                "roi_y": rng.randrange(15),
                "roi_x": rng.randrange(15),
                "local_gain_light": lamps[0],
                "global_gain_lights": "|".join(map(str, lamps[:4])),
                "sustained_texture_lights": "all_10",
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    enable_offline()
    source, output = args.source, args.output
    history = read_json(source / "history-reviewed/history-receipt.json")
    ledger = read_rows(source / "history-reviewed/history.csv")
    index = source / "inventory-indexed"
    inventory = read_json(index / "receipt.json")
    scope = read_json(source / "scope.json")
    check(
        digest(source / "history-reviewed/history.csv") == history["history_sha256"],
        "history changed",
    )
    check(
        all(
            r["sha256"] == history["manifest_sha256"] for r in scope["source_manifests"]
        ),
        "local manifest copies differ",
    )
    check(
        history["manifest_sha256"] == inventory["manifest_sha256"],
        "release differs across receipts",
    )
    local = {}
    coverage = []
    by_identity = {}
    for cat, published in sorted(inventory["category_receipts"].items()):
        for name, checksum in published.items():
            check(digest(index / name) == checksum, f"{name} differs from audit")
        evidence = read_json(index / f"{cat}-summary.json")
        row = evidence["coverage"]
        from_history = {
            (item["object_sha256"], item["official_group"])
            for item in ledger
            if item["category"] == cat
        }
        observed = {(item["object"], item["role"]) for item in evidence["objects"]}
        check(
            len(observed) == len(evidence["objects"]) and from_history == observed,
            "coverage and history differ",
        )
        check(
            not (row["missing"] or row["extra"] or row["empty"]),
            f"{cat} lacks full inventory",
        )
        for item in evidence["objects"]:
            by_identity[item["object"]] = {
                name: item[name]
                for name in (
                    "views",
                    "images",
                    "mask_paths",
                    "masked_rows",
                    "mask_views",
                    "missing_images",
                )
            }
        mask = read_json(source / "masks" / (cat + ".json"))
        check(
            mask["raw_identities"] == row["test_good_images"] + row["test_ng_images"],
            "raw mask count",
        )
        check(
            mask["fused_views"]
            == 12 * (row["test_good_objects"] + row["test_ng_objects"]),
            "fused mask count",
        )
        check(
            not (
                mask["raw_mask_mismatches"]
                or mask["fused_missing"]
                or mask["fused_unexpected"]
            ),
            f"{cat} mask binding differences",
        )
        local[cat] = mask
        coverage.append(
            {k: v for k, v in row.items() if k not in ("root", "manifest_fields")}
        )
    duplicate = read_json(index / "duplicate-rgb.json")
    check(
        digest(index / "duplicate-rgb.json") == inventory["rgb_duplicate_index_sha256"],
        "duplicate evidence differs",
    )
    role_by_id = {item["object_sha256"]: item["official_group"] for item in ledger}
    duplicate_scope = Counter()
    for group in duplicate["full_byte_matches"]:
        ids = {sha256(path.rsplit("/", 1)[0].encode()).hexdigest() for _, path in group}
        categories = {cat for cat, _ in group}
        duplicate_scope["cross_category"] += len(categories) > 1
        duplicate_scope["cross_object"] += len(ids) > 1
        partitions = {role_by_id[key].split("_", 1)[0] for key in ids}
        duplicate_scope["cross_train_test"] += len(partitions) > 1
    current = Counter(row["official_group"] for row in ledger)
    fit = Counter(
        row["TASK007A2"].split(";")[0]
        for row in ledger
        if row["official_group"] == "train_good"
    )
    check(
        dict(fit) == {"fit": 180, "calibration": 60, "development": 59},
        "historic normal coverage differs",
    )
    check(
        len(ledger) == sum(current.values()) == history["official_manifest_objects"],
        "wrong ledger rows",
    )
    check(
        all(row["independent_status"] == "USED_HISTORICALLY" for row in ledger),
        "independence not established",
    )
    # Sparse count and role keys can differ between classes (for example absent mask labels).
    fields = list(dict.fromkeys(k for row in coverage for k in row))
    csv_table(
        output / "coverage.csv",
        [{k: row.get(k, 0) for k in fields} for row in coverage],
    )
    csv_table(
        output / "object-history.csv",
        [{**row, **by_identity[row["object_sha256"]]} for row in ledger],
    )
    csv_table(output / "normal-control-cases.csv", list(control_cases(ledger)))
    for filename, payload in (
        ("asset-receipt.json", history),
        ("local-scope.json", scope),
        ("mask-binding.json", local),
        (
            "receipt.json",
            {
                "inventory": inventory,
                "official_objects_by_role": dict(current),
                "normal_history": dict(fit),
                "full_rgb_duplicate_groups": len(duplicate["full_byte_matches"]),
                "duplicate_rgb_scope": {
                    k: duplicate_scope[k]
                    for k in ("cross_category", "cross_object", "cross_train_test")
                },
                "independent_objects_verified": 0,
                "independence": "BLOCKED_INDEPENDENT_CONFIRMATION",
                "frozen_config_sha256": digest(output / "frozen.json"),
                "P2_authorized": False,
                "experimental_download_bytes": 0,
                "training_runs": 0,
                "model_forwards": 0,
                "feature_extractions": 0,
                "prototype_or_threshold_fits": 0,
                "new_anomaly_scoring_runs": 0,
            },
        ),
    ):
        write_json(output / filename, payload)
    csv_table(
        output / "subclass.csv",
        [
            {
                "category": row["category"],
                "status": scope["local_subclass_mapping_status"],
                "mapped_objects": 0,
                "released_objects": sum(
                    row[k]
                    for k in (
                        "train_good_objects",
                        "test_good_objects",
                        "test_ng_objects",
                    )
                ),
            }
            for row in coverage
        ],
    )
    (output / "tests.log").write_bytes(
        (source / "tests.log").read_bytes().replace(b"\r\n", b"\n")
    )
    external = [
        *index.glob("*.json"),
        *(source / "masks").glob("*.json"),
        *(source / "history-reviewed").glob("*"),
        source / "scope.json",
        source / "inventory/Bird-files.json",
        source / "inventory.log",
        source / "inventory-indexed.log",
        source / "masks.log",
    ]
    write_json(
        output / "external-hashes.json",
        {
            p.relative_to(source).as_posix(): {
                "sha256": digest(p),
                "bytes": p.stat().st_size,
            }
            for p in external
        },
    )
    write_json(
        output / "published-hashes.json",
        {
            p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in output.iterdir()
            if p.is_file() and p.name != "README.md"
        },
    )
    print(
        len(ledger),
        len(coverage),
        dict(current),
        dict(fit),
        len(duplicate["full_byte_matches"]),
    )


if __name__ == "__main__":
    main()
