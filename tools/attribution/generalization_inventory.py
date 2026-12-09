"""Hash pinned local release files and audit object/view occupancy without decoding RGB."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath
import shutil

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, RELEASE, roots
from vicad_syn.data.manifest import LIGHTS, VIEWS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

FIELDS = ("img_path", "mask_path", "seg_path")


def canonical(groups_by_split):
    result = {}
    for split, view_groups in groups_by_split.items():
        for group in view_groups:
            obj = result.setdefault(group.identity, {"split": split, "records": []})
            check(obj["split"] == split, "same release object in train/test")
            obj["records"].extend(group.records)
    for obj in result.values():
        rows = obj["records"]
        metadata = {
            (r["cls_name"], r["object_name"], r["object_anomaly"]) for r in rows
        }
        check(len(metadata) == 1, "object metadata inconsistent")
        check(len(rows) == len(LIGHTS) * len(VIEWS), "incomplete object views")
        category, raw, anomaly = metadata.pop()
        check(
            obj["split"] != "train"
            or (not anomaly and not any(r["image_anomaly"] for r in rows)),
            "official training is not normal-only",
        )
        obj.update(category=category, raw_id=raw, anomaly=anomaly)
    return result


def aliases(objects, checksums):
    groups_by_image_hash = defaultdict(set)
    groups_by_full_signature = defaultdict(set)
    for key, obj in objects.items():
        digests = [
            checksums[r["img_path"]][0]
            for r in obj["records"]
            if r["img_path"] in checksums
        ]
        for value in digests:
            groups_by_image_hash[value].add(key)
        if len(digests) == len(obj["records"]):
            signature = sha256("".join(sorted(digests)).encode()).hexdigest()
            groups_by_full_signature[signature].add(key)
    return (
        sorted([sorted(g) for g in groups_by_image_hash.values() if len(g) > 1]),
        sorted([sorted(g) for g in groups_by_full_signature.values() if len(g) > 1]),
    )


def inventory(category, manifest, root, output, worker, global_sizes):
    objects = canonical(
        {
            split: groups(manifest[split][category], category)
            for split in ("train", "test")
        }
    )
    expected = {
        row[name]
        for obj in objects.values()
        for row in obj["records"]
        for name in FIELDS
        if row[name]
    }
    check(
        all(
            PurePosixPath(n).parts[0] == category and ".." not in PurePosixPath(n).parts
            for n in expected
        ),
        "unexpected release path",
    )
    files = {
        p.relative_to(root).as_posix(): p
        for p in (root / category).rglob("*")
        if p.is_file()
    }
    extras = sorted(set(files) - expected)
    missing = sorted(expected - set(files))

    def hash_file(name):
        path = files[name]
        size = path.stat().st_size
        if not name.endswith(".png") or name not in rgb_paths:
            return name, (digest(path), size, "full_sha256")
        with path.open("rb") as stream:
            sample = sha256()
            sample.update(str(size).encode() + b":")
            sample.update(stream.read(4096))
            if global_sizes[size] > 1 and size > 4096:
                for offset in (max(0, size // 2 - 2048), max(0, size - 4096)):
                    stream.seek(offset)
                    sample.update(stream.read(4096))
        return name, (sample.hexdigest(), size, "sample_sha256")

    rgb_paths = {row["img_path"] for obj in objects.values() for row in obj["records"]}
    with ThreadPoolExecutor(worker) as pool:
        checksums = dict(pool.map(hash_file, sorted(expected & set(files))))

    counts = Counter()
    file_roles = defaultdict(set)
    id_sets = defaultdict(list)
    identity = []
    for key, obj in sorted(objects.items()):
        role = (
            "train_good"
            if obj["split"] == "train"
            else ("test_ng" if obj["anomaly"] else "test_good")
        )
        counts[role + "_objects"] += 1
        id_sets[obj["raw_id"]].append(key)
        rows = obj["records"]
        masks, image_ids = set(), []
        per_view_masks = defaultdict(set)
        for row in rows:
            counts[role + "_images"] += 1
            image_ids.append(row["img_path"])
            for name in FIELDS:
                if row[name]:
                    file_roles[name].add(row[name])
                    if name == "mask_path":
                        masks.add(row[name])
                        per_view_masks[row["view"]].add(row[name])
        counts["mask_view_bindings"] += len(per_view_masks)
        counts["multi_mask_views"] += sum(
            len(paths) > 1 for paths in per_view_masks.values()
        )
        modes = sum(bool(row["mask_path"]) for row in rows)
        counts["image_rows_with_masks"] += modes
        counts["image_label_mask_path_disagreements"] += sum(
            bool(row["mask_path"]) != bool(row["image_anomaly"]) for row in rows
        )
        identity.append(
            {
                "object": key,
                "role": role,
                "images": len(rows),
                "views": len({r["view"] for r in rows}),
                "mask_paths": len(masks),
                "masked_rows": modes,
                "mask_views": len(per_view_masks),
                "missing_images": sum(p not in checksums for p in image_ids),
            }
        )

    repeated_hash, full_signature = [], []
    counts.update({k + "_unique": len(v) for k, v in file_roles.items()})
    rgb_counts = Counter()
    mask_counts = Counter(
        checksums[p][0] for p in file_roles["mask_path"] if p in checksums
    )
    categories = {
        "category": category,
        "root": str(root),
        "manifest_fields": sorted(next(iter(objects.values()))["records"][0]),
        **counts,
        "files_hashed": len(checksums),
        "hashed_bytes": sum(x[1] for x in checksums.values()),
        "missing": len(missing),
        "extra": len(extras),
        "empty": sum(not v[1] for v in checksums.values()),
        "duplicate_rgb_hashes": sum(n > 1 for n in rgb_counts.values()),
        "duplicate_mask_hashes": sum(n > 1 for n in mask_counts.values()),
        "cross_identity_shared_rgb_hashes": len(repeated_hash),
        "identical_object_rgb_signatures": len(full_signature),
        "reused_bare_ids": sum(len(set(keys)) > 1 for keys in id_sets.values()),
    }
    write_json(output / (category + "-files.json"), checksums)
    write_json(
        output / (category + "-identity.json"),
        {
            "raw_paths": {
                key: {
                    "id": v["raw_id"],
                    "split": v["split"],
                    "class_label": v["anomaly"],
                }
                for key, v in objects.items()
            },
            "missing": missing,
            "extra": extras,
            "shared_rgb": repeated_hash,
            "identical_rgb_sets": full_signature,
            "reused_bare_ids": {
                name: ids for name, ids in id_sets.items() if len(ids) > 1
            },
        },
    )
    return categories, identity


def confirm_duplicates(results, files):
    candidates = defaultdict(list)
    for cat, rows in results.items():
        for name, (value, size, kind) in rows.items():
            if kind == "sample_sha256":
                candidates[size, value].append((cat, name))
    exact = defaultdict(list)
    for group in candidates.values():
        if len(group) < 2:
            continue
        for cat, name in group:
            d = digest(files[cat] / name)
            old = results[cat][name]
            results[cat][name] = (d, old[1], "full_rgb_sha256")
            exact[old[1], d].append((cat, name))
    return [members for members in exact.values() if len(members) > 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "initial", "bird", "holdout", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    enable_offline()
    check(digest(args.manifest) == MANIFEST, "unexpected pinned manifest")
    manifest = read_json(args.manifest)
    check(
        set(manifest["train"]) == set(manifest["test"]), "inconsistent category lists"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    directories = {
        cat: roots(cat, args.initial, args.bird, args.holdout)
        for cat in manifest["train"]
    }
    global_sizes = Counter()
    for cat, root in directories.items():
        for part in ("train", "test"):
            for row in manifest[part][cat]:
                path = root / row["img_path"]
                if path.is_file():
                    global_sizes[path.stat().st_size] += 1
    results, checksums = {}, {}
    for cat, root in directories.items():
        catalog, ids = inventory(
            cat, manifest, root, args.output, args.workers, global_sizes
        )
        results[cat] = {"coverage": catalog, "objects": ids}
        print(
            cat,
            "file fingerprints",
            catalog["files_hashed"],
            "missing",
            catalog["missing"],
            flush=True,
        )
    hashes = {
        cat: read_json(args.output / (cat + "-files.json")) for cat in directories
    }
    matches = confirm_duplicates(hashes, directories)
    alias_index = {}
    for cat, root in directories.items():
        catalog = results[cat]["coverage"]
        rgb = {r["img_path"] for part in ("train", "test") for r in manifest[part][cat]}
        objects = canonical(
            {part: groups(manifest[part][cat], cat) for part in ("train", "test")}
        )
        shared, same = aliases(objects, hashes[cat])
        filtered = Counter(
            entry[0]
            for path, entry in hashes[cat].items()
            if path in rgb and entry[2] == "full_rgb_sha256"
        )
        catalog.update(
            duplicate_rgb_hashes=sum(x > 1 for x in filtered.values()),
            cross_identity_shared_rgb_hashes=len(shared),
            identical_object_rgb_signatures=len(same),
            rgb_full_hashes=sum(filtered.values()),
            rgb_sample_hashes=sum(
                entry[2] == "sample_sha256" for entry in hashes[cat].values()
            ),
        )
        write_json(args.output / (cat + "-summary.json"), results[cat])
        write_json(args.output / (cat + "-files.json"), hashes[cat])
        alias_index[cat] = {"shared_rgb": shared, "identical_rgb_sets": same}
        checksums[cat] = {
            file.name: digest(file)
            for file in sorted(args.output.glob(cat + "-*.json"))
        }
    write_json(
        args.output / "duplicate-rgb.json",
        {"full_byte_matches": matches, "by_category": alias_index},
    )
    write_json(
        args.output / "receipt.json",
        {
            "created": datetime.now(timezone.utc).isoformat(),
            "release": RELEASE,
            "manifest_sha256": MANIFEST,
            "views": VIEWS,
            "lights": LIGHTS,
            "free_output_disk_bytes": shutil.disk_usage(args.output).free,
            "category_receipts": checksums,
            "experimental_download_bytes": 0,
            "rgb_duplicate_index_sha256": digest(args.output / "duplicate-rgb.json"),
            "rgb_sha_policy": "global file size + sample SHA-256; full SHA-256 for all candidates; non-RGB full SHA-256",
            "scope_limit": "Byte equivalence only; recompressed or different captures may still share physical identity",
            "training_runs": 0,
            "model_forwards": 0,
            "new_anomaly_scoring_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
