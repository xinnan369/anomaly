"""Audit VICR asset metadata without decoding RGB, importing a model or mapping arrays."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import struct
import zipfile

from tools.comprehensive.offline import enable_offline

REPO = Path(__file__).resolve().parents[2]
P0 = REPO / "results/generalization_audit"
MANIFEST_SHA = "7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43"
INITIAL = {"Car", "Cube", "Doll", "Ring"}
VIEWS = tuple(f"{i:03d}" for i in range(0, 360, 30))
LIGHTS = tuple(f"{i:02d}" for i in range(1, 11))
SHAPE = (3, 256, 768)
CANDIDATES = ("eyecandies", "piad")


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def header(stream):
    ensure(stream.read(6) == b"\x93NUMPY", "not an NPY file")
    version = tuple(stream.read(2))
    ensure(version in {(1, 0), (2, 0), (3, 0)}, "unsupported NPY header")
    fmt = "<H" if version[0] == 1 else "<I"
    length = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))[0]
    ensure(0 < length <= 4096, "NPY header exceeds metadata budget")
    config = ast.literal_eval(
        stream.read(length).decode("utf-8" if version[0] == 3 else "latin1")
    )
    ensure(
        set(config) == {"descr", "shape", "fortran_order"}, "unexpected NPY header keys"
    )
    return config, stream.tell()


def ordered_groups(records, category):
    data = defaultdict(dict)
    for row in records:
        p = PurePosixPath(row["img_path"])
        ident = sha256(p.parent.as_posix().encode()).hexdigest()
        group = data[ident, row["view"]]
        lamp = row["illumination"]
        ensure(
            p.parts[:1] == (category,)
            and p.parent.name == row["object_name"]
            and p.parts[1] == ("NG" if row["object_anomaly"] else "Good")
            and p.name == f"A{row['view']}_I{lamp}.png",
            "unsafe or unbound release path",
        )
        ensure(lamp not in group, "duplicate lamp")
        group[lamp] = row["img_path"]
    per_id = defaultdict(set)
    ordered = []
    for (ident, view), lamps in sorted(data.items()):
        ensure(set(lamps) == set(LIGHTS), "incomplete lamp grid")
        per_id[ident].add(view)
        ordered.extend(lamps[light] for light in LIGHTS)
    ensure(all(v == set(VIEWS) for v in per_id.values()), "incomplete view grid")
    return set(per_id), ordered


def inspect_cache(folder, expected, old, identities, split, category, pos, sealed):
    info_path = folder / "features.json"
    array = folder / "features.npy"
    rec = read_json(info_path)
    binding = rec["binding"]
    order = sha256("".join(x + "\n" for x in expected).encode()).hexdigest()
    with array.open("rb") as stream:
        hdr, offset = header(stream)
    shape = (len(expected), *SHAPE)
    length = offset + len(expected) * 3 * 256 * 768 * 2
    ensure(
        hdr == {"descr": "<f2", "fortran_order": False, "shape": shape},
        "unexpected cache layout",
    )
    ensure(
        binding["layers"] == [4, 8, 12]
        and binding["dtype"] == "float16"
        and binding["order_sha256"] == order
        and binding["shape"] == list(shape)
        and rec["status"] == "PASS"
        and rec["position"] == len(expected),
        "feature receipt misbound",
    )
    ensure(
        binding["source"]["revision"]
        == sealed["binding"]["inherited_v1"]["config"]["data_revision"]
        and binding["source"]["weights"]
        == sealed["binding"]["inherited_v1"]["config"]["backbone_sha256"]
        and binding["source"]["encoder"] == old["encoder_sha256"],
        "encoder binding differs",
    )
    ensure(
        array.stat().st_size == length == old["bytes"] == rec["bytes"]
        and rec["sha256"] == old["array_prior_sha256"]
        and file_hash(info_path) == old["metadata_sha256"],
        "historical cache metadata or length differs",
    )
    return {
        "category": category,
        "split": split,
        "registered_path": pos,
        "objects": len(identities),
        "views_per_object": 12,
        "lights_per_view": 10,
        "rows": len(expected),
        "array_shape": "x".join(map(str, shape)),
        "dtype": "<f2",
        "payload_bytes": length - offset,
        "file_bytes": length,
        "order_sha256": order,
        "metadata_sha256": old["metadata_sha256"],
        "array_historical_sha256": rec["sha256"],
        "encoder_sha256": old["encoder_sha256"],
        "weight_historical_sha256": binding["source"]["weights"],
        "release": binding["source"]["revision"],
        "run_seal_commit": sealed["git_sha"],
        "generation_commit_per_array": "UNKNOWN",
        "value_read": "NO_HEADER_ONLY",
        "eligible_for_future_retrieval": "ONLY_REGISTERED_FIT_IF_AUTHORIZED"
        if split == "train"
        else "NO",
    }


def search_candidates(roots):
    """Read immediate entry names of registered roots only, never descend."""
    hits = {key: [] for key in CANDIDATES}
    scopes = {}
    for label, root in roots:
        if not root.is_dir():
            scopes[label] = "ABSENT"
            continue
        scopes[label] = "PRESENT_FIRST_LEVEL_CHECKED"
        for path in root.iterdir():
            name = (
                path.name.casefold().replace("-", "").replace("_", "").replace(" ", "")
            )
            for key in CANDIDATES:
                if name.startswith(key):
                    hits[key].append(label + "/" + path.name)
    return scopes, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "manifest",
        "stage002",
        "stage004",
        "project",
        "dated-root",
        "task001-cache",
        "output",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    enable_offline()
    ensure(
        not a.output.resolve().is_relative_to(REPO),
        "output must stay outside tracked worktree",
    )
    ensure(file_hash(a.manifest) == MANIFEST_SHA, "fixed release changed")
    data = read_json(a.manifest)
    frozen = a.stage004 / "run-v2"
    seal = read_json(frozen / "freeze.json")
    prior = read_json(P0 / "asset-receipt.json")
    folds = read_json(REPO / "results/mechanism_audit/frozen-splits.json")["folds"]
    ledger = {row["object_sha256"]: row for row in csv_rows(P0 / "object-history.csv")}
    rows, role_rows = [], []
    labels = Counter()
    fieldnames = set()
    for category, bucket in sorted(folds.items()):
        fit, cal, dev = (set(bucket[s]) for s in ("fit", "calibration", "development"))
        ensure(not (fit & cal or fit & dev or cal & dev), "normal roles overlap")
        for part in ("train", "test"):
            records = data[part][category]
            fieldnames.update(key for rec in records for key in rec)
            ids, order = ordered_groups(records, category)
            phase = (
                "development"
                if part == "train" and category in INITIAL
                else ("exploratory" if category in INITIAL else "confirmatory")
            )
            if part == "train":
                ensure(
                    ids == fit | cal | dev and (len(fit), len(cal)) == (18, 6),
                    "normal roles differ",
                )
                ensure(
                    all(not row["object_anomaly"] for row in records),
                    "test label in train cohort",
                )
            else:
                ensure(not ids & (fit | cal | dev), "train/test identities overlap")
            expected = {
                i
                for i, row in ledger.items()
                if row["category"] == category
                and (row["official_group"] == "train_good") == (part == "train")
            }
            ensure(ids == expected, "P0 ledger disagrees with cache")
            for key in ids:
                row = ledger[key]
                ensure(
                    row["independent_status"] == "USED_HISTORICALLY",
                    "unexpected history",
                )
                if part == "train":
                    role = next(
                        name
                        for name, cohort in (
                            ("fit", fit),
                            ("calibration", cal),
                            ("development", dev),
                        )
                        if key in cohort
                    )
                    ensure(
                        row["TASK007A2"].split(";")[0] == role,
                        "historical role disagrees",
                    )
                labels[row["official_group"]] += 1
            path = Path("run-v2") / phase / category / (part + "-features")
            rows.append(
                inspect_cache(
                    a.stage004 / path,
                    order,
                    prior["asset_evidence"][category][part + "_features"],
                    ids,
                    part,
                    category,
                    path.as_posix(),
                    seal,
                )
            )
        role_rows.append(
            {
                "category": category,
                "fit": len(fit),
                "calibration": len(cal),
                "development": len(dev),
                "test_good": sum(
                    r["category"] == category and r["official_group"] == "test_good"
                    for r in ledger.values()
                ),
                "test_ng": sum(
                    r["category"] == category and r["official_group"] == "test_ng"
                    for r in ledger.values()
                ),
                "fit_views": len(fit) * 12,
                "fit_images": len(fit) * 120,
                "historical_use": "ALL_SEEN",
                "retrieval_pool_if_later_authorized": "FIT_ONLY",
            }
        )
    ensure(
        labels == {"train_good": 299, "test_good": 200, "test_ng": 499},
        "release cohort differs",
    )
    upstream = a.stage002 / "inputs/upstream"
    source_config = seal["binding"]["inherited_v1"]["config"]
    weight = a.stage002 / "inputs/weights" / source_config["backbone"]
    ensure(weight.stat().st_size == prior["weights_bytes"], "weight length changed")
    known = (
        ("vicad_root", a.stage002.parent),
        ("dated_root", a.dated_root),
        ("project", a.project),
        ("stage002_archives", a.stage002 / "archives"),
        ("stage002_cache", a.stage002 / "cache"),
        ("stage004_archives", a.stage004 / "holdout/archives"),
        ("task001_cache", a.task001_cache),
    )
    scopes, hits = search_candidates(known)
    archive = a.stage002 / "cache/jsons.zip"
    with zipfile.ZipFile(archive) as pkg:
        members = pkg.namelist()
    a.output.mkdir(parents=True, exist_ok=False)
    csv_write(a.output / "feature-cache-inventory.csv", rows)
    csv_write(a.output / "history-usage.csv", role_rows)
    sources = {
        name: file_hash(upstream / name)
        for name in (
            "README.md",
            "data/README.md",
            "data/gen_metadata/m2ad.py",
            "data/ad_dataset.py",
            "util/m2ad_utils.py",
        )
    }
    scope = {
        "scan_scope": scopes,
        "candidate_name_matches": hits,
        "release_objects": dict(labels),
        "manifest_fields": sorted(fieldnames),
        "views": VIEWS,
        "lamps": LIGHTS,
        "source_files_sha256": sources,
        "source_commit_expected": source_config["upstream_revision"],
        "manifest_sha256": MANIFEST_SHA,
        "metadata_archive_members": members,
        "metadata_archive_sha256": file_hash(archive),
        "cache_seal_commit": seal["git_sha"],
        "cache_seal_sha256": file_hash(frozen / "freeze.json"),
        "weight_bytes": weight.stat().st_size,
        "weight_historical_sha256": source_config["backbone_sha256"],
        "tensor_payload_bytes": sum(r["payload_bytes"] for r in rows),
        "verified_headers": len(rows),
        "model_forwards": 0,
        "new_scores": 0,
        "experimental_download_bytes": 0,
    }
    (a.output / "inventory-receipt.json").write_bytes(
        (json.dumps(scope, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    main()
