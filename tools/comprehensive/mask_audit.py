"""Verify the actual fused mask pixels by released product identity."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.comprehensive.ablation import ABLATION_SOURCES, PROTOCOL, assert_auc
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import FREEZE, REPO, roots, scope_for
from vicad_refinement.data import load_groups
from vicad_syn.experiment import check, digest, read_json, write_json


def canonical_masks(groups, classes, displayed, masks):
    scope = defaultdict(list)
    for group in groups:
        row = group.records[0]
        class_name, object_name = row["cls_name"], row["object_name"]
        scope[class_name, f"{object_name}_{group.view}"].append(
            (class_name, object_name, int(row["object_anomaly"]), group.view)
        )
    actual = defaultdict(list)
    original_order = {}
    for index, (cls, name, data) in enumerate(zip(classes, displayed, masks, strict=True)):
        mask = np.asarray(data)
        check(mask.shape == (224, 224) and ((mask == 0) | (mask == 1)).all(), "invalid official fused mask")
        normalized = np.ascontiguousarray(mask, dtype=np.uint8)
        actual[str(cls), str(name)].append((bool(normalized.any()), sha256(normalized).hexdigest(), index))
    check(scope.keys() == actual.keys(), "fused mask keys differ from manifest")
    by_identity = {}
    for alias, identities in scope.items():
        expected = sorted(identities, key=lambda item: item[2])
        found = sorted(actual[alias])
        check(len(expected) == len(found) and len({i[2] for i in expected}) == len(expected),
              "fused mask identity multiplicity differs")
        for identity, (present, checksum, index) in zip(expected, found, strict=True):
            check(identity[2] or not present, "normal product has a nonempty fused mask")
            by_identity[identity] = (present, checksum)
            original_order[identity] = index
    order_hash = sha256()
    for group in groups:
        row = group.records[0]
        key = (row["cls_name"], row["object_name"], int(row["object_anomaly"]), group.view)
        order_hash.update(np.ascontiguousarray(masks[original_order[key]], dtype=np.uint8))
    return by_identity, order_hash.hexdigest()


def from_fused(groups, folder, files):
    values = []
    for name in ("cls_names", "names", "masks"):
        path = folder / f"view_instance_{name}.npy"
        binding = files[path.name]
        check(path.stat().st_size == binding["bytes"] and digest(path) == binding["sha256"],
              f"fused artifact bytes changed: {path}")
        values.append(np.load(path, mmap_mode="r", allow_pickle=False))
    return canonical_masks(groups, *values)


def compare_seed(folder, historical, groups, plan, seed, verify_all=False):
    bundle = read_json(folder / "ablation.json")
    prior = read_json(historical / "evaluation.json")
    pretest = read_json(historical.parent / "pretest.json")["binding"]
    checkpoint = bundle["checkpoint_sha256"]
    check(bundle["status"] == "PASS" and bundle["protocol_sha256"] == digest(PROTOCOL)
          and bundle["freeze_sha256"] == pretest["input_freeze_sha256"] == FREEZE
          and pretest["checkpoints"][str(seed)] == checkpoint == prior["training"]["checkpoint_sha256"],
          "ablation does not bind the frozen checkpoint")
    settings = plan["ablation"] if seed == plan["primary_seed"] else plan["repeated_settings"]
    check(set(bundle["settings"]) == set(settings), "ablation setting coverage differs")
    selected = prior["scores"]["selected"]
    frozen_masks, frozen_order_hash = from_fused(groups, historical / "selected", selected["fused_and_patch_inputs"])
    check(bundle["canonical_view_masks_sha256"] == frozen_order_hash,
          "locally rebuilt masks differ from TASK-004 in canonical pixel order")
    if verify_all:
        check(digest(historical / "checkpoint.pt") == checkpoint, "ablation checkpoint bytes changed")
    for name, result in bundle["settings"].items():
        if source := ABLATION_SOURCES.get(name):
            item = prior["scores"][source]
            fused_root = historical / source
        else:
            item, fused_root = result, folder / name
        files = item["fused_and_patch_inputs"]
        found, ordered_hash = from_fused(groups, fused_root, files)
        if verify_all:
            checked_masks = {"view_instance_cls_names.npy", "view_instance_names.npy", "view_instance_masks.npy"}
            for file, evidence in files.items():
                if file not in checked_masks:
                    path = fused_root / file
                    check(path.stat().st_size == evidence["bytes"] and digest(path) == evidence["sha256"],
                          f"ablation array bytes changed: {path}")
        check(found == frozen_masks and ordered_hash == frozen_order_hash, f"{name}: fused mask pixels differ")
        scores = folder / f"{name}-identity.json"
        check(digest(scores) == result["identity_sha256"], "canonical score bytes changed")
        payload = read_json(scores)
        observed_labels = {(*row["identity"], row["view"]): bool(row["label"]) for row in payload["views"]}
        check(len(payload["views"]) == len(observed_labels)
              and observed_labels == {key: pair[0] for key, pair in found.items()}, f"{name}: view labels differ")
        assert_auc(payload, result)
    return {"checkpoint_sha256": checkpoint, "ablation_sha256": digest(folder / "ablation.json"),
            "canonical_masks_sha256": frozen_order_hash, "views": len(frozen_masks), "settings": list(settings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "bird", "holdout", "frozen", "ablation", "output"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--verify-all", action="store_true", help="also hash checkpoints and all saved arrays")
    parser.add_argument("--prior", type=Path, help="reuse validated receipts while live jobs are still running")
    args = parser.parse_args()
    check(not args.output.exists() and not args.output.is_relative_to(REPO), "new external audit destination required")
    enable_offline()
    frozen = args.frozen / "freeze.json"
    check(digest(frozen) == FREEZE, "TASK-004 freeze changed")
    base = read_json(frozen)["binding"]["inherited_v1"]["config"]
    registry = read_json(REPO / "vicad_syn/refinement/protocol.json")
    plan = read_json(PROTOCOL)
    prior = read_json(args.prior) if args.prior else None
    if prior:
        check(prior["protocol_sha256"] == digest(PROTOCOL) and prior["freeze_sha256"] == FREEZE
              and (prior["checked_all_arrays"] or not args.verify_all), "prior audit has a different scope")
    observed = {}
    for name in plan["ablation_order"]:
        folder = args.ablation / name
        completed = sorted(folder.glob("seed-*/ablation.json"))
        if not completed:
            continue
        root = roots(name, args.initial, args.bird, args.holdout)
        groups = load_groups(root, name, base, registry["confirmatory_groups"].get(name, (30, 70)), "test")
        for bundle in completed:
            seed = int(bundle.parent.name.removeprefix("seed-"))
            key = f"{name}/{seed}"
            cached = prior["verified"].get(key) if prior else None
            if cached and cached["ablation_sha256"] == digest(bundle):
                observed[key] = cached
                continue
            historical = args.frozen / scope_for(name) / name / bundle.parent.name
            row = compare_seed(bundle.parent, historical, groups, plan, seed, args.verify_all)
            observed[key] = row
            print(f"{name}/{seed}: {row['views']} masks verified for {len(row['settings'])} settings", flush=True)
    write_json(args.output, {"protocol_sha256": digest(PROTOCOL), "freeze_sha256": FREEZE,
                             "checked_all_arrays": args.verify_all, "verified": observed})


if __name__ == "__main__":
    main()
