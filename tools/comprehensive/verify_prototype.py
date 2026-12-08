"""Check a fixed local subset of saved B2 contributions without building a predictor."""
import argparse
from pathlib import Path

import numpy as np
import torch

from tools.comprehensive.ablation import frozen_payload
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.prototype import score_prototype
from tools.comprehensive.resources import FREEZE, REPO
from vicad_refinement.data import as_tensor, load_features, load_groups
from vicad_syn.data.manifest import VIEWS
from vicad_syn.experiment import check, digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bird", "frozen", "ablation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists() and not args.output.resolve().is_relative_to(REPO),
          "write a new external evidence file")
    enable_offline()
    torch.set_num_threads(2)
    ticket = args.frozen / "freeze.json"
    check(digest(ticket) == FREEZE, "TASK-004 freeze changed")
    base = read_json(ticket)["binding"]["inherited_v1"]["config"]
    folder = args.frozen / "confirmatory/Bird"
    groups = load_groups(args.bird, "Bird", base, (30, 70), "test")
    indices = [0, len(groups) // 2, len(groups) - 1]
    views = [VIEWS.index(groups[index].view) for index in indices]
    checkpoint = folder / "seed-42"
    training = read_json(checkpoint / "training.json")
    prototype = frozen_payload(checkpoint, training, "Bird", base, "cpu")["prototypes"]
    features = as_tensor(load_features(folder / "test-features"), indices, "cpu")
    generated = score_prototype(features, prototype[views]).numpy()
    run = args.ablation / "Bird/seed-42"
    result = read_json(run / "ablation.json")
    check(result["checkpoint_sha256"] == training["checkpoint_sha256"], "B2 inputs are not checkpoint bound")
    path = run / "B2/patch-contributions.npy"
    source = result["settings"]["B2"]["fused_and_patch_inputs"][path.name]["sha256"]
    check(digest(path) == source, "saved B2 contributions changed")
    saved = np.load(path, mmap_mode="r", allow_pickle=False)[indices]
    np.testing.assert_allclose(generated, saved, rtol=3e-5, atol=2e-6)
    write_json(args.output, {"status": "PASS", "category": "Bird", "seed": 42, "feature_group_indices": indices,
                             "prototype_source_checkpoint_sha256": training["checkpoint_sha256"],
                             "saved_b2_sha256": source, "predictor_instantiated": False,
                             "device": "CPU", "values_checked": int(saved.size),
                             "max_abs_difference": float(np.abs(generated - saved).max()),
                             "rtol": 3e-5, "atol": 2e-6})


if __name__ == "__main__":
    main()
