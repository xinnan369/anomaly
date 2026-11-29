"""Read saved tensor metadata and distinguish optimizer registration from updates."""
import argparse
from pathlib import Path

import torch

from tools.comprehensive.collect import MODELS, PROTOCOL
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import FREEZE, REPO, WEIGHT
from vicad_syn.experiment import check, digest, read_json, write_json


def load_metadata(path):
    return torch.load(str(path), map_location="meta", mmap=True, weights_only=True)


def count(tensors):
    return sum(value.numel() for value in tensors)


def optimizer_state(optimizer):
    slots = [item for group in optimizer["param_groups"] for item in group["params"]]
    state = optimizer["state"]
    check(len(set(slots)) == len(slots) and set(state) <= set(slots), "invalid optimizer IDs")
    check(all("exp_avg" in item and "exp_avg_sq" in item
              and item["exp_avg"].shape == item["exp_avg_sq"].shape for item in state.values()),
          "Adam-family moment state is inconsistent")
    moments = [item["exp_avg"] for item in state.values()]
    return {"registered_tensors": len(slots), "tensors_with_moments": len(moments),
            "parameters_with_moments": count(moments)}


def official(root, category, model, backbone_params, backbone_bytes):
    directory = root / "train" / model / category
    status = read_json(directory / "status.json")
    checkpoint = status["final_checkpoint"]
    path = directory / checkpoint["path"]
    saved = load_metadata(path)
    check(saved["iter"] == (29000 if category == "Dice" else 30000) and saved["epoch"] == 100,
          "read a different checkpoint epoch")
    check(not any("encoder" in key.split(".") for key in saved["net"]), "unexpected serialized backbone")
    # INP-Former registers the same modules on the outer object and under model.
    # Each top-level tensor is the unique copy for parameter counting.
    selected = {name: tensor for name, tensor in saved["net"].items()
                if model == "dinomaly" or not name.startswith("model.")}
    state = optimizer_state(saved["optimizer"])
    remaining = count(selected.values())
    check(status["parameters"] == remaining + backbone_params
          and status["optimizer_parameters"] == status["parameters"]
          and state["parameters_with_moments"] == remaining, "saved optimizer does not support the frozen count")
    weight, = status["weights"]
    weight_path = directory / weight["path"]
    check(weight_path.stat().st_size == weight["bytes"] and path.stat().st_size == checkpoint["bytes"],
          "serialized sizes differ from the verified receipts")
    return {"category": category, "model": model, "checkpoint_sha256": checkpoint["sha256"],
            "total_parameters": status["parameters"], "backbone_parameters_without_update_state": backbone_params,
            "requires_grad_at_trainer_construction": status["trainable_parameters"],
            "optimizer_registered_parameters": status["optimizer_parameters"], **state,
            "backbone_file_bytes": backbone_bytes, "task_weights_file_bytes": weight["bytes"],
            "full_training_checkpoint_bytes": checkpoint["bytes"],
            "external_normal_prototype_bytes": 0,
            "learned_prototype_parameter_bytes": sum(t.numel() * t.element_size() for key, t in selected.items()
                                                     if key.startswith("INP."))}


def refinement(directory, backbone_params, backbone_bytes):
    path = directory / "checkpoint.pt"
    latest = directory / "latest.pt"
    receipt = read_json(directory / "training.json")
    check(digest(path) == receipt["checkpoint_sha256"], "refinement checkpoint changed")
    final = load_metadata(path)
    training = load_metadata(latest)
    check(final["binding"] == training["binding"] == receipt["binding"]
          and len(training["records"]) == final["epoch"], "refinement training state differs from freeze")
    state = optimizer_state(training["optimizer"])
    predictor = final["predictor"]
    trainable = count(predictor.values())
    check(trainable == receipt["trainable_parameters"] == state["parameters_with_moments"],
          "refinement optimizer state does not support the count")
    reference = final["prototypes"]
    prototype_bytes = reference.numel() * reference.element_size()
    check(prototype_bytes == receipt["prototype_float32_bytes"], "refinement prototype size differs")
    common = {"category": "Bird", "seed": 42, "backbone_file_bytes": backbone_bytes,
              "backbone_parameters_without_update_state": backbone_params,
              "external_normal_prototype_bytes": prototype_bytes, "learned_prototype_parameter_bytes": 0,
              "checkpoint_sha256": receipt["checkpoint_sha256"],
              "shared_frozen_checkpoint_bytes": path.stat().st_size}
    return [
        {**common, "model": "B2", "total_parameters": backbone_params, "task_weight_tensor_bytes": 0,
         "requires_grad_at_trainer_construction": 0, "optimizer_registered_parameters": 0,
         "parameters_with_moments": 0, "independent_training_checkpoint_bytes": 0},
        {**common, "model": "B6", "total_parameters": backbone_params + trainable,
         "task_weight_tensor_bytes": sum(t.numel() * t.element_size() for t in predictor.values()),
         "requires_grad_at_trainer_construction": trainable, "optimizer_registered_parameters": trainable,
         **state, "independent_training_checkpoint_bytes": latest.stat().st_size,
         "training_checkpoint_sha256": digest(latest)},
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("official-root", "frozen", "weight", "output"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    check(not args.output.exists() and not args.output.is_relative_to(REPO), "use a new external audit output")
    enable_offline()
    check(digest(args.weight) == WEIGHT and digest(args.frozen / "freeze.json") == FREEZE,
          "unexpected frozen backbone or freeze ticket")
    backbone = load_metadata(args.weight)
    backbone_params = count(backbone.values())
    backbone_bytes = args.weight.stat().st_size
    rows = [official(args.official_root, category, model, backbone_params, backbone_bytes)
            for category in read_json(PROTOCOL)["baseline_order"] for model in MODELS]
    rows.extend(refinement(args.frozen / "confirmatory/Bird/seed-42", backbone_params, backbone_bytes))
    write_json(args.output, {"status": "PASS", "backbone_sha256": WEIGHT, "rows": rows,
                            "method": "read-only PyTorch metadata of final and optimizer checkpoints"})


if __name__ == "__main__":
    main()
