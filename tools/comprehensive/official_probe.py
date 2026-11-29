"""Profile unchanged official inference and an exact in-memory encoder replay."""
import argparse
from collections import abc
import collections
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from tools.comprehensive.benchmark import assert_compute_idle, repetitions
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import REPO, UPSTREAM, WEIGHT
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, pinned_upstream, read_json, write_json


def capture_encoder(encoder, operation):
    cache = {}

    def capture(name, value):
        check(name not in cache and torch.is_tensor(value), "unexpected frozen encoder call")
        cache[name] = value.detach().to(device="cpu", copy=True)
        return value

    original = encoder.prepare_tokens

    def prepare(*args, **kw):
        return capture("tokens", original(*args, **kw))

    with ExitStack() as stack:
        stack.enter_context(patch.object(encoder, "prepare_tokens", prepare))
        for index, block in enumerate(encoder.blocks):
            hook = block.register_forward_hook(
                lambda module, args, value, index=index: capture(index, value)
            )
            stack.callback(hook.remove)
        output = operation()
    check("tokens" in cache and len(cache) > 1, "no encoder blocks captured")
    return cache, output


def replay_encoder(encoder, operation, cache, device):
    accessed = set()

    def replacement(name):
        def get(*args, **kwargs):
            check(name in cache and name not in accessed, "cached encoder call differs")
            accessed.add(name)
            return cache[name].to(device)
        return get

    with ExitStack() as stack:
        stack.enter_context(patch.object(encoder, "prepare_tokens", replacement("tokens")))
        for index, block in enumerate(encoder.blocks):
            stack.enter_context(patch.object(block, "forward", replacement(index)))
        output = operation()
    check(accessed == set(cache), "cached encoder did not replay the same calls")
    return output


def model_inputs(args, official_run):
    if not hasattr(collections, "Iterable"):
        collections.Iterable = abc.Iterable
    from configs import get_cfg
    from data.utils import get_transforms
    from model import get_model
    from model.dinomaly_utils import vit_encoder as dino
    from model.inp_former_utils import vit_encoder as inp
    from trainer.dinomaly_trainer import DinomalyTrainer
    from trainer.inpformer_trainer import INPFormerTrainer
    from util.util import setup_cfg

    dino._WEIGHTS_DIR = inp._WEIGHTS_DIR = str(args.weight.parent)
    cfg = get_cfg(argparse.Namespace(cfg_path=official_run.CONFIGS[args.model], mode="test", setup="M2AD-Synergy",
                                     sleep=-1, memory=-1))
    cfg = setup_cfg(cfg, "M2AD-Synergy", args.category)
    cfg.model.kwargs["checkpoint_path"] = str(args.checkpoint)
    network = get_model(cfg.model).cuda().eval()
    trainer = DinomalyTrainer if args.model == "dinomaly" else INPFormerTrainer
    slot = trainer.__new__(trainer)
    slot.net = network
    tf = get_transforms(cfg, train=False, cfg_transforms=cfg.test_data.test_transforms)
    return slot, network.model.encoder, tf


@torch.inference_mode()
def profile(args, official_run):
    assert_compute_idle()
    frozen_hash = official_run.validate_checkpoint(args.checkpoint, args.model, args.category, args.upstream)
    check(digest(args.weight) == WEIGHT, "official backbone bytes changed")
    slot, encoder, transform = model_inputs(args, official_run)
    data = args.release_root / "dataset"
    manifest_path = data / "jsons/meta_unsupervised.json"
    registry = read_json(manifest_path)
    records = groups(registry["test"][args.category], args.category)
    first_object = [row for row in records if row.identity == records[0].identity]
    check(len(first_object) == 12, "profile requires a complete physical object")
    result = {"method": args.model, "category": args.category, "checkpoint_sha256": frozen_hash,
              "backbone_sha256": WEIGHT, "upstream": UPSTREAM, "foreign_cuda_process_check": True,
              "scope": "Official image transform through per-image anomaly maps and scores, excluding evaluation",
              "cache_scope": "Host RAM replay of exact encoder tokens, includes transfer to GPU and unchanged decoder",
              "cache_excludes_disk_load": True, "sample_rule": "first object in canonical test manifest order",
              "frozen_parameters": sum(p.numel() for p in encoder.parameters()),
              "total_parameters": sum(p.numel() for p in slot.net.parameters()),
              "checkpoint_bytes": args.checkpoint.stat().st_size, "external_normal_prototype_bytes": 0,
              "learned_prototype_parameter_bytes": sum(p.numel() * p.element_size()
                                                       for p in getattr(slot.net, "INP", ())),
              "probes": []}
    result["non_backbone_parameters"] = result["total_parameters"] - result["frozen_parameters"]

    def score(images):
        slot.imgs = images
        slot.forward(train=False)
        return slot.compute_anomaly_scores()

    for limit in (1, 12):
        paths = [data / path for group in first_object[:limit] for path in group.paths]
        batches = [paths[start:start + 12] for start in range(0, len(paths), 12)]

        def image_batch(batch):
            tensors = []
            for path in batch:
                with Image.open(path) as image:
                    tensors.append(transform(image.convert("RGB")))
            return torch.stack(tensors).cuda()

        traces = []
        for batch in batches:
            images = image_batch(batch)
            cache, original = capture_encoder(encoder, lambda: score(images))
            dummy = torch.empty_like(images)
            replayed = replay_encoder(encoder, lambda: score(dummy), cache, images.device)
            for actual, expected in zip(replayed, original, strict=True):
                np.testing.assert_array_equal(actual, expected)
            traces.append((cache, dummy))

        def raw_scores():
            return [score(image_batch(batch)) for batch in batches]

        def cached_scores():
            return [replay_encoder(encoder, lambda: score(dummy), cache, dummy.device) for cache, dummy in traces]

        def tensorize(operation):
            return torch.from_numpy(np.concatenate([scores for _, scores in operation()]))

        for mode, operation, count in (("raw", raw_scores, 3), ("cached_encoder_replay", cached_scores, 7)):
            measured = repetitions(lambda: tensorize(operation), count, True)
            result["probes"].append({"mode": mode, "images": len(paths), **measured,
                                     "host_cache_bytes": sum(t.numel() * t.element_size()
                                                             for cache, _ in traces for t in cache.values())
                                     if mode == "cached_encoder_replay" else 0})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "release-root", "weight", "checkpoint", "output"):
        parser.add_argument("--" + key, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--model", choices=("dinomaly", "inpformer"), required=True)
    args = parser.parse_args()
    check(not args.output.is_relative_to(REPO) and not args.output.exists(), "use a new external result path")
    enable_offline()
    sys.path.insert(0, str(REPO / "tools/environment"))
    import run_baseline as official_run

    with pinned_upstream(args.upstream, UPSTREAM):
        write_json(args.output, profile(args, official_run))


if __name__ == "__main__":
    main()
