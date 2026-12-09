"""Execute fixed DINOv2 readouts without changing backbone weights."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_refinement.model import MultiLayerBackbone
from vicad_syn.data.cache import Images
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, pinned_upstream, read_json, write_json

CONFIG = REPO / "results/looped_backbone/frozen.json"
CASES = REPO / "results/looped_backbone/cases.json"
BACKBONE = REPO / "vicad_syn/configs/experiment.json"
P = 256


def block_path(blocks, x):
    for block in blocks:
        x = block(x)
    return x


def update(blocks, state, alpha):
    transformed = block_path(blocks, state)
    return transformed if alpha == 1 else state + alpha * (transformed - state)


def states(encoder, images):
    tokens = encoder.prepare_tokens_with_masks(images)
    check(
        tokens.shape[1:] == (261, 768) and encoder.num_register_tokens == 4,
        "token layout changed",
    )
    blocks = encoder.blocks
    h4 = block_path(blocks[:4], tokens)
    h8 = block_path(blocks[4:8], h4)
    h12 = block_path(blocks[8:], h8)
    return h4, h8, h12


def feature(encoder, state):
    return normalize(encoder.norm(state)[:, 5:].float(), dim=-1)


def forward(encoder, images, alpha):
    h4, h8, h12 = states(encoder, images)
    window, suffix = encoder.blocks[4:8], encoder.blocks[8:]
    direct = update(window, h8, 1)
    damped = h8 + alpha * (direct - h8)
    raw = {
        "b4": h4,
        "b8": h8,
        "b12": h12,
        "loop8": damped,
        "loop12": block_path(suffix, damped),
        "direct8": direct,
        "direct12": block_path(suffix, direct),
        "skip12": block_path(suffix, h4),
    }
    readouts = {key: feature(encoder, x) for key, x in raw.items()}
    values = {
        key: readouts[key]
        for key in ("b8", "b12", "loop8", "loop12", "direct8", "direct12", "skip12")
    }
    values.update(
        {
            "old48": readouts["b8"] - readouts["b4"],
            "old812": readouts["b12"] - readouts["b8"],
            "cycle": readouts["loop8"] - readouts["b8"],
            "direct_delta": readouts["direct8"] - readouts["b8"],
            "skip_delta": readouts["skip12"] - readouts["b4"],
        }
    )
    packed = torch.stack(tuple(values.values()))
    check(bool(torch.isfinite(packed).all()), "nonfinite features")
    diag = {
        "h8_token_mean_norm": h8.norm(dim=-1).mean(),
        "s2_token_mean_norm": damped.norm(dim=-1).mean(),
        "loop_patch_cosine": (readouts["loop8"] * readouts["b8"]).sum(-1).mean(),
        "old_update_rms": values["old812"].square().sum(-1).mean().sqrt(),
        "loop_update_rms": values["cycle"].square().sum(-1).mean().sqrt(),
        "hidden_relative_update": (damped - h8).norm() / h8.norm().clamp_min(1e-8),
        "loop_update_direction_cosine": torch.nn.functional.cosine_similarity(
            values["cycle"], values["old48"], dim=-1
        ).mean(),
    }
    return (
        list(values),
        packed.half(),
        {key: float(value) for key, value in diag.items()},
    )


def state_digest(model):
    result = sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def registered_cases(manifest, config):
    result = {}
    for category, fold in read_json(REPO / config["fit"])["folds"].items():
        records = groups(manifest["train"][category], category)
        ids = [k for values in fold.values() for k in values]
        check(
            len(set(ids)) == len(ids)
            and set(ids) == {g.identity for g in records}
            and all(
                not r["image_anomaly"] and not r["object_anomaly"]
                for g in records
                for r in g.records
            ),
            "normal split changed",
        )
        row_index = {(g.identity, g.view): g.paths for g in records}
        cases = {}
        for obj in fold["development"]:
            cases[obj] = {}
            for view in config["views"]:
                seed = int.from_bytes(
                    sha256(
                        f"{config['seed']}:{category}:{obj}:{view}".encode()
                    ).digest()[:8],
                    "little",
                )
                rng = np.random.default_rng(seed)
                y, x = [int(v) for v in rng.integers(0, 13, size=2)]
                cases[obj][view] = {
                    "seed": seed,
                    "lights": rng.permutation(10).tolist(),
                    "wide_origin": [y, x],
                }
        paths = "".join(
            f"{p}\n" for o in ids for v in config["views"] for p in row_index[o, v]
        )
        result[category] = {
            "split": fold,
            "path_order_sha256": sha256(paths.encode()).hexdigest(),
            "cases": cases,
        }
    return result


def perturb(images, case, spec):
    count, width, alpha = spec
    lights = case["lights"][:count]
    changed = images[lights].clone()
    if width == 0:
        changed += alpha
        return lights, [], changed
    y, x = case["wide_origin"]
    if width == 2:
        y, x = y + 1, x + 1
    edge = width * 14
    crop = changed[:, :, y * 14 : y * 14 + edge, x * 14 : x * 14 + edge]
    grid = torch.arange(edge, device=crop.device) // 3
    checker = ((grid[:, None] + grid[None, :]) % 2).to(crop) * 2 - 1
    crop.lerp_(crop.flip(-1) + checker * 0.85, alpha)
    roi = [i * 16 + j for i in range(y, y + width) for j in range(x, x + width)]
    return lights, roi, changed


def smoke(model, args, config, manifest, device):
    cohort = groups(manifest["train"]["Car"], "Car")
    g = next(g for g in cohort if g.view == "000")
    encoder = model.encoder
    images = torch.stack(list(Images(args.initial, g.paths))).to(device)
    hidden = states(encoder, images)
    measured = torch.stack([feature(encoder, x) for x in hidden], dim=1)
    patch_norms = measured.norm(dim=-1)
    check(
        all(bool(torch.isfinite(x).all()) for x in hidden)
        and bool(torch.isfinite(patch_norms).all())
        and float((patch_norms - 1).abs().max()) < 1e-6,
        "hidden states or readout norms invalid",
    )
    official = model(images)
    differences = (measured - official).abs().amax(dim=(0, 2, 3)).tolist()
    check(max(differences) <= config["smoke_tolerance"], "K1 FP32 failed")
    f = args.frozen / "development/Car/train-features/features.npy"
    record = read_json(f.with_name("features.json"))
    expected = sha256(
        "".join(p + "\n" for item in cohort for p in item.paths).encode()
    ).hexdigest()
    check(
        expected == record["binding"]["order_sha256"] and digest(f) == record["sha256"],
        "historical cache identity",
    )
    index = cohort.index(g)
    stored = np.load(f, mmap_mode="r", allow_pickle=False)[index * 10 : index * 10 + 10]
    quantized = measured.half().cpu().numpy()
    historical = float(
        np.max(np.abs(quantized.astype(np.float32) - stored.astype(np.float32)))
    )
    quantization = float((measured - measured.half().float()).abs().max())
    check(
        historical <= 2 * quantization + config["smoke_tolerance"],
        "historical float16 mismatch",
    )
    return {
        "fp32_max_abs_B4_B8_B12": differences,
        "historical_fp16_max_abs": historical,
        "float16_rounding_max_abs": quantization,
        "fp32_patch_norm_range": [float(patch_norms.min()), float(patch_norms.max())],
        "mean_hidden_token_norm_B4_B8_B12": [
            float(x.norm(dim=-1).mean()) for x in hidden
        ],
        "historical_cache_sha256": record["sha256"],
        "object": g.identity,
        "input_sha256": [digest(args.initial / p) for p in g.paths],
    }


def stability(encoder, images):
    result = []
    calls = []
    hooks = [
        block.register_forward_hook(lambda *unused: calls.append(True))
        for block in encoder.blocks
    ]
    try:
        for name, k, alpha in (
            ("original", 1, 1),
            ("main", 2, 0.5),
            ("direct", 2, 1),
            ("k3", 3, 0.5),
            ("k4", 4, 0.5),
            ("nonrecursive", 2, 1),
        ):
            if images.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            calls.clear()
            h4 = block_path(
                encoder.blocks[:4], encoder.prepare_tokens_with_masks(images)
            )
            h8 = block_path(encoder.blocks[4:8], h4)
            current, previous = h8, h4
            if name == "nonrecursive":
                original = block_path(encoder.blocks[8:], h8)
                check(
                    bool(torch.isfinite(original).all()), "nonfinite original control"
                )
                current, previous = h4, h4
            else:
                for _ in range(1, k):
                    previous = current
                    current = update(encoder.blocks[4:8], current, alpha)
            measured = feature(encoder, block_path(encoder.blocks[8:], current))
            if images.is_cuda:
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            check(
                len(calls) == 8 + 4 * k and bool(torch.isfinite(measured).all()),
                "invalid stability path",
            )
            result.append(
                {
                    "path": name,
                    "K": k,
                    "alpha": alpha,
                    "block_calls": len(calls),
                    "token_norm": float(current.norm(dim=-1).mean()),
                    "relative_update": float(
                        (current - previous).norm() / previous.norm().clamp_min(1e-8)
                    ),
                    "prefix_cosine": float(
                        (feature(encoder, current) * feature(encoder, h4))
                        .sum(-1)
                        .mean()
                    ),
                    "forward_seconds": elapsed,
                }
            )
    finally:
        for handle in hooks:
            handle.remove()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "weight",
        "upstream",
        "frozen",
        "output",
    ):
        parser.add_argument(
            "--" + key,
            type=lambda v: Path(v).resolve(),
            required=key in ("manifest", "output"),
        )
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    enable_offline()
    check(digest(args.manifest) == MANIFEST, "fixed manifest differs")
    manifest, config = read_json(args.manifest), read_json(CONFIG)
    if args.freeze:
        check(not args.output.exists(), "refusing to overwrite preregistration")
        write_json(args.output, registered_cases(manifest, config))
        return
    check(not args.output.is_relative_to(REPO), "external result directory required")
    args.output.mkdir(parents=True, exist_ok=False)
    base = read_json(BACKBONE)
    check(digest(args.weight) == base["backbone_sha256"], "weight digest differs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    free = torch.cuda.mem_get_info()[0] if device.type == "cuda" else 0
    disk = shutil.disk_usage(args.output).free
    views = config["views"] if free >= 3 * 1024**3 and disk >= 10 * 1024**3 else ["000"]
    with (
        pinned_upstream(args.upstream, base["upstream_revision"]),
        torch.inference_mode(),
    ):
        model = MultiLayerBackbone(args.weight, base, (4, 8, 12)).to(device)
        check(
            not model.training and all(not p.requires_grad for p in model.parameters()),
            "backbone not frozen",
        )
        before = state_digest(model)
        result = smoke(model, args, config, manifest, device)
        write_json(args.output / "smoke.json", result)
        if not args.smoke:
            from tools.attribution.looped_experiment import experiment

            experiment(args, manifest, config, model, device, views)
        check(
            before == state_digest(model)
            and digest(args.weight) == base["backbone_sha256"],
            "backbone changed",
        )
    write_json(
        args.output / "receipt.json",
        {
            "state_sha256_before_after": before,
            "weight_sha256": base["backbone_sha256"],
            "manifest_sha256": MANIFEST,
            "config_sha256": digest(CONFIG),
            "cases_sha256": digest(CASES),
            "device": str(device),
            "views": views,
            "free_cuda_bytes_start": free,
            "free_disk_bytes_start": disk,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if device.type == "cuda"
            else None,
            "torch": torch.__version__,
            "experimental_download_bytes": 0,
            "training_runs": 0,
            "official_evaluation_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
