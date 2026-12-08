"""Small frozen-forward RGB texture and gain controls on normal objects."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_refinement.model import MultiLayerBackbone
from vicad_refinement.synthetic import patch_mask, perturb
from vicad_syn.data.cache import Images
from vicad_syn.data.manifest import groups
from vicad_syn.experiment import check, digest, pinned_upstream, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "manifest",
        "initial",
        "bird",
        "holdout",
        "weight",
        "upstream",
        "output",
    ):
        parser.add_argument(
            "--" + name, type=lambda v: Path(v).resolve(), required=True
        )
    args = parser.parse_args()
    enable_offline()
    check(
        digest(args.manifest) == MANIFEST and not args.output.is_relative_to(REPO),
        "read-only local inputs",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = REPO / "results/lri_mechanism/frozen.json"
    config = read_json(config_path)
    base = read_json(REPO / "vicad_syn/configs/experiment.json")
    synthetic = read_json(REPO / "vicad_syn/refinement/protocol.json")
    manifest = read_json(args.manifest)
    available = torch.cuda.is_available()
    device = torch.device("cuda" if available else "cpu")
    if not available:
        torch.set_num_threads(4)
    start = perf_counter()
    with (
        pinned_upstream(args.upstream, base["upstream_revision"]),
        torch.inference_mode(),
    ):
        model = MultiLayerBackbone(args.weight, base, (8,)).to(device)
        for category, fold in read_json(REPO / config["split_path"])["folds"].items():
            path = args.output / category
            path.mkdir()
            root = (
                args.initial
                if category in ("Car", "Cube", "Doll", "Ring")
                else args.bird
                if category == "Bird"
                else args.holdout
            )
            ids = sorted(
                fold["development"],
                key=lambda identity: sha256(
                    f"{config['seed']}:{identity}".encode()
                ).digest(),
            )
            vi = {
                g.identity: g
                for g in groups(manifest["train"][category], category)
                if g.view == "000"
            }
            rows, arrays, sources = [], {}, {}
            for identity in ids[: config["rgb_max_per_category"]]:
                record = vi[identity]
                check(
                    all(
                        not row["image_anomaly"] and not row["object_anomaly"]
                        for row in record.records
                    ),
                    "not normal training data",
                )
                images = torch.stack(list(Images(root, record.paths)))
                sources.update({file: digest(root / file) for file in record.paths})
                seed = int.from_bytes(
                    sha256(
                        f"{config['seed']}:{category}:{identity}:000".encode()
                    ).digest()[:4],
                    "little",
                )
                clean = None
                for name in config["rgb_scenarios"]:
                    modified, lights, mask = perturb(images, name, seed, synthetic)
                    features = model(modified.to(device))[:, 0].cpu().numpy()
                    clean = features if name == "clean" else clean
                    key = f"case_{len(rows)}"
                    arrays[key] = features.astype(np.float16)
                    rows.append(
                        {
                            "key": key,
                            "scenario": name,
                            "object": identity,
                            "view": "000",
                            "seed": seed,
                            "lights": lights,
                            "roi": np.flatnonzero(patch_mask(mask).numpy()).tolist(),
                            "energy": float(np.square(features - clean).sum()),
                        }
                    )
            np.savez(path / "features.npz", **arrays)
            write_json(path / "cases.json", rows)
            write_json(
                path / "receipt.json",
                {
                    "source_images": sources,
                    "features_sha256": digest(path / "features.npz"),
                    "cases_sha256": digest(path / "cases.json"),
                },
            )
            print(category, "RGB ready", flush=True)
    write_json(
        args.output / "receipt.json",
        {
            "environment": str(device),
            "seconds": perf_counter() - start,
            "config_sha256": digest(config_path),
            "backbone_sha256": base["backbone_sha256"],
            "peak_cuda_bytes": torch.cuda.max_memory_allocated() if available else None,
        },
    )


if __name__ == "__main__":
    main()
