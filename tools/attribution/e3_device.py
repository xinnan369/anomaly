"""Read-only target runtime check. Does not open any historical test archive."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import shutil

from .e3_prepare import prepare, read, digest, run


def check(volume):
    result = prepare()
    free = shutil.disk_usage(volume).free
    runtime = read(run.ART / "e0-stable-v5/freeze-v5-source.json")["runtime"]
    errors = []
    if free < 30 * 2**30:
        errors.append("disk below 30 GiB")
    result.update(target_free_bytes=free, mismatches=errors,
                  scope="DEVICE_METADATA_ONLY", version={}, source_hashes={})
    for pkg in ("torch", "adeval", "numpy", "scipy"):
        try:
            value = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            value = None
        result["version"][pkg] = value
        if value != runtime[pkg]:
            errors.append(pkg)
    if result["version"]["torch"] is not None:
        import torch
        result["cuda_build"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if not result["cuda_available"] or torch.version.cuda != runtime["cuda"]:
            errors.append("CUDA")
        else:
            result["gpu"] = torch.cuda.get_device_name()
    if result["version"]["adeval"] and result.get("cuda_available"):
        for name, expected in runtime["sources"].items():
            value = digest(Path(importlib.import_module(name).__file__))
            result["source_hashes"][name] = value
            if value != expected:
                errors.append(name)
    result["device_check"] = "BLOCKED" if errors else "MATCH"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path, help="existing output volume, not an attempt")
    report = check(parser.parse_args().volume)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(int(bool(report["mismatches"])))
