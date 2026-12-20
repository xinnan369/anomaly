"""Portable environment metadata and fail-closed comparison (no experiment I/O)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

UNKNOWN, NA = "UNKNOWN", "NA"
PACKAGES = ("torch", "numpy", "scipy", "adeval")
DEVICES = ("cpu", "cuda")
HEX = re.compile(r"^[0-9a-f]{64}$")
HERE = Path(__file__).resolve().parent
POLICY = HERE / "compatibility-v1.json"
METRIC_BOUNDS = {
    "pixel_ap_unweighted": (0, 1), "pixel_ap_weighted": (0, 1),
    "region_integral_030": (0, 1), "region_integral_005": (0, 1),
    "normalized_prefix_index2": (0, 1), "nonfinite_rejected": (1, 1),
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def read_json(path):
    def reject(value):
        raise ValueError(f"invalid JSON numeric constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_pairs, parse_constant=reject)


def write_new(path, payload):
    # Construct the entire payload before opening an exclusive output.
    data = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)


def _cmd(args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.DEVNULL,
                                       timeout=8).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return NA


def _ram():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, AttributeError, ValueError):
        if platform.system() == "Windows":
            import ctypes
            kib = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
                return kib.value * 1024
        return UNKNOWN


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.split(":", 1)[0].strip() == "model name":
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or UNKNOWN


def _gpu(device):
    # No serial, UUID, hostname, PCI address or environment dump.
    found = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                  "--format=csv,noheader,nounits"])
    adapters = UNKNOWN
    if found:
        try:
            adapters = [{"name": n.strip(), "vram_bytes": int(m) * 2**20,
                         "driver": d.strip()} for n, m, d in csv.reader(found.splitlines())]
        except (ValueError, TypeError):
            adapters = UNKNOWN
    runtime = {"cuda_build": NA, "cuda_usable": NA, "active_name": NA, "capability": NA}
    if device.startswith("cuda"):
        runtime = {k: UNKNOWN for k in runtime}
        if _version("torch") == NA:
            runtime["cuda_usable"] = False
            runtime["cuda_build"] = NA
        else:
            try:
                import torch
                runtime["cuda_build"] = torch.version.cuda or NA
                runtime["cuda_usable"] = bool(torch.cuda.is_available())
                if runtime["cuda_usable"]:
                    which = torch.device(device)
                    runtime["active_name"] = torch.cuda.get_device_name(which)
                    runtime["capability"] = ".".join(map(str, torch.cuda.get_device_capability(which)))
            except (ImportError, OSError, RuntimeError, ValueError, AssertionError):
                runtime["cuda_usable"] = UNKNOWN
    return {"inventory": adapters, **runtime}


def _source(root, name):
    p = Path(name)
    if p.is_absolute() or p.as_posix() != name or ".." in p.parts or not p.parts:
        raise ValueError("binding must be a normalized repository-relative path")
    # Only tracked source/config, never arbitrary experiment output or asset paths.
    if p.suffix not in (".py", ".json", ".toml", ".yaml", ".yml", ".md"):
        raise ValueError("unsupported binding file type")
    if p.parts[0] not in ("tools", "instructions", "configs", "vicad_refinement", "vicad_syn"):
        raise ValueError("invalid source/config root")
    if _cmd(["git", "ls-files", "--error-unmatch", "--", name], root) != name:
        raise ValueError(f"binding is not tracked: {name}")
    full = root / p
    if full.resolve() != full or not full.is_file():
        raise ValueError(f"invalid source/config path: {name}")
    return file_digest(full)


def capture(root, volume, executor, kind, device, dtype, seed, determinism, policy):
    root = Path(root).resolve()
    status = _cmd(["git", "status", "--porcelain=v1", "--untracked-files=normal"], root)
    head = _cmd(["git", "rev-parse", "--verify", "HEAD"], root) or UNKNOWN
    try:
        disk = shutil.disk_usage(volume)
        disk_data = {"total_bytes": disk.total, "free_bytes": disk.free}
    except OSError:
        disk_data = {"total_bytes": UNKNOWN, "free_bytes": UNKNOWN}
    allocation = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else
                  os.cpu_count() or UNKNOWN)
    profile = {
        "schema_version": 1, "executor": executor, "environment_type": kind,
        "policy_sha256": digest(policy),
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"sha": head, "dirty": UNKNOWN if status is None else bool(status)},
        "platform": {"os": platform.system() or UNKNOWN, "kernel": platform.release() or UNKNOWN,
                     "architecture": platform.machine() or UNKNOWN},
        "packages": {"python": platform.python_version(), **{p: _version(p) for p in PACKAGES}},
        "resources": {"cpu_model": _cpu_model(), "logical_cpus": allocation,
                      "host_ram_bytes": _ram(), "disk": disk_data},
        "gpu": _gpu(device),
        "execution": {"device": device, "dtype": dtype, "seed": seed, "determinism": determinism},
        "bindings": {name: _source(root, name) for name in sorted(set(policy["bindings"]))},
    }
    validate(profile)
    return profile


def _check(obj, shape, path="$"):
    """Enforce the portable schema subset used by this project with no dependency."""
    if "anyOf" in shape:
        for option in shape["anyOf"]:
            try:
                _check(obj, option, path)
                return
            except ValueError:
                pass
        raise ValueError(f"{path}: no allowed variant")
    if "enum" in shape and not any(type(obj) is type(v) and obj == v for v in shape["enum"]):
        raise ValueError(f"{path}: invalid value")
    t = shape.get("type")
    types = {"boolean": bool, "object": dict, "array": list, "integer": int, "string": str}
    if t and type(obj) is not types[t]:
        raise ValueError(f"{path}: expected {t}")
    if t == "object":
        props = shape.get("properties", {})
        if set(shape.get("required", ())) - obj.keys():
            raise ValueError(f"{path}: missing required fields")
        if len(obj) < shape.get("minProperties", 0):
            raise ValueError(f"{path}: missing bindings")
        for k, v in obj.items():
            sub = props.get(k, shape.get("additionalProperties", True))
            if sub is False:
                raise ValueError(f"{path}: unexpected field {k}")
            if isinstance(sub, dict):
                _check(v, sub, path + "." + k)
    if t == "array":
        if len(obj) < shape.get("minItems", 0):
            raise ValueError(f"{path}: empty array")
        for i, v in enumerate(obj):
            _check(v, shape["items"], f"{path}[{i}]")
    if t == "string" and (len(obj) < shape.get("minLength", 0) or
                          ("pattern" in shape and not re.fullmatch(shape["pattern"], obj))):
        raise ValueError(f"{path}: invalid string")
    if t == "integer" and obj < shape.get("minimum", obj):
        raise ValueError(f"{path}: below minimum")


def validate(profile):
    _check(profile, read_json(HERE / "environment.schema.json"))
    stamp = datetime.fromisoformat(profile["captured_at"].replace("Z", "+00:00"))
    if stamp.utcoffset() != timezone.utc.utcoffset(stamp):
        raise ValueError("timestamp must be UTC")
    disk = profile["resources"]["disk"]
    if all(type(x) is int for x in disk.values()) and disk["free_bytes"] > disk["total_bytes"]:
        raise ValueError("impossible disk capacity")
    gpu = profile["gpu"]
    if profile["execution"]["device"] == "cpu":
        if any(gpu[k] != NA for k in ("cuda_build", "cuda_usable", "active_name", "capability")):
            raise ValueError("CPU profile with CUDA execution metadata")
    elif gpu["cuda_usable"] is True and any(gpu[k] in (NA, UNKNOWN) for k in
                                            ("cuda_build", "active_name", "capability")):
        raise ValueError("usable CUDA lacks active runtime metadata")
    for name in profile["bindings"]:
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or p.as_posix() != name or "\\" in name:
            raise ValueError("nonportable binding name")
    return profile


def _numeric(v):
    return type(v) in (int, float) and math.isfinite(v)


def _known(v):
    return v not in (NA, UNKNOWN)


def _walk(obj, name):
    for key in name.split("."):
        obj = obj[key]
    return obj


def _check_policy(policy):
    if set(policy) != {"version", "scope", "bindings", "required_packages", "direct_fields",
                       "conditional_fields", "tolerance", "seed", "required_by_device"}:
        raise ValueError("invalid compatibility profile keys")
    if policy["version"] != 1 or not policy["scope"]:
        raise ValueError("unsupported compatibility policy")
    if not policy["bindings"] or len(set(policy["bindings"])) != len(policy["bindings"]):
        raise ValueError("invalid frozen bindings")
    if not set(policy["required_packages"]) <= {"python", *PACKAGES}:
        raise ValueError("unknown package name")
    if set(policy["required_by_device"]) != set(DEVICES):
        raise ValueError("missing per-device packages")
    if any(not set(pkgs) <= set(PACKAGES) for pkgs in policy["required_by_device"].values()):
        raise ValueError("invalid per-device packages")
    if not set(policy["tolerance"]) <= METRIC_BOUNDS.keys() or not policy["tolerance"]:
        raise ValueError("invalid bounded metrics")
    if not {"execution.device", "execution.dtype", "execution.determinism", "execution.seed",
            "platform.os", "platform.architecture", "platform.kernel", "resources.cpu_model",
            "gpu.cuda_build", "gpu.capability", "gpu.active_name",
            "packages.python", "packages.numpy", "packages.scipy",
            "packages.torch", "packages.adeval", "gpu.driver_versions"} <= set(policy["direct_fields"]):
        raise ValueError("cannot omit critical fields")
    if not set(policy["conditional_fields"]) <= set(policy["direct_fields"]):
        raise ValueError("invalid conditional fields")
    for pair in policy["tolerance"].values():
        if set(pair) != {"atol", "rtol"} or any(not _numeric(x) or x < 0 for x in pair.values()):
            raise ValueError("invalid tolerance")
    return policy


def load_policy(path=POLICY):
    return _check_policy(read_json(path))


def _field(profile, key):
    if key == "gpu.driver_versions":
        if profile["execution"]["device"] == "cpu":
            return NA
        inventory = profile["gpu"]["inventory"]
        if not isinstance(inventory, list):
            return UNKNOWN
        versions = sorted({g["driver"] for g in inventory
                           if g["name"] == profile["gpu"]["active_name"]})
        return versions or UNKNOWN
    return _walk(profile, key)


def _validate_receipt(d, profile, policy):
    expected = {"schema_version", "profile_sha256", "policy_sha256", "fixture_sha256",
                "output_sha256", "case", "device", "dtype", "seed", "status", "metrics"}
    if set(d) != expected or d["schema_version"] != 1:
        return False
    if (d["profile_sha256"] != digest(profile) or d["policy_sha256"] != digest(policy)
            or d["status"] != "PASS" or d["case"] != "t019-fixed-v1"
            or not isinstance(d["fixture_sha256"], str) or not HEX.fullmatch(d["fixture_sha256"])
            or d["output_sha256"] != digest(d["metrics"])):
        return False
    ex = profile["execution"]
    if any(d[k] != ex[k] for k in ("seed", "device", "dtype")) or d["seed"] != policy["seed"]:
        return False
    if (not isinstance(d["metrics"], dict) or d["metrics"].keys() != policy["tolerance"].keys()):
        return False
    from .score_compat import FIXTURE, matches_golden
    return (d["fixture_sha256"] == digest(FIXTURE) and
            matches_golden(d["metrics"], policy))


def classify(a, b, policy, receipts=None):
    """Return evidence grade only. This cannot create or release any experiment."""
    validate(a)
    validate(b)
    _check_policy(policy)
    base = {"grade": "SEPARATE", "scope": policy["scope"], "reasons": [],
            "retain_environment_strata": True, "release_authorized": False}
    fail = base["reasons"].append
    for profile in (a, b):
        label = profile["executor"] + "/" + profile["environment_type"]
        if profile["git"]["dirty"] is not False or not _known(profile["git"]["sha"]):
            fail(f"{label}: unknown or dirty Git source")
        if profile["policy_sha256"] != digest(policy):
            fail(f"{label}: wrong frozen comparison policy")
        if set(policy["bindings"]) != profile["bindings"].keys():
            fail(f"{label}: wrong source/config binding set")
        ex = profile["execution"]
        kind = ex["device"].partition(":")[0]
        needs = set(policy["required_packages"]) | set(policy["required_by_device"][kind])
        if any(not _known(profile["packages"][p]) for p in needs):
            fail(f"{label}: required runtime dependencies not verified")
        if (not _known(ex["seed"]) or not _known(ex["determinism"]) or
                not _known(ex["dtype"])):
            fail(f"{label}: missing seed/determinism/dtype")
        if kind == "cuda" and profile["gpu"]["cuda_usable"] is not True:
            fail(f"{label}: actual CUDA unavailable")
    if a["git"]["sha"] != b["git"]["sha"] or a["bindings"] != b["bindings"]:
        fail("different code commit or critical binding")
    if any(UNKNOWN in (_field(a, k), _field(b, k)) for k in policy["direct_fields"]):
        fail("unknown critical runtime field")
    delta = sorted(k for k in policy["direct_fields"] if _field(a, k) != _field(b, k))
    if forbidden := sorted(set(delta) - set(policy["conditional_fields"])):
        fail("non-bridgeable difference: " + ", ".join(forbidden))
    if base["reasons"]:
        return base
    if not delta:
        if receipts is not None:
            if not isinstance(receipts, (list, tuple)) or len(receipts) != 2:
                fail("invalid receipt pair")
            elif any(d is not None and (not isinstance(d, dict) or not _validate_receipt(d, e, policy))
                     for d, e in zip(receipts, (a, b))):
                fail("a supplied compatibility receipt is failing or invalid")
        if base["reasons"]:
            return base
        return {**base, "grade": "DIRECT", "retain_environment_strata": False}
    if (not isinstance(receipts, (list, tuple)) or len(receipts) != 2
            or not all(isinstance(d, dict) and _validate_receipt(d, e, policy)
                       for d, e in zip(receipts, (a, b)))
            or receipts[0]["fixture_sha256"] != receipts[1]["fixture_sha256"]):
        fail("environment-bound frozen parity evidence missing or invalid")
        return base
    for metric, tol in policy["tolerance"].items():
        x, y = (item["metrics"][metric] for item in receipts)
        if abs(x - y) > max(tol["atol"], tol["rtol"] * max(abs(x), abs(y))):
            fail("out of frozen tolerance: " + metric)
    if base["reasons"]:
        return base
    return {**base, "grade": "CONDITIONAL", "reasons": delta,
            "allowed_metrics": sorted(policy["tolerance"])}


def manifest(attempt_id, stage, environment, policy):
    """Embed a validated environment in a new attempt; does not launch/create it."""
    validate(environment)
    _check_policy(policy)
    if environment["policy_sha256"] != digest(policy):
        raise ValueError("environment does not bind frozen policy")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", attempt_id):
        raise ValueError("invalid attempt identifier")
    if stage not in ("synthetic", "fit", "calibration", "development", "e3"):
        raise ValueError("invalid stage")
    return {"manifest_version": 1, "attempt_id": attempt_id, "stage": stage,
            "environment_sha256": digest(environment), "environment": environment,
            "comparison_policy_sha256": digest(policy), "release_authorized": False}


def audit_chain(candidates, policy, receipts=None):
    """Pre-E3 metadata review of fit/calibration/dev/new planned environment only."""
    stages = ("fit", "calibration", "development", "e3")
    if not isinstance(candidates, dict) or candidates.keys() != set(stages):
        raise ValueError("fit, calibration, development and proposed e3 manifests required")
    ids = set()
    for stage in stages:
        m = candidates[stage]
        rebuilt = manifest(m["attempt_id"], stage, m["environment"], policy)
        if m != rebuilt or m["attempt_id"] in ids:
            raise ValueError(f"{stage}: invalid seal, metadata, or duplicate attempt")
        ids.add(m["attempt_id"])
    receipts = receipts or {}
    pairs = {}
    for i, left in enumerate(stages):
        for right in stages[i + 1:]:
            ev = [receipts.get(left), receipts.get(right)]
            pairs[f"{left}:{right}"] = classify(candidates[left]["environment"],
                                                candidates[right]["environment"], policy, ev)
    grades = {value["grade"] for value in pairs.values()}
    grade = "SEPARATE" if "SEPARATE" in grades else "CONDITIONAL" if "CONDITIONAL" in grades else "DIRECT"
    return {"grade": grade, "pairs": pairs, "scope": policy["scope"], "release_authorized": False,
            "next": "manual protocol and owner authorization review; no data inspected"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--root", default=".")
    c.add_argument("--volume", default=".")
    c.add_argument("--executor", choices=("Dot", "Codex", "other"), required=True)
    c.add_argument("--kind", choices=("cloud", "local", "other"), required=True)
    c.add_argument("--device", choices=("cpu", "cuda"), required=True)
    c.add_argument("--dtype", choices=("float32", "float64", "float16", "bfloat16", UNKNOWN), required=True)
    c.add_argument("--seed", required=True, help="nonnegative integer, NA, or UNKNOWN")
    c.add_argument("--determinism", choices=("on", "off", UNKNOWN), required=True)
    c.add_argument("--output", required=True)
    v = sub.add_parser("validate")
    v.add_argument("profile")
    x = sub.add_parser("compare")
    x.add_argument("left")
    x.add_argument("right")
    x.add_argument("--receipt", nargs=2)
    m = sub.add_parser("manifest")
    m.add_argument("profile")
    m.add_argument("attempt_id")
    m.add_argument("stage")
    m.add_argument("--output", required=True)
    a = sub.add_parser("pre-e3")
    a.add_argument("manifest_index")
    a.add_argument("--receipt-index")
    for command in (c, x, m, a):
        command.add_argument("--policy", type=Path, default=POLICY)
    args = p.parse_args()
    try:
        policy = load_policy(args.policy) if hasattr(args, "policy") else None
        if args.command == "capture":
            seed = args.seed if args.seed in (NA, UNKNOWN) else int(args.seed)
            write_new(args.output, capture(args.root, args.volume, args.executor, args.kind,
                                           args.device, args.dtype, seed, args.determinism,
                                           policy))
        elif args.command == "validate":
            validate(read_json(args.profile))
        elif args.command == "manifest":
            write_new(args.output, manifest(args.attempt_id, args.stage, read_json(args.profile), policy))
        elif args.command == "compare":
            receipts = None if not args.receipt else [read_json(path) for path in args.receipt]
            result = classify(read_json(args.left), read_json(args.right), policy, receipts)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1 if result["grade"] == "SEPARATE" else 0
        else:
            paths = read_json(args.manifest_index)
            manifests = {stage: read_json(path) for stage, path in paths.items()}
            receipts = ({stage: read_json(path) for stage, path in
                         read_json(args.receipt_index).items()} if args.receipt_index else {})
            result = audit_chain(manifests, policy, receipts)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1 if result["grade"] == "SEPARATE" else 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.exit(2, f"environment audit: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
