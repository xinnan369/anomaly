#!/usr/bin/env python3
"""TASK-022 offline normal-header audit; never extracts members or initializes CUDA.

Read-only, aggregate output. Unrelated TAR bodies are seek-skipped during header
inspection. With --rehash, pass separately through each whole file as opaque bytes.
Matching a mirror/repeat acquisition fingerprint is not proof of publisher approval.
Requires Python >=3.9 and existing NumPy; no network access or automatic installs.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def archive_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def octal(raw):
    return int(raw.strip(b"\0 ") or b"0", 8)


def normal_headers(path, cls):
    roles = {"train": {}, "val": {}}
    pattern = re.compile(rb"^(?:\./)?Eyecandies/" + re.escape(cls.encode("ascii"))
                         + rb"/(train|val)/data/([0-9]+)_image_([0-5])\.png$")
    size = path.stat().st_size
    need(path.is_file() and not path.is_symlink() and size % 512 == 0, "bad TAR")
    with path.open("rb", buffering=0) as f:
        while True:
            start = f.tell()
            h = f.read(512)
            need(len(h) == 512, "truncated TAR")
            if h == bytes(512):
                need(f.read(512) == bytes(512), "invalid end marker")
                break
            need(octal(h[148:156]) == sum(h[:148]) + 256 + sum(h[156:]), "header checksum")
            kind, count = h[156:157], octal(h[124:136])
            # Unsupported overrides / sparse layouts are refused, never resolved by extraction.
            need(kind not in (b"x", b"g", b"K", b"L", b"S", b"X"), "unsupported TAR extension")
            name = h[:100].split(b"\0", 1)[0]
            prefix = h[345:500].split(b"\0", 1)[0] if h[257:263] == b"ustar\0" else b""
            if prefix:
                name = prefix + b"/" + name
            m = pattern.fullmatch(name)
            if m:
                need(kind in (b"0", b"\0") and count > 0, "bad RGB header")
                role, sid, lamp = m[1].decode("ascii"), m[2].decode("ascii"), int(m[3])
                item = roles[role].setdefault(int(sid), [sid, {}])
                need(item[0] == sid and lamp not in item[1], "duplicate or aliased normal ID")
                item[1][lamp] = count
            following = start + 512 + ((count + 511) // 512) * 512
            need(following <= size, "truncated TAR member")
            f.seek(following)
    for role, n in (("train", 1000), ("val", 100)):
        need(len(roles[role]) == n and all(set(v[1]) == set(range(6)) for v in roles[role].values()),
             "missing identities or illuminations")
    return roles


def run(root, receipt, rehash):
    spec = json.loads(receipt.read_text(encoding="utf-8"))
    names = [r["category"] for r in spec["archives"]]
    need(names == sorted(set(names)) and len(names) == 10, "invalid class list")
    need(set(names) == {p.stem for p in root.glob("*.tar")}, "wrong TAR set")
    totals = dict(train=0, val=0, reference=0, calibration=0, development=0)
    all_bytes = selected_bytes = 0
    inventory, membership = {}, {}
    for j, entry in enumerate(spec["archives"]):
        c = entry["category"]
        need(bool(re.fullmatch("[A-Za-z]+", c)), "invalid class name")
        path = root / (c + ".tar")
        before = path.stat()
        need(path.is_file() and not path.is_symlink() and before.st_size == entry["bytes"], "archive size")
        if rehash:
            need(archive_hash(path) == entry["sha256"], "archive digest")
        roles = normal_headers(path, c)
        rows = {k: [[i, v[0], [v[1][l] for l in range(6)]] for i, v in sorted(z.items())]
                for k, z in roles.items()}
        inventory[c] = stable(rows)
        all_bytes += sum(sum(v[1].values()) for z in roles.values() for v in z.values())
        chosen = []
        for stream, role in enumerate(("train", "val")):
            keys = sorted(roles[role])
            totals[role] += len(keys)
            direct = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                420220, spawn_key=(j, stream))))
            order = [keys[i] for i in direct.permutation(len(keys))]
            s = np.random.SeedSequence(420220).spawn(10)[j].spawn(2)[stream]
            independent = np.random.Generator(np.random.PCG64(s)).permutation(keys).tolist()
            need(order == independent, "RNG cross-check mismatch")
            chosen.append(order)
        picks = (("reference", "train", chosen[0][:18]), ("calibration", "val", chosen[1][:50]),
                 ("development", "val", chosen[1][50:]))
        need(not set(picks[1][2]).intersection(picks[2][2]), "val overlap")
        membership[c] = {}
        for label, role, ids in picks:
            membership[c][f"{label}_{role}_ids"] = [roles[role][i][0] for i in ids]
            totals[label] += len(ids)
            selected_bytes += sum(sum(roles[role][i][1].values()) for i in ids)
        after = path.stat()
        need((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "changed TAR")
    facts = spec["normal_header_inventory"]
    picks = spec["provisional_roles"]
    need(totals == {"train": facts["train_specimens"], "val": facts["validation_specimens"],
                    **{k: picks[k] for k in ("reference", "calibration", "development")}}, "counts")
    need(all_bytes == facts["total_normal_rgb_bytes"] and selected_bytes == picks["rgb_bytes"], "byte counts")
    need(stable(inventory) == facts["normalized_header_inventory_sha256"], "header fingerprint")
    need(stable(membership) == picks["membership_sha256"], "membership fingerprint")
    return dict(status="PASS_CPU_HEADER_AUDIT_ONLY", counts=totals, normal_rgb_bytes=all_bytes,
                selected_rgb_bytes=selected_bytes, whole_archive_sha256_recomputed=bool(rehash),
                member_contents_opened=0, cuda_initialized=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives", required=True, type=Path, help="existing directory of ten TARs")
    ap.add_argument("--receipt", type=Path, default=Path(__file__).with_name("summary.json"))
    ap.add_argument("--rehash", action="store_true", help="also verify aggregates against opaque whole-TAR hashes")
    a = ap.parse_args()
    print(json.dumps(run(a.archives, a.receipt, a.rehash), indent=2))
