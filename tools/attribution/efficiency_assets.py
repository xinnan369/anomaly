"""TASK-021 read-only binding for the two authorized normal roles.

No legacy stage runner, split fallback, path discovery, or network access.
Public provenance is read from immutable parent blobs, not the working tree.
"""
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

PARENT = "b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
MANIFEST_SHA = "7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43"
CLASSES = tuple("Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split())
VIEWS = tuple(f"{i:03d}" for i in range(0, 360, 30))
LAMPS = tuple(f"{i:02d}" for i in range(1, 11))
ATTEMPTS = {"fit": "fit3", "development": "development4"}
H = "results/multi_illumination_residual"
FA = "results/fixed_area_localization"
R = "results/resolution_information"
N = "results/complementary_phases/normal-v1"
SPLITS = "results/mechanism_audit/frozen-splits.json"
FP64_SHA = re.compile(r"[0-9a-f]{64}")
METHODS = ("A", "B", "P", "C20", "B40")


def require(condition, message):
    if not condition:
        raise ValueError("BLOCKED_ASSET " + message)


def file_sha(path):
    h = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_path(base, name):
    """Only existing paths contained in the chosen asset root."""
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and not any(
        "\\" in s or ":" in s for s in p.parts), "unsafe asset path")
    base = base.resolve(strict=True)
    out = base.joinpath(*p.parts).resolve(strict=True)
    require(out.is_relative_to(base), "asset path escapes authorized root")
    return out


def _category(c):
    require(c in CLASSES, "unknown category")


def _role(role):
    require(role in ATTEMPTS, "role is not authorized")


def _count(role, c):
    _role(role)
    _category(c)
    return 18 if role == "fit" else (5 if c == "Dice" else 6)


def sha_ids(items):
    return sha256("\n".join(items).encode("utf-8")).hexdigest()


class Assets:
    def __init__(self, repo, data_root, upstream_root):
        self.repo = Path(repo).resolve(strict=True)
        self.data_root = Path(data_root)
        # Historical root is task-002-stage2/inputs, containing upstream and weights.
        self.upstream_root = Path(upstream_root)

    @lru_cache(maxsize=128)
    def _blob(self, name):
        p = subprocess.run(
            ["git", "-C", str(self.repo), "show", f"{PARENT}:{name}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        require(p.returncode == 0, "frozen parent blob unavailable: " + name)
        return p.stdout

    def _json(self, name):
        return json.loads(self._blob(name))

    def _csv(self, name):
        return tuple(csv.DictReader(io.StringIO(self._blob(name).decode("utf-8-sig"))))

    @lru_cache(maxsize=20)
    def _ids(self, role, c):
        n = _count(role, c)
        source = self._json(SPLITS)["folds"][c]
        ref, dev = tuple(source["fit"]), tuple(source["development"])
        require(len(set(ref + dev)) == len(ref) + len(dev)
                and all(FP64_SHA.fullmatch(x) for x in ref + dev), "normal fold leakage")
        ids = ref if role == "fit" else dev
        f = [r for r in self._csv(f"{H}/{role}-binding.csv") if r["category"] == c]
        require(len(ids) == n and len(f) == 12 and
                [(int(r["view"]), int(r["n"]), r["ids"]) for r in f]
                == [(j, n, sha_ids(ids)) for j in range(12)], "normal cohort order")
        return ids

    def rgb_root(self, c):
        _category(c)
        folder = ("task-002-stage2" if c in ("Car", "Cube", "Doll", "Ring")
                  else "task-004-bird" if c == "Bird" else "task-004-holdout")
        return safe_path(self.data_root, folder)

    @lru_cache(maxsize=1)
    def _manifest(self):
        p = safe_path(self.data_root, "task-002-stage2/jsons/meta_unsupervised.json")
        raw = p.read_bytes()
        require(sha256(raw).hexdigest() == MANIFEST_SHA, "release manifest digest")
        # This bound mixed index is metadata only. No access to its test subtree.
        return json.loads(raw)["train"]

    @lru_cache(maxsize=10)
    def _normal(self, c):
        _category(c)
        ref, dev = self._ids("fit", c), self._ids("development", c)
        allowed = set(ref + dev)
        need = {i: {} for i in allowed}
        for row in self._manifest()[c]:
            p = PurePosixPath(row["img_path"])
            ident = sha256(p.parent.as_posix().encode()).hexdigest()
            if ident not in allowed:
                continue
            j, l = row["view"], row["illumination"]
            require(p.parts[:2] == (c, "Good") and len(p.parts) == 4
                    and not row["object_anomaly"] and p.parent.name == row["object_name"]
                    and j in VIEWS and l in LAMPS and p.name == f"A{j}_I{l}.png"
                    and (j, l) not in need[ident], "normal view/lamp manifest")
            need[ident][j, l] = p.as_posix()
        order = tuple((j, l) for j in VIEWS for l in LAMPS)
        require(all(set(v) == set(order) for v in need.values()), "incomplete normal identity")
        wanted = {k for v in need.values() for k in v.values()}
        require(len(wanted) == len(allowed) * 120, "shared RGB identity")
        inv_doc = self._json(f"{R}/inventory.json")["files"][c]
        inv = safe_path(self.data_root, f"task-012b/inventory2/{c}.jsonl")
        raw = inv.read_bytes()
        require(len(raw) == inv_doc["size"] and sha256(raw).hexdigest() == inv_doc["sha256"]
                and inv_doc["dimensions"] == [[1024, 1024]], "RGB inventory seal")
        meta = {}
        for line in raw.splitlines():
            rec = json.loads(line)
            if rec[0] not in wanted:
                continue
            require(len(rec) == 5 and rec[0] not in meta and
                    type(rec[1]) is int and rec[1] > 0 and FP64_SHA.fullmatch(rec[2])
                    and rec[3:] == [1024, 1024], "normal RGB inventory record")
            meta[rec[0]] = tuple(rec)
        require(set(meta) == wanted, "missing normal RGB inventory row")
        return {ident: tuple(meta[need[ident][key]] for key in order) for ident in allowed}

    def rows(self, role, c):
        ids = self._ids(role, c)  # rejects unapproved role before reading any raw asset index
        normal = self._normal(c)
        return tuple(normal[i] for i in ids)

    @lru_cache(maxsize=1)
    def model_binding(self):
        cfg = self._json(f"{R}/frozen.json")
        upstream = safe_path(self.upstream_root, "upstream")
        proc = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        require(proc.returncode == 0 and proc.stdout.decode().strip() == cfg["upstream"],
                "upstream revision differs")
        for p, h in cfg["source"].items():
            require(file_sha(safe_path(upstream, p)) == h, "upstream source digest differs")
        w = safe_path(self.upstream_root, "weights/" + cfg["backbone"])
        require(file_sha(w) == cfg["backbone_sha256"], "backbone digest differs")
        return upstream, w, cfg

    @lru_cache(maxsize=10)
    def _design(self, c):
        _category(c)
        return self._json(f"{H}/{c}-design.json")

    def gammas(self, c, j):
        from math import isfinite
        require(type(j) is int and 0 <= j < 12, "view index out of range")
        out = tuple(float(z["gamma"]) for z in self._design(c)[j]["bank"][:4])
        require(len(out) == 4 and all(isfinite(x) and x > 0 for x in out),
                "phase gamma missing")
        return out

    @lru_cache(maxsize=120)
    def selections(self, c, j):
        from collections import Counter
        _category(c)
        require(type(j) is int and 0 <= j < 12, "view index out of range")
        a = tuple((l, 0) for l in range(10))
        assignment = [r for r in self._csv(f"{H}/assignments.csv")
                      if r["category"] == c and int(r["view_index"]) == j and r["method"] == "M234"]
        require([r["phase"] for r in assignment] == list("hvd"), "013 assignment phases")
        groups = [tuple(int(l) - 1 for l in r["lamps"].split()) for r in assignment]
        require(tuple(map(len, groups)) == (3, 3, 4) and
                tuple(l for g in groups for l in g) == tuple(self._design(c)[j]["design"]["random"])
                and sorted(l for g in groups for l in g) == list(range(10)), "013 frozen random assignment")
        b = a + tuple((l, p) for p, g in enumerate(groups, 1) for l in g)
        frozen = self._json(f"{N}/fit/slices.json")[c][str(j)]["C20"]
        phase = "OHVD"
        require(all(p in phase and len(p) == 1 and type(l) is int and 1 <= l <= 10
                    for l, p in frozen), "019 invalid slice")
        c20 = tuple((l - 1, phase.index(p)) for l, p in frozen)
        require(len(c20) == len(set(c20)) == 20 and tuple(sorted(c20)) == c20
                and Counter(p for l, p in c20) == dict.fromkeys(range(4), 5)
                and all({p for ll, p in c20 if ll == l} in ({0, 3}, {1, 2})
                        for l in range(10)), "019 frozen C20 budget")
        f40 = tuple((l, p) for p in range(4) for l in range(10))
        return dict(A=a, B=b, P=b, C20=c20, B40=f40)

    @lru_cache(maxsize=2)
    def _archive_index(self, role):
        _role(role)
        stage = self._json(f"{H}/{role}-seal.json")
        fa = self._json(f"{FA}/{role}-seal.json")
        require(stage["stage"] == role and fa["stage"] == role
                and stage["attempt"] == ATTEMPTS[role]
                and stage["status"] == fa["status"] == "PASS", "historical role seal")
        prior_rows = self._csv(f"{FA}/{role}-inputs.csv")
        prior = {PurePosixPath(r["path"]).name: r for r in prior_rows}
        require(len(prior) == len(prior_rows), "ambiguous prior archive inputs")
        return stage["external"], prior

    def _archive_path(self, role, c, name):
        _count(role, c)
        allowed = {f"{c}-native.npz", *(f"{c}-{j}-lights.npz" for j in range(12))}
        require(name in allowed, "unapproved archive payload")
        seals, earlier = self._archive_index(role)
        expected, prior = seals[name], earlier[name]
        require(PurePosixPath(prior["path"]).parent.name == ATTEMPTS[role]
                and int(prior["bytes"]) == expected["bytes"]
                and earlier[name]["sha256"] == expected["sha256"], "normal shares disagree")
        p = safe_path(self.data_root, f"task-013/{ATTEMPTS[role]}/{name}")
        require(p.stat().st_size == expected["bytes"] and file_sha(p) == expected["sha256"],
                "normal archive file digest")
        return p

    def archive_first(self, role, c):
        import numpy as np
        n = _count(role, c)
        with np.load(self._archive_path(role, c, f"{c}-native.npz"), allow_pickle=False) as f:
            require("M0" in f.files and "M2" in f.files, "native archive keys")
            a, b = f["M0"], f["M2"]
        require(a.shape == (n, 12, 1024) and b.shape == (n, 12, 3969)
                and a.dtype == b.dtype == np.float32 and np.isfinite(a[0]).all()
                and np.isfinite(b[0]).all(), "native first-object shape or dtype")
        views = []
        for j in range(12):
            with np.load(self._archive_path(role, c, f"{c}-{j}-lights.npz"), allow_pickle=False) as f:
                require(f.files == list("01234"), "phase archive keys")
                arrays = tuple(f[str(s)] for s in range(4))
            hw = ((32, 32), (32, 31), (31, 32), (31, 31))
            require(all(z.shape == (n, 10, *q) and z.dtype == np.float32 and
                        np.isfinite(z[0]).all() for z, q in zip(arrays, hw)), "lamp archive layout")
            views.append(tuple(z[0].copy() for z in arrays))
        return a[0].copy().reshape(12, 32, 32), b[0].copy().reshape(12, 63, 63), tuple(views)
