"""TASK-019 E3 preparation. No private root, target loader or attempt creator."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import platform
import importlib.util

import numpy as np

from . import phase_run as run, phase_stats as stats
from .phase_evaluation import METHODS

BASE = "15b77e3a0da0b5a30eec709ed30aa4f74a0e1d07"
ENV = "fd34f5acd9757acd5cf91d8ac8a3316cfc2129ed"
NORMAL = run.ART / "normal-v1"
CHAIN = ["059c2ebc73d8b331e98b311c71ce1a210c4ac55e",
         "0374d09654f73d2872afce1188ab69456bceab6a",
         "0d8d1bf515cdcb5253a83b15c7477101106684a7",
         "3ea7538da28fcdeecec63043afa411105f0f0324"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1048576), b""):
        h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_normal():
    cfg = NORMAL / "freeze.json"
    bindings = read(cfg)["files"]
    for name, expected in bindings.items():
        require(digest(Path(name)) == expected, name)
    previous = None
    count = 0
    for parent, stage in zip(CHAIN, ("bridge", "fit", "calibration", "development"), strict=True):
        path = NORMAL / stage / "seal.json"
        seal = read(path)
        require(seal["producer"] == CHAIN[0] and seal["parent"] == parent and
                seal["config"] == digest(cfg) and seal["previous"] == previous and
                seal["stage"] == stage and seal["issue"] == 7887891872 and
                seal["E3"] == "NOT_RUN" and seal["e3_authorized"] is False and
                seal["release_authorized"] is False and seal["synthetic"] is (stage == "bridge")
                and seal["exit"] == 0 and seal["verdict"] == "PASS", stage)
        require(seal["outputs"] == {p.name: digest(p) for p in path.parent.iterdir()
                                    if p != path}, stage + " output digest mismatch")
        count += len(seal["outputs"])
        previous = digest(path)
    require(read(NORMAL / "development/risk.json")["development"] == "PASS", "risk")
    require(len(bindings) == 59 and count == 38, "incomplete evidence")
    return dict(files=len(bindings), outputs=count, development_seal=previous)


def verify_cuts():
    from .phase_math import selections
    slices = read(NORMAL / "fit/slices.json")
    thresholds = read(NORMAL / "calibration/thresholds.json")
    for i, c in enumerate(run.CLASSES):
        design = read(NORMAL / "fit" / (c + ".json"))
        require(set(thresholds[c]) == {*METHODS, "Bcal"} and
                all(np.isfinite(t) for t in thresholds[c].values()), "thresholds")
        for j in range(12):
            groups = design[str(j)]
            keys = selections(*(groups[k] for k in "CHV"), i, j)
            require(json.loads(json.dumps(keys)) == slices[c][str(j)], "slice drift")
            lamps, phases = zip(*keys["C20"])
            require(len(set(keys["C20"])) == len(lamps) == 20 and
                    all(lamps.count(k) == 2 for k in range(1, 11)) and
                    all(phases.count(k) == 5 for k in "OHVD"), "C20 budget")
    return 12 * len(run.CLASSES)


def error_rows(category, blocks, n):
    """Convert view-major diagnostics to the object-major order of test_summarize."""
    fields = ("E_C", "E_R", "E_H", "E_V", "M_C", "M_B")
    require([b["view"] for b in blocks] == list(range(12)), "view order")
    for b in blocks:
        require(all(np.shape(b[k]) == (n,) and np.isfinite(b[k]).all()
                    and np.min(b[k]) >= 0 for k in fields), "mechanism inputs")
    return [dict(category=category, index=i, view=b["view"],
                 **{k: float(v[i]) for k, v in b.items() if k != "view"})
            for i in range(n) for b in blocks]


def paired_weights(labels, archived):
    """Input labels are ordered by frozen class and then object. Identity excluded in archive."""
    require(len(labels) == len(archived) == 10, "classes")
    all_weights = stats.bootstrap_views(list(map(len, labels)), labels=labels, seed=420123)
    for w, expected in zip(all_weights, archived, strict=True):
        require(np.array_equal(w[1:], expected), "historical weights")
    # evaluate_class prepends the identity itself. Summary needs all 10,001 rows.
    return all_weights


def identity_digest(ids):
    require(ids and len(ids) == len(set(ids)) and
            all(isinstance(v, str) and v and "\n" not in v for v in ids), "identity order")
    return sha256("\n".join(ids).encode()).hexdigest()


def seal_predictions(folder, category, maps, n, order_hash, inputs):
    """Caller supplies the historical order digest, not labels. Commit returned seal hash externally."""
    require(category in run.CLASSES and set(maps) == set(METHODS), "category or methods")
    require(n > 0 and len(order_hash) == 64 and set(inputs) == set(METHODS), "bindings")
    require(folder.is_absolute() and folder.resolve() == folder, "noncanonical path")
    folder.mkdir(exist_ok=False)
    files = {}
    for method in METHODS:
        x = maps[method]
        require(x.shape == (n, 12, 224, 224) and x.dtype == np.float32 and
                all(np.isfinite(obj).all() for obj in x), method)
        path = folder / (method + ".npy")
        with path.open("xb") as out:
            np.save(out, x, allow_pickle=False)
        files[method] = digest(path)
    seal = folder / "predictions.json"
    with seal.open("x") as out:
        json.dump(dict(category=category, n=n, order=order_hash, inputs=inputs,
                       files=files), out, sort_keys=True, allow_nan=False)
    return digest(seal)


def verified_maps(folder, category, seal_hash, order_hash, inputs):
    """Independent reader. Invoke before opening any target. Keep returned arrays read-only."""
    seal = folder / "predictions.json"
    require(folder.resolve() == folder and not seal.is_symlink() and
            digest(seal) == seal_hash, "prediction seal")
    rec = read(seal)
    require(rec["category"] == category and rec["order"] == order_hash and
            rec["inputs"] == inputs and set(rec["files"]) == set(METHODS), "binding drift")
    maps = {}
    for method in METHODS:
        path = folder / (method + ".npy")
        require(not path.is_symlink() and digest(path) == rec["files"][method], method)
        maps[method] = np.load(path, allow_pickle=False, mmap_mode="r")
        require(maps[method].shape == (rec["n"], 12, 224, 224) and
                maps[method].dtype == np.float32, "prediction layout")
    return maps


def verify_risk():
    """Read-only verification of the public normal tables, never replaying normal assets."""
    dev = NORMAL / "development"
    weights = stats.bootstrap_views([5 if c == "Dice" else 6 for c in run.CLASSES])
    require([sha256(w.tobytes()).hexdigest() for w in weights] == read(dev / "weights.json"),
            "normal bootstrap digest")
    obj = read(dev / "objects.json")
    rows = sorted(obj, key=lambda r: (r["category"], r["identity"]))
    result = run.virtual_small_tables(rows, read(dev / "errors.json"), weights)["summary"]
    require(json.loads(json.dumps(result, allow_nan=False)) == read(dev / "risk.json"), "development audit mismatch")
    return result["development"]


def validate_population(scored):
    keys = ("n", "normal", "abnormal", "views", "positive", "regions", "tiny", "fp", "fn")
    require([s["population"]["category"] for s in scored] == run.CLASSES, "class order")
    totals = tuple(sum(s["population"][k] for s in scored) for k in keys)
    require(totals == (699, 200, 499, 8388, 88383, 5681, 5645, 20, 94),
            "BLOCKED_BASELINE_REGRESSION population")
    return dict(zip(keys, totals))


def summarize(scored, errors, weights):
    """Aggregate only after all class-level regressions and seals have passed."""
    population = validate_population(scored)
    require(len(weights) == 10, "missing class weights")
    expected = []
    for group, w in zip(scored, weights, strict=True):
        pop = group["population"]
        expected.extend((pop["category"], i, j) for i in range(pop["n"]) for j in range(12))
        require(w.shape == (10001, pop["n"]) and (w[0] == 1).all(), "weight coverage")
        for method in METHODS:
            require(group["calls"][method]["total_calls"] == 10001 and
                    len(group["draws"][method, "AP"]) == 10001, "draw coverage")
    require([(r["category"],r["index"],r["view"]) for r in errors] == expected,
            "mechanism object order")
    verdict, summary = run.test_summarize(scored, errors, weights, False)
    return verdict, dict(summary, population=population)


def estimate():
    calls = 10001 * len(METHODS) * len(run.CLASSES)
    raw = 8388 * 224**2 * 4 * len(METHODS)
    return dict(calls=calls, seconds_per_call_ceiling_without_overhead=43200/calls,
                all_predictions_bytes_before_headers=raw,
                remaining_output_bytes_before_overhead=20*2**30-raw,
                query_images_C20=8388*20, query_images_B40=8388*40)


def prepare():
    available = {k: importlib.util.find_spec(k) is not None for k in ("torch", "adeval")}
    free = shutil.disk_usage(".").free
    return dict(base=BASE, env_source=ENV, normal=verify_normal(), designs=verify_cuts(),
                normal_table_verdict=verify_risk(),
                estimate=estimate(), packages_present=available, disk_free_bytes=free,
                python=platform.python_version(), numpy=np.__version__,
                platform=platform.system(), architecture=platform.machine(),
                cwd_disk_floor_met=free >= 30*2**30,
                scope="CPU_HANDOFF_ONLY", E3="NOT_RUN", created_attempts=0)


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise SystemExit("Only the non-experimental 'check' operation is supported")
    print(json.dumps(prepare(), sort_keys=True, indent=2))
