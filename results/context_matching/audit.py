"""Read only tracked TASK-018 evidence from the repository root. Standard library only."""

import csv
import hashlib
import json
from pathlib import Path

root = Path("results/context_matching")
prior = Path("results/connected_reconstruction/recovery")


def read(path):
    return json.loads(path.read_bytes())


def digest(path, raw=False):
    b = path.read_bytes()
    return hashlib.sha256(b if raw else b.replace(b"\r\n", b"\n")).hexdigest()


def audit():
    if not __debug__:
        raise RuntimeError("Assertions required")
    failure = read(root / "fit-failure.json")
    config = read(root / "freeze.json")
    assert digest(root / "freeze.json") == failure["config"]
    for path, h in config["binding"].items():
        assert digest(Path(path)) == h, path
    for name, h in failure["external"].items():
        assert digest(root / "failure" / name, True) == h, name
    start = read(root / "failure/attempt.json")
    end = read(root / "failure/exit.json")
    assert all(failure[k] == v for k, v in start.items())
    assert failure["status"] == end["status"] == "BLOCKED_BASELINE_REGRESSION"
    assert end["exit"] == 1 and end["error"] == failure["error"]
    assert not list(root.glob("*-seal.json"))
    for name in ["test-mechanism.csv", "test-effects-macro.csv"]:
        assert digest(prior / name) == read(prior / "test-seal.json")["outputs"][name]
    with (prior / "test-mechanism.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for key, expected in config["positive"].items():
        method, band = key.split("_")
        lamps = ["0-0", "1-3"] if band == "weak" else ["4-6", "7-10"]
        group = [
            r
            for r in rows
            if r["band"] == "positive" and r["method"] == method and r["lamps"] in lamps
        ]
        assert len(group) == len({(r["category"], r["lamps"]) for r in group}) == 20
        assert [sum(int(r[k]) for r in group) for k in ["K", "n"]] == expected
    p = config["positive"]
    missed = [n - k for k, n in [p["P_weak"], p["P_strong"]]]
    assert (missed[0], sum(missed), p["R_weak"][0] - p["P_weak"][0]) == (
        9742,
        19247,
        -71,
    )
    with (prior / "test-effects-macro.csv").open() as stream:
        ap = {
            r["method"]: float(r["point"])
            for r in csv.DictReader(stream)
            if r["metric"] == "AP"
        }
    assert abs(ap["R"] - ap["J"] - ap["R-J"]) < 1e-12
    print(end["status"], p, missed, ap["R-J"])


if __name__ == "__main__":
    audit()
