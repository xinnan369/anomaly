"""Check public archived synthetic results and all detached SHA bindings."""
import hashlib
from pathlib import Path
import subprocess

from tools.environment import fingerprint as f
from tools.environment import score_compat as s

ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parent
PRODUCER = "ce3ae1c39bf2b80eddc68f8202eae1c8ec6d5eb7"


def data(name):
    return f.read_json(FOLDER / (name + ".json"))


def require(value, what):
    if not value:
        raise SystemExit("Mismatch: " + what)


def main():
    policy = f.load_policy()
    expected = {}
    for row in (FOLDER / "sha256.txt").read_text().splitlines():
        h, filename = row.split("  ", 1)
        require(Path(filename).name == filename and filename not in expected, "safe unique names")
        expected[filename] = h
    require(set(expected) == {p.name for p in FOLDER.iterdir() if p.is_file() and
                              p.name != "sha256.txt"}, "complete artifact list")
    for filename, h in expected.items():
        require(h == f.file_digest(FOLDER / filename), filename)
    profiles = [f.validate(data("environment-" + dtype)) for dtype in ("float32", "float64")]
    receipts = [data("compat-" + dtype) for dtype in ("float32", "float64")]
    for p, r in zip(profiles, receipts):
        require(p["git"] == {"sha": PRODUCER, "dirty": False}, "producer")
        require(p["policy_sha256"] == f.digest(policy), "policy")
        for name, h in p["bindings"].items():
            content = subprocess.check_output(["git", "show", f"{PRODUCER}:{name}"], cwd=ROOT)
            require(hashlib.sha256(content).hexdigest() == h, name)
        require(r["profile_sha256"] == f.digest(p), "profile")
        require(r["fixture_sha256"] == f.digest(s.FIXTURE), "fixed fixture")
        require(r["output_sha256"] == f.digest(r["metrics"]), "metrics")
        status = "PASS" if s.matches_golden(r["metrics"], policy) else "FAIL"
        require(r["status"] == status, "receipt status")
    require([r["status"] for r in receipts] == ["FAIL", "PASS"], "recorded dtype outcomes")
    require(f.classify(*profiles, policy, receipts) == data("compare-dtype"), "dtype comparison")
    require(f.classify(profiles[1], profiles[1], policy,
                       [receipts[1], receipts[1]]) == data("compare-same"), "reference comparison")
    require(f.manifest("env64-synth", "synthetic", profiles[1], policy) ==
            data("manifest"), "actual CPU manifest")
    keys = ("fit", "calibration", "development", "e3")
    mocks = {stage: data(f"mock-{stage}-manifest") for stage in keys}
    mock_receipts = {stage: data("mock-local-cuda-receipt" if stage == "e3" else
                                 "mock-cloud-cpu-receipt") for stage in keys}
    require(f.audit_chain(mocks, policy, mock_receipts) == data("mock-pre-e3"),
            "synthetic cross-backend audit")
    require(f.audit_chain(mocks, policy) == data("mock-pre-e3-no-receipts"),
            "negative synthetic audit")
    print(f"{len(expected)} artifacts and all recorded classification decisions verified")


if __name__ == "__main__":
    main()
