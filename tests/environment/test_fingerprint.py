import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

from tools.environment import fingerprint as f
from tools.environment import score_compat as compat

P = f.load_policy()


def simulated(cuda=False):
    """Synthetic records only. These do not attest to any real system."""
    d = {
        "schema_version": 1, "executor": "Codex" if cuda else "Dot",
        "policy_sha256": f.digest(P),
        "environment_type": "local" if cuda else "cloud", "captured_at": "2026-12-20T00:00:00Z",
        "git": {"sha": "a" * 40, "dirty": False},
        "platform": {"os": "Linux", "kernel": "6.8", "architecture": "x86_64"},
        "packages": {"python": "3.12.16", "numpy": "2.3.5", "scipy": "1.17.0",
                     "torch": "2.2.2+cu121" if cuda else f.NA, "adeval": f.NA},
        "resources": {"cpu_model": "synthetic CPU", "logical_cpus": 8, "host_ram_bytes": 8 * 2**30,
                      "disk": {"total_bytes": 40 * 2**30, "free_bytes": 32 * 2**30}},
        "gpu": {"inventory": f.UNKNOWN, "cuda_build": f.NA, "cuda_usable": f.NA,
                "active_name": f.NA, "capability": f.NA},
        "execution": {"device": "cuda" if cuda else "cpu", "dtype": "float32",
                      "seed": 420190, "determinism": "on"},
        "bindings": {k: "b" * 64 for k in P["bindings"]},
    }
    if cuda:
        d["gpu"] = {"inventory": [{"name": "synthetic GPU", "vram_bytes": 6 * 2**30,
                                   "driver": "synthetic-driver"}], "cuda_build": "12.1",
                    "cuda_usable": True, "capability": "8.6", "active_name": "synthetic GPU"}
    return d


def evidence(profile):
    out = dict(compat.GOLDENS)
    return {"schema_version": 1, "profile_sha256": f.digest(profile),
            "policy_sha256": f.digest(P), "fixture_sha256": f.digest(compat.FIXTURE),
            "output_sha256": f.digest(out), "case": "t019-fixed-v1", "status": "PASS",
            "metrics": out, **{k: profile["execution"][k] for k in ("dtype", "device", "seed")}}


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.dot, self.local = simulated(), simulated(True)

    def test_two_profiles(self):
        for m in (self.dot, self.local):
            self.assertEqual(f.validate(m), m)
        self.assertFalse(f.manifest("mock-fit", "fit", self.dot, P)["release_authorized"])

    def test_schema_external(self):
        if importlib.util.find_spec("jsonschema") is None:
            self.skipTest("optional external schema implementation unavailable")
        import jsonschema
        schema = f.read_json(f.HERE / "environment.schema.json")
        jsonschema.Draft202012Validator.check_schema(schema)
        for profile in (self.dot, self.local):
            jsonschema.validate(profile, schema, cls=jsonschema.Draft202012Validator)

    def test_missing_gpu_inventory_unknown(self):
        self.assertEqual(self.dot["gpu"]["inventory"], f.UNKNOWN)
        self.assertEqual(self.dot["gpu"]["cuda_usable"], f.NA)
        del self.dot["gpu"]["inventory"]
        with self.assertRaises(ValueError):
            f.validate(self.dot)

    def test_schema_dirty_not_integer(self):
        self.dot["git"]["dirty"] = 0
        with self.assertRaises(ValueError):
            f.validate(self.dot)

    def test_evidence_for_another_worktree_rejected(self):
        self.local["git"]["sha"] = "c" * 40
        both = [evidence(x) for x in (self.dot, self.local)]
        self.assertEqual(f.classify(self.dot, self.local, P, both)["grade"], "SEPARATE")

    def test_direct_ignores_executor_and_capacity(self):
        other = copy.deepcopy(self.dot)
        other["executor"] = "Codex"
        other["environment_type"] = "local"
        other["resources"]["disk"]["free_bytes"] = 2**30
        self.assertEqual(f.classify(self.dot, other, P)["grade"], "DIRECT")

    def test_failed_receipt_blocks_direct_even_if_environment_identical(self):
        failed = evidence(self.dot)
        failed["status"] = "FAIL"
        self.assertEqual(f.classify(self.dot, self.dot, P, [evidence(self.dot), failed])["grade"], "SEPARATE")

    def test_conditional_bound_evidence(self):
        both = [evidence(x) for x in (self.dot, self.local)]
        result = f.classify(self.dot, self.local, P, both)
        self.assertEqual(result["grade"], "CONDITIONAL")
        self.assertTrue(result["retain_environment_strata"])
        self.assertFalse(result["release_authorized"])

    def test_cross_backend_without_receipts(self):
        self.assertEqual(f.classify(self.dot, self.local, P)["grade"], "SEPARATE")

    def test_different_golden_metrics_cannot_be_resealed(self):
        both = [evidence(x) for x in (self.dot, self.local)]
        for d in both:
            d["metrics"]["pixel_ap_unweighted"] = 0.1
            d["output_sha256"] = f.digest(d["metrics"])
        self.assertEqual(f.classify(self.dot, self.local, P, both)["grade"], "SEPARATE")

    def test_fixture_drift_same_on_both_sides(self):
        both = [evidence(x) for x in (self.dot, self.local)]
        for d in both:
            d["fixture_sha256"] = "d" * 64
        self.assertEqual(f.classify(self.dot, self.local, P, both)["grade"], "SEPARATE")

    def test_policy_cannot_change_after_capture(self):
        altered = copy.deepcopy(P)
        altered["tolerance"]["pixel_ap_weighted"]["atol"] = 0.9
        self.assertEqual(f.classify(self.dot, self.dot, altered)["grade"], "SEPARATE")
        with self.assertRaises(ValueError):
            f.manifest("mock-fit", "fit", self.dot, altered)

    def test_pair_tolerance_even_if_both_within_golden(self):
        both = [evidence(x) for x in (self.dot, self.local)]
        for sign, d in zip((-1, 1), both):
            d["metrics"]["pixel_ap_weighted"] += sign * 0.75e-10
            d["output_sha256"] = f.digest(d["metrics"])
            self.assertTrue(f._validate_receipt(d, self.dot if sign < 0 else self.local, P))
        self.assertIn("out of frozen tolerance: pixel_ap_weighted",
                      f.classify(self.dot, self.local, P, both)["reasons"])

    def test_unknown_cuda_driver_or_runtime(self):
        self.local["gpu"]["inventory"] = f.UNKNOWN
        self.assertEqual(f.classify(self.local, self.local, P)["grade"], "SEPARATE")
        self.local["gpu"]["cuda_usable"] = False
        self.assertIn("Codex/local: actual CUDA unavailable",
                      f.classify(self.local, self.local, P)["reasons"])

    def test_seed_difference_not_bridgeable(self):
        other = copy.deepcopy(self.dot)
        other["execution"]["seed"] = 420191
        self.assertEqual(f.classify(self.dot, other, P)["grade"], "SEPARATE")

    def test_missing_runtime_is_not_matching(self):
        self.dot["packages"]["numpy"] = f.NA
        self.assertEqual(f.classify(self.dot, self.dot, P)["grade"], "SEPARATE")

    def test_missing_or_dirty_git(self):
        for x in (True, f.UNKNOWN):
            self.dot["git"]["dirty"] = x
            self.assertEqual(f.classify(self.dot, self.dot, P)["grade"], "SEPARATE")

    def test_no_duplicate_json_or_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            for raw in ('{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}'):
                p = Path(directory) / "invalid.json"
                p.write_text(raw)
                with self.assertRaises(ValueError):
                    f.read_json(p)

    def test_manifest_exclusive_and_bound_environment(self):
        a = f.manifest("mock-fit", "fit", self.dot, P)
        self.assertEqual(a["environment_sha256"], f.digest(self.dot))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "manifest.json"
            f.write_new(p, a)
            with self.assertRaises(FileExistsError):
                f.write_new(p, a)
        with self.assertRaises(ValueError):
            f.manifest("../real-test", "e3", self.dot, P)

    def test_pre_e3_reports_all_pairs_no_authorization(self):
        stages = ("fit", "calibration", "development", "e3")
        chain = {k: f.manifest("synthetic-" + k, k, self.dot, P) for k in stages}
        a = f.audit_chain(chain, P)
        self.assertEqual(a["grade"], "DIRECT")
        self.assertEqual(len(a["pairs"]), 6)
        self.assertFalse(a["release_authorized"])
        chain["e3"] = f.manifest("synthetic-e3", "e3", self.local, P)
        self.assertEqual(f.audit_chain(chain, P)["grade"], "SEPARATE")
        rec = {k: evidence(m["environment"]) for k, m in chain.items()}
        self.assertEqual(f.audit_chain(chain, P, rec)["grade"], "CONDITIONAL")
        chain["e3"]["environment_sha256"] = "e"*64
        with self.assertRaises(ValueError):
            f.audit_chain(chain, P, rec)

    def test_inconsistent_cpu_cuda_metadata(self):
        self.dot["gpu"]["cuda_usable"] = True
        with self.assertRaises(ValueError):
            f.validate(self.dot)

    def test_actual_numpy_scoring_two_dtypes(self):
        # FP32 is exercised, not promised equivalent. The actual CLI receipt
        # reports observed tolerance failure; the comparison must not widen it.
        fp32 = compat.score("cpu", "float32")
        fp64 = compat.score("cpu", "float64")
        self.assertTrue(all(f._numeric(value) for value in fp32.values()))
        self.assertEqual(fp32["nonfinite_rejected"], 1)
        self.assertTrue(compat.matches_golden(fp64, P))

    def test_cpu_runtime_does_not_claim_cuda(self):
        r = f._gpu("cpu")
        self.assertEqual(r["cuda_build"], f.NA)
        self.assertEqual(r["cuda_usable"], f.NA)


if __name__ == "__main__":
    unittest.main()
