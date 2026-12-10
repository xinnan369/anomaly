import unittest

import numpy as np

from tools.attribution import st_nrc_math as m
from tools.attribution.st_nrc_run import gamma_for, maps, quantiles


class SpatialReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(m.SEED)
        self.bank = self.rng.uniform(0, 2, size=(7, 10, 18, 4)).astype(np.float32)
        self.perms = m.permutations({"A": []})

    def test_boundary_and_radius_zero(self):
        idx, legal = m.offsets(np.array([0, 1, 17, 255]))
        self.assertEqual(legal.sum(axis=1).tolist(), [4, 6, 9, 4])
        self.assertEqual(idx[0, legal[0]].tolist(), [0, 1, 16, 17])
        np.testing.assert_array_equal(m.decompose(self.bank[..., :1])[-1], 0)

    def test_decomposition_and_joint_relabel(self):
        ind, identity, joint, cid, csp = m.decompose(self.bank)
        self.assertTrue(
            (ind <= identity + m.TOL).all() and (identity <= joint + m.TOL).all()
        )
        np.testing.assert_allclose(ind + cid + csp, joint, atol=m.TOL)
        np.testing.assert_array_equal(
            m.decompose(self.bank[:, :, ::-1, ::-1]),
            np.stack((ind, identity, joint, cid, csp)),
        )

    def test_controls_equal_slow_reductions_and_preserve_marginals(self):
        ident = np.asarray(self.perms["identity"]["A"]["full"]).reshape(100, 18)
        spatial = self.perms["spatial"]["4,5,7,8"]
        fast = m.counterfactuals(self.bank, ident, spatial)
        slow = []
        real = m.decompose(self.bank)
        for step in range(100):
            lamp = step % 10
            a, b, c = (self.bank.copy() for _ in range(3))
            a[:, lamp] = self.bank[:, lamp, ident[step], :]
            b[:, lamp] = self.bank[:, lamp][:, :, spatial["full"][step]]
            c[:, lamp] = self.bank[:, lamp][:, :, spatial["ring"][step]]
            self.assertTrue((ident[step] != np.arange(18)).all())
            self.assertTrue((np.array(spatial["full"][step]) != np.arange(4)).all())
            for changed in (a, b, c):
                np.testing.assert_array_equal(
                    np.sort(self.bank[:, lamp].reshape(7, -1)),
                    np.sort(changed[:, lamp].reshape(7, -1)),
                )
                np.testing.assert_array_equal(
                    changed[:, np.arange(10) != lamp],
                    self.bank[:, np.arange(10) != lamp],
                )
            aa, bb, cc = (m.decompose(x) for x in (a, b, c))
            np.testing.assert_array_equal(real[0], aa[0])
            np.testing.assert_array_equal(real[:2], bb[:2])
            np.testing.assert_array_equal(real[:2], cc[:2])
            slow.append((aa[1], aa[2], bb[2], cc[2]))
        np.testing.assert_allclose(fast, np.mean(slow, axis=0), atol=m.TOL)
        self.assertNotEqual(float(np.mean(fast[0])), float(real[1].mean()))

    def test_roles(self):
        self.assertEqual(m.reference_indices(["a", "b"], "a", True).tolist(), [1])
        self.assertEqual(m.reference_indices(["a", "b"], "z", False).tolist(), [0, 1])
        for ids, key, fit in [
            (["a", "a"], "a", True),
            (["a"], "a", False),
            (["a"], "b", True),
        ]:
            with self.assertRaises(ValueError):
                m.reference_indices(ids, key, fit)

    def test_fp32_dot_against_direct_norm(self):
        bank, _ = m.normalize(
            self.rng.normal(size=(256, 10, 18, 768)).astype(np.float16)
        )
        query = bank[..., 0, :]
        reference = bank[..., 1:, :]
        patch = np.array([0, 48, 175, 220])
        dot, legal = m.squared_distances(query[patch], reference, patch)
        idx, _ = m.offsets(patch)
        for j, k in zip(*np.where(legal), strict=True):
            direct = ((query[patch[j], :, None] - reference[idx[j, k]]) ** 2).sum(-1)
            np.testing.assert_allclose(dot[j, :, :, k], direct, atol=m.TOL, rtol=0)
        self.assertEqual(gamma_for(bank), gamma_for(bank))

    def test_full_view_determinism_and_calibration(self):
        ref, _ = m.normalize(self.rng.normal(size=(256, 10, 18, 16)).astype(np.float16))
        raw, diag = m.score(
            ref[:, :, 0],
            ref,
            0.05,
            self.perms["identity"]["A"]["full"],
            self.perms["spatial"],
        )
        again, _ = m.score(
            ref[:, :, 0],
            ref,
            0.05,
            self.perms["identity"]["A"]["full"],
            self.perms["spatial"],
        )
        np.testing.assert_array_equal(raw, again)
        self.assertEqual(diag[0, 2], 4)
        self.assertEqual(diag[17, 2], 9)
        np.testing.assert_allclose(raw[2:5], 0, atol=m.TOL)
        scale = {"median": [0.0] * 8, "mad": [1.0] * 8}
        adjusted = maps(raw, scale)
        np.testing.assert_allclose(adjusted[8], raw[[2, 6, 7]].mean(axis=0))
        self.assertEqual(quantiles(np.arange(100)[None]), 99)

    def test_bootstrap_pairs_and_zero_baseline(self):
        data = {str(i): np.array([[1.0, 0.9, 0.0], [2.0, 1.8, 0.0]]) for i in range(10)}
        contrasts = [("effect", 0, 1, -1, 0.05), ("zero", 2, 1, -1, 0.05)]
        result = m.effects(data, contrasts)
        self.assertEqual(result["effect"]["decision"], "PASS")
        np.testing.assert_allclose(result["effect"]["adjusted_interval"], 0.1)
        self.assertEqual(result["zero"]["decision"], "UNDETERMINED_ZERO_BASELINE")

    def test_permutations_reproducible(self):
        self.assertEqual(self.perms, m.permutations({"A": []}))
        for key, control in self.perms["spatial"].items():
            slots = np.array(key.split(","), dtype=int)
            penalty = m.RING[slots]
            for p in control["ring"]:
                np.testing.assert_array_equal(penalty[p], penalty)
