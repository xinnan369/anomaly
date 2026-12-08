import unittest

import numpy as np

from tools.attribution.lri import (
    CONFIG,
    Q,
    gram,
    locate,
    mahalanobis_from_gram,
    models,
    projection,
    quadratic,
)
from vicad_syn.experiment import read_json


class LriTest(unittest.TestCase):
    def test_helmert_and_joint_relabel(self):
        np.testing.assert_allclose(Q.T @ Q, np.eye(9), atol=1e-6)
        np.testing.assert_allclose(Q.T @ np.ones(10), 0, atol=1e-6)
        rng = np.random.default_rng(42007)
        raw = rng.normal(size=(10, 4, 7))
        offset = rng.normal(size=(4, 7))
        expected = projection(raw)
        np.testing.assert_allclose(projection(raw + offset), expected, atol=1e-6)
        perm = read_json(CONFIG)["permutations"][0]
        actual = projection(raw[perm], basis=Q[perm])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        covariance = gram(expected).mean(axis=0)
        factor = models(covariance, read_json(CONFIG))["C5"]
        np.testing.assert_allclose(
            quadratic(factor, actual), quadratic(factor, expected), rtol=1e-6
        )

    def test_whitening_and_diagonal_equivalence(self):
        rng = np.random.default_rng(42007)
        z = rng.normal(size=(6, 9, 8)).astype(np.float32)
        result = models(np.diag(np.arange(1, 10, dtype=float)), read_json(CONFIG))
        np.testing.assert_allclose(result["C4"], result["C5"])
        np.testing.assert_allclose(
            mahalanobis_from_gram(result["C5"], gram(z)),
            quadratic(result["C5"], z),
            rtol=1e-6,
        )
        singular = np.ones((9, 9))
        conditioned = models(singular, read_json(CONFIG))
        self.assertTrue(
            all(
                np.isfinite(chol).all() and (np.diag(chol) > 0).all()
                for chol in conditioned.values()
            )
        )

    def test_location_budget_and_ties(self):
        np.testing.assert_allclose(
            locate(np.array([4.0, 4.0, 0.0, 0.0]), [0, 1], 0.01), (1.0, 1.0)
        )
        np.testing.assert_allclose(locate(np.zeros(4), [0, 1], 0.01), (0.5, 0.0))

    def test_registered_derangements(self):
        config = read_json(CONFIG)
        rng = np.random.default_rng(config["seed"])
        found = []
        while len(found) < 3:
            perm = rng.permutation(10)
            if np.all(perm != np.arange(10)) and perm.tolist() not in found:
                found.append(perm.tolist())
        self.assertEqual(config["permutations"], found)
