import unittest

import numpy as np
import torch

from tools.attribution import p2_preflight
from tools.attribution.st_nrc_test_metrics import (
    direct_ap,
    resize,
    surfaces,
    pooled_region_draws,
)
from tools.attribution.p2_metrics import ap_tables, ap_from_tables
from tools.attribution.st_nrc_test_score import ALIASES


class RealDefectContracts(unittest.TestCase):
    def test_exact_paired_ap_with_ties(self):
        maps = np.array(
            [
                [[[0.2, 0.6], [0.6, 0.1]]],
                [[[0.4, 0.6], [0.2, 0.4]]],
                [[[0.8, 0.4], [0.4, 0.1]]],
            ]
        )
        masks = np.array(
            [[[[0, 1], [0, 0]]], [[[0, 0], [0, 0]]], [[[1, 0], [1, 0]]]], dtype=bool
        )
        weights = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2]])
        positive, total = ap_tables(maps, masks)
        np.testing.assert_allclose(
            ap_from_tables(positive, total, weights),
            [direct_ap(maps, masks, w) for w in weights],
            atol=1e-12,
        )

    def test_masks_and_strict_threshold(self):
        masks = np.zeros((2, 1, 24, 24), bool)
        masks[0, 0, 1, 1] = True
        masks[0, 0, 2, 2] = True
        self.assertEqual(len(surfaces(masks)), 1)
        self.assertEqual(surfaces(masks)[0][-1], "tiny")
        values = resize(np.full((2, 1, 256), 0.5))
        self.assertEqual(values.shape, (2, 1, 224, 224))
        self.assertFalse((values > 0.5).any())
        self.assertEqual(len(ALIASES), 13)
        np.testing.assert_allclose(
            pooled_region_draws(
                np.array([[2, 1], [0, 1]]), np.array([0]), np.array([0.5]), 2
            ),
            [0.5, np.nan],
            equal_nan=True,
        )

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "ADEval CUDA availability is required for real evaluation",
    )
    def test_historical_fixed_bin_pro(self):
        p2_preflight.pro_regression()
