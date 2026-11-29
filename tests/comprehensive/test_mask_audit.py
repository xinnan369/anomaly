import unittest
from unittest.mock import Mock

import numpy as np
import torch

from tools.comprehensive.benchmark import scoring
from tools.comprehensive.mask_audit import canonical_masks
from tools.comprehensive.prototype import score_prototype
from vicad_refinement.model import normalize, weighted_lights
from vicad_syn.data.manifest import Group


class MaskAndPrototypeTests(unittest.TestCase):
    def test_fused_mask_unordered_same_name_and_pixel_drift(self):
        groups = [Group("ng", "000", ({"object_name": "001", "cls_name": "Car", "object_anomaly": 1},)),
                  Group("ok", "000", ({"object_name": "001", "cls_name": "Car", "object_anomaly": 0},))]
        empty = np.zeros((224, 224), dtype=np.uint8)
        first = empty.copy()
        first[0, 0] = 1
        second = empty.copy()
        second[0, 1] = 1
        names, classes = ["001_000"] * 2, ["Car"] * 2
        a = canonical_masks(groups, classes, names, [empty, first])
        b = canonical_masks(groups, classes, names, [first, empty])
        c = canonical_masks(groups, classes, names, [empty, second])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        with self.assertRaisesRegex(ValueError, "normal product"):
            canonical_masks(groups, classes, names, [first, second])

    def test_prototype_matches_scorer_without_predictor_call(self):
        gen = torch.Generator().manual_seed(42)
        features = torch.rand((2, 10, 3, 4, 6), generator=gen)
        reference = normalize(torch.rand(features.shape, generator=gen))
        distances = (normalize(features) - reference).square().sum(-1)
        fake = Mock(side_effect=RuntimeError("predictor must stay unused"))
        for last in (False, True):
            score = distances[:, :, -1] if last else distances.mean(2)
            expected = weighted_lights(score, None, None, "equal", .25)
            self.assertTrue(torch.equal(score_prototype(features, reference, last_layer=last), expected))
        self.assertTrue(torch.equal(scoring(features, reference, fake, "B2"), score_prototype(features, reference)))
        fake.assert_not_called()
