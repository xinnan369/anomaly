import unittest

import numpy as np

from tools.attribution.analyze import auc
from tools.attribution.mechanism import ci, models, normal_controls
from tools.attribution.observability import patch_weights


class MechanismTest(unittest.TestCase):
    def test_interaction_predicts_held_checkerboard_better(self):
        sample = np.array([[0., 1.], [1., 0.]])
        additive, joint = models(np.stack([sample, sample]), sample[None])
        np.testing.assert_allclose(additive, [.25])
        np.testing.assert_allclose(joint, [.0625])

    def test_positive_rescaling_preserves_fpr_at_equal_budget(self):
        x = np.random.default_rng(4).normal(size=(6, 2, 10, 2, 4))
        rows = list(normal_controls(dict(fit=x, calibration=x[:3], development=x[3:]), np.roll(np.arange(10), 1)))
        first = {row[1:3]: row for row in rows if row[0] == "original"}
        for row in rows:
            if row[0] == "times_two":
                np.testing.assert_array_equal(first[row[1:3]][-1], row[-1])
                self.assertEqual(row[3], first[row[1:3]][3]*2)

    def test_identity_rank_ties_and_ci_boundary(self):
        self.assertEqual(auc([0,1],[0,0]),50)
        self.assertEqual(ci([]),(None,None,None))
        self.assertEqual(ci([0,0,0]),(0.,0.,0.))

    def test_tiny_mask_still_has_fractional_patch_coverage(self):
        mask=np.zeros((64,64),dtype=bool)
        mask[0,0]=True
        self.assertAlmostEqual(float(patch_weights(mask).sum()), 1 / 16)
