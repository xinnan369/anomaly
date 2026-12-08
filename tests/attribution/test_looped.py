import unittest
from types import SimpleNamespace

import numpy as np
import torch

from tools.attribution.looped import block_path, perturb, states, update
from tools.attribution.looped_experiment import reference, spatial
from tools.attribution.looped_summary import group_objects


class LoopedTest(unittest.TestCase):
    def test_exact_first_path_and_damped_recycling(self):
        steps = [lambda x: x + 1 for _ in range(12)]
        encoder = SimpleNamespace(
            blocks=steps, num_register_tokens=4, prepare_tokens_with_masks=lambda x: x
        )
        x = torch.zeros(1, 261, 768)
        h4, h8, h12 = states(encoder, x)
        self.assertTrue(torch.equal(h12, block_path(steps, x)))
        self.assertEqual(float(h4.mean()), 4)
        self.assertEqual(float(update(steps[4:8], h8, 0.5).mean()), 10)
        self.assertEqual(float(update(steps[4:8], h8, 1).mean()), 12)

    def test_rgb_and_spatial_support_uses_locked_lamps(self):
        images = torch.zeros(10, 3, 224, 224)
        case = {"lights": [9, 2, 3, 4, 5, 6, 7, 8, 0, 1], "wide_origin": [0, 0]}
        lights, roi, selected = perturb(images, case, [1, 2, 0.25])
        self.assertEqual(lights, [9])
        self.assertEqual(roi, [17, 18, 33, 34])
        self.assertEqual(int(torch.count_nonzero(selected)), 28 * 28 * 3)
        self.assertEqual(int(torch.count_nonzero(images)), 0)
        ring, far = spatial(roi)
        self.assertEqual((len(ring), len(far)), (12, 240))

    def test_static_reference_preserves_unscaled_dynamic_center(self):
        x = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
        self.assertTrue(
            torch.allclose(
                reference(x, ["b8", "cycle"]), torch.tensor([[0.6, 0.8], [0.0, 2.0]])
            )
        )

    def test_object_aggregations_are_separate(self):
        values = [
            dict(
                category="Car",
                method="A4",
                split="development",
                scenario="one_weak",
                object="stable",
                ap="0.5",
                recall="0.25",
                roi_gain="1",
                near_gain="0",
                far_gain="0",
                peak_gain="0",
                rgb_energy="1",
                peak=str(maximum),
                top5=str(top),
            )
            for maximum, top in ((3, 2), (5, 4))
        ]
        x = next(iter(group_objects(values).values()))
        np.testing.assert_allclose(
            [x["peak_max"], x["peak_mean"], x["top5_max"], x["top5_mean"]], [5, 4, 4, 3]
        )
