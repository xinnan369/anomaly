import unittest

import numpy as np

from tools.attribution.calibrate import candidates, cross_fit


class CalibrationTest(unittest.TestCase):
    def test_reference_excludes_the_object_being_scored(self):
        fit = np.array([[[[1., 0.]]], [[[0., 1.]]]])
        measured, held = cross_fit(fit, fit[:1])
        np.testing.assert_allclose(measured, [[2.], [2.]])
        np.testing.assert_allclose(held, [[2 - np.sqrt(2)]])

    def test_aligned_light_improves_held_score(self):
        fit = np.array([[.1, 1.0], [.12, 1.02], [.08, .98]])
        held = np.array([[.1, 1.0]])
        methods = candidates(fit, held)
        normal = methods["conditioned"][1].mean()
        self.assertLess(normal, methods["pooled_light"][1].mean())
        self.assertLess(normal, methods["shifted_light"][1].mean())
