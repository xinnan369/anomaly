import unittest
from PIL import Image
import numpy as np
import torch
from tools.attribution import resolution as r
from vicad_syn.data.cache import TRANSFORM


class Resolution(unittest.TestCase):
    def test_input(self):
        ramp = np.arange(1024, dtype=np.float32)
        x = Image.fromarray(np.broadcast_to((ramp / 4).astype("uint8"), (1024, 1024)))
        a, low, high = r.decode(x)
        torch.testing.assert_close(
            r.TF.normalize(a, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            TRANSFORM(x.convert("RGB")),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            low,
            r.F.interpolate(
                a[None], scale_factor=2, mode="bilinear", align_corners=False
            )[0],
        )
        for col in [0, 223, 224, 447]:
            self.assertLess(
                float((low[:, :, col] - high[:, :, col]).abs().max()), 0.009
            )
        self.assertEqual(tuple(high.shape), (3, 448, 448))

    def test_distinct(self):
        _, lo, hi = r.decode(
            Image.fromarray(
                ((np.indices((1024, 1024))[1] // 3 % 2) * 255).astype("uint8")
            )
        )
        self.assertGreater(float((lo - hi).abs().mean()), 0.01)

    def test_offset(self):
        moves = list(r.offsets(32, 2))
        self.assertEqual(len(moves), 25)
        self.assertEqual(moves[0][2], 2)
        self.assertEqual(moves[13][2], 0.25)
        self.assertEqual(sum(s[0].start == s[1].start == 0 for s, _, _ in moves), 9)

    def test_direct(self):
        x = r.unit(torch.randn(3, 3, 25, 7, generator=torch.Generator().manual_seed(4)))
        y = r.match(x, x, 0.08, True, 5)
        for i in range(3):
            for p in range(25):
                vals = []
                for j in range(3):
                    if i == j:
                        continue
                    for u in range(25):
                        dx = p % 5 - u % 5
                        dy = p // 5 - u // 5
                        if max(abs(dx), abs(dy)) <= 2:
                            vals.append(
                                (x[i, :, p] - x[j, :, u]).square().sum(-1)
                                + 0.02 * (dx * dx + dy * dy)
                            )
                self.assertAlmostEqual(
                    float(torch.stack(vals).amin(0).mean()), y[i, p], places=5
                )
        np.testing.assert_allclose(r.match(x, x, 0.08, False, 5), 0, atol=1e-6)

    def test_gamma(self):
        x = torch.eye(3)[:, None, None]
        self.assertAlmostEqual(r.gamma(x), 0.1)
        self.assertAlmostEqual(r.gamma(x[:1].expand_as(x)), 5e-8, places=10)

    def test_legacy(self):
        x = torch.eye(3)[:, None, None].expand(3, 10, 256, 3)
        a = r.regression(x[0], x, 0.1, np.full(256, 2.0))
        self.assertTrue(a["exact"])
        self.assertEqual(a["new_t2"], 0)

    def test_strict(self):
        np.testing.assert_equal(r.flags(np.arange(3), 1), [False, False, True])

    def test_resize(self):
        for n in [256, 1024]:
            np.testing.assert_allclose(
                r.resize(np.ones((1, 12, n))), np.ones((1, 12, 224, 224)), atol=2e-7
            )

    def test_gate(self):
        x = np.zeros((10001, 3, 6))
        x[:, 2, 0] = 0.006
        values = {str(i): x for i in range(10)}
        self.assertEqual(
            r.decision(values, {}), "GO_RESOLUTION_INFORMATION_EXPLORATORY"
        )
        x[:, 1, 0] = 0.006
        self.assertIn("REVISE", r.decision(values, {}))
        x[:, 2, 0] = 0
        self.assertEqual(r.decision(values, {}), "STOP_RESOLUTION")
