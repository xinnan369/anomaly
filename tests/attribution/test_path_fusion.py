import unittest
from types import SimpleNamespace

import torch

from tools.attribution.path_fusion import (
    CONFIG,
    deployment,
    foreground_proxy,
    fuse,
    transform,
)
from vicad_syn.experiment import read_json


class PathFusionTest(unittest.TestCase):
    def test_lamp_order_statistics(self):
        values = torch.arange(10.0).view(1, 10, 1)
        self.assertEqual(fuse(values).reshape(-1).tolist(), [4.5, 8.5, 9.0])
        self.assertTrue(torch.equal(fuse(values), fuse(values.flip(-2))))

    def test_roi_controls_and_no_image_mutation(self):
        images = torch.ones(10, 3, 224, 224)
        case = {"lights": list(reversed(range(10))), "wide_origin": [0, 0]}
        lights, patches, changed = transform(images, case, ("smooth", 4, 2, 0.65))
        self.assertEqual(lights, [9, 8, 7, 6])
        self.assertEqual(patches, [17, 18, 33, 34])
        self.assertTrue(torch.equal(changed, images[:4]))
        _, _, changed = transform(images, case, ("local", 1, 2, 0.05))
        self.assertEqual(int(torch.count_nonzero(changed - 1)), 3 * 28 * 28)
        _, _, changed = transform(
            images, case, ("donor", 1, 2, 1), torch.zeros_like(changed)
        )
        self.assertEqual(int(torch.count_nonzero(changed - 1)), 3 * 28 * 28)
        self.assertTrue(torch.all(images == 1))
        self.assertEqual(foreground_proxy(images, case, 2), 0)

    def test_complete_deployment_cost_and_matched_controls(self):
        encoder = SimpleNamespace(
            blocks=torch.nn.ModuleList([torch.nn.Identity() for _ in range(12)]),
            prepare_tokens_with_masks=lambda x: x,
            num_register_tokens=4,
            norm=torch.nn.Identity(),
        )
        config = read_json(CONFIG)
        names = list(dict.fromkeys(k for m in config["methods"].values() for k in m))
        reference = torch.zeros(len(names), 10, 256, 768)
        stats = torch.stack(
            (torch.zeros(len(names), 1, 1), torch.ones(len(names), 1, 1))
        )
        with torch.inference_mode():
            rows = deployment(
                encoder, torch.ones(10, 261, 768), reference, stats, names, config
            )
        costs = {r["candidate"]: r["block_calls"] for r in rows}
        self.assertEqual(
            [costs[k] for k in ("P4", "P7", "P8", "P9", "shared")], [12, 16, 20, 16, 24]
        )
