import tempfile
import unittest
from pathlib import Path

import torch

from tools.comprehensive.parameter_audit import load_metadata, optimizer_state


class ParameterAuditTest(unittest.TestCase):
    def test_state_distinguishes_registered_and_updated_parameters(self):
        optimizer = {
            "param_groups": [{"params": [0, 1]}],
            "state": {1: {"exp_avg": torch.zeros(3, 2), "exp_avg_sq": torch.ones(3, 2)}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "optimizer.pt"
            torch.save(optimizer, path)
            saved = load_metadata(path)
        self.assertEqual(saved["state"][1]["exp_avg"].device.type, "meta")
        self.assertEqual(optimizer_state(saved), {
            "registered_tensors": 2, "tensors_with_moments": 1, "parameters_with_moments": 6,
        })

    def test_unregistered_moments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid optimizer IDs"):
            optimizer_state({"param_groups": [{"params": [0]}], "state": {1: {}}})
