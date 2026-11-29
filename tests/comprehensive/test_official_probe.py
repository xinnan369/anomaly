import unittest

import torch
from torch import nn

from tools.comprehensive.official_probe import capture_encoder, replay_encoder


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.ReLU(), nn.Tanh(), nn.Identity()])

    def prepare_tokens(self, image):
        return image + 0.5

    def forward(self, image):
        tokens = self.prepare_tokens(image)
        for block in self.blocks[:2]:
            tokens = block(tokens)
        return tokens


class EncoderReplayTests(unittest.TestCase):
    def test_replay_matches_outputs_and_leaves_encoder_restored(self):
        encoder = Encoder().eval()
        image = torch.tensor([[-2.0, 2.0]])
        cache, equivalent = capture_encoder(encoder, lambda: encoder(image))
        self.assertTrue(torch.equal(equivalent, encoder(image)))
        self.assertEqual(set(cache), {"tokens", 0, 1})
        replayed = replay_encoder(encoder, lambda: encoder(torch.zeros_like(image)), cache, "cpu")
        self.assertTrue(torch.equal(replayed, equivalent))
        self.assertFalse(torch.equal(encoder(torch.zeros_like(image)), equivalent))

    def test_missing_cache_aborts_and_restores_original_forward(self):
        encoder = Encoder().eval()
        image = torch.tensor([1.0])
        cache, baseline = capture_encoder(encoder, lambda: encoder(image))
        del cache[1]
        with self.assertRaisesRegex(ValueError, "cached encoder call differs"):
            replay_encoder(encoder, lambda: encoder(image), cache, "cpu")
        self.assertTrue(torch.equal(encoder(image), baseline))
