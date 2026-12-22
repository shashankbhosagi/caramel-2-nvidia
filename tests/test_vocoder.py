import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from vocoder import CaramelVocoder


class VocoderTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(42)
        # One upsampling block with stride 3 and a six-tap kernel. Use different
        # channel counts throughout to catch swapped checkpoint dimensions.
        shapes = {
            "in0.w": (2, 7, 1), "in0.b": (2,),
            "in1.w": (4, 1, 2), "in1.b": (4,),
            "b0.sr_scale": (1, 1, 4), "b0.sr_bias": (1, 1, 4),
            "b0.up_a": (1, 1, 4), "b0.up_w": (3, 6, 4), "b0.up_b": (3,),
            "out.a": (1, 1, 3), "out.w": (1, 7, 3), "out.b": (1,),
        }
        for i in range(3):
            shapes.update({
                f"b0.r{i}.a0": (1, 1, 3), f"b0.r{i}.a2": (1, 1, 3),
                f"b0.r{i}.w1": (3, 7, 1), f"b0.r{i}.b1": (3,),
                f"b0.r{i}.w3": (3, 1, 3), f"b0.r{i}.b3": (3,),
            })
        self.weights = {k: torch.randn(shape, generator=self.rng) * 0.2 for k, shape in shapes.items()}

    def load_vocoder(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocoder.safetensors"
            save_file(self.weights, path)
            return CaramelVocoder(path, [3], torch.device("cpu"))

    def test_streaming_matches_full_decode(self):
        vocoder = self.load_vocoder()
        for lengths in ((1, 7, 14, 9), (37, 2, 30)):
            with self.subTest(lengths=lengths):
                latents = torch.randn(1, sum(lengths), 2, generator=self.rng).bfloat16()
                full = vocoder.decode(latents)
                state = {}
                chunks = [vocoder.decode(x, state) for x in latents.split(lengths, dim=1)]
                self.assertEqual(full.shape, (3 * sum(lengths),))
                self.assertEqual(full.dtype, np.float32)
                np.testing.assert_allclose(np.concatenate(chunks), full, atol=1e-6)

    def test_causal_kernel_order_and_overlap(self):
        # Pass the first channel through an asymmetric upsampling filter.
        for weight in self.weights.values():
            weight.zero_()
        self.weights["in0.w"][0, -1, 0] = 1
        self.weights["in1.w"][0, 0, 0] = 1
        self.weights["b0.sr_scale"].fill_(1)
        self.weights["b0.up_w"][0, :, 0] = torch.arange(1, 7) / 10
        self.weights["out.w"][0, -1, 0] = 1
        vocoder = self.load_vocoder()
        latents = torch.tensor([[[1., 0.], [2., 0.], [0., 0.]]])
        expected = np.tanh([0.1, 0.2, 0.3, 0.6, 0.9, 1.2, 0.8, 1.0, 1.2])
        np.testing.assert_allclose(vocoder.decode(latents), expected, atol=1e-6)
