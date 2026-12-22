import unittest
from unittest.mock import patch

import torch

from backbone import RotaryTable, TransformerStack
from caramel import _allocate_cache, _guidance_schedule, _runtime, SCHEDULES


class InferenceTests(unittest.TestCase):
    def test_runtime(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(_runtime("auto", "auto"), (torch.device("cpu"), torch.float32))
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                _runtime("cuda", "auto")
        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.is_bf16_supported", return_value=True):
                self.assertEqual(_runtime("auto", "auto"), (torch.device("cuda"), torch.bfloat16))
            with patch("torch.cuda.is_bf16_supported", return_value=False):
                self.assertEqual(_runtime("auto", "auto"), (torch.device("cuda"), torch.float16))

    def test_guidance(self):
        for name in SCHEDULES:
            t, w, zero = _guidance_schedule(16, name)
            self.assertEqual((len(t), len(w), zero), (17, 16, 1))
            self.assertEqual(t[-1], 0.0)
            self.assertTrue((w[zero:] > 0).all())

    @torch.inference_mode()
    def test_shared_prefix_and_cached_steps_match_full_sequence(self):
        for rope in (None, RotaryTable(8, 10000, 32, 32, [1.] * 4, [1.] * 4, 32)):
            stack = TransformerStack(32, 64, 2, 4, 2, 8, 1e-5, rope=rope)
            tokens = torch.randn(2, 11, 32)
            tokens[1, :8] = tokens[0, :8]
            expected, _ = stack(tokens)
            _, voice = stack(tokens[:1, :3])
            past = tuple(torch.stack(layers) for layers in zip(*voice))
            prompt, kvs = stack(tokens[:1, 3:8], past_kvs=past, pos_offset=3)
            torch.testing.assert_close(prompt, expected[:1, 3:8])
            keys, values = _allocate_cache(kvs, 2, 14)
            for cache in keys + values:
                cache[:, :, 8:].fill_(float("nan"))
            for pos in range(8, 11):
                step = stack.step(tokens[:, pos:pos + 1], keys, values, pos)
                torch.testing.assert_close(step, expected[:, pos:pos + 1])


if __name__ == "__main__":
    unittest.main()
