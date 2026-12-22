"""End-to-end smoke tests for a CUDA machine with the downloaded checkpoint."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from caramel import CaramelEngine, SAMPLE_RATE, VOICES, WEIGHTS


@unittest.skipUnless(torch.cuda.is_available() and (WEIGHTS / "model.safetensors").is_file(),
                     "requires CUDA and the Caramel-2 checkpoint")
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = CaramelEngine(device="cuda")

    @classmethod
    def tearDownClass(cls):
        del cls.engine

    def check_audio(self, audio):
        self.assertEqual(audio.ndim, 1)
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(np.max(np.abs(audio)), 0.001)
        self.assertLessEqual(np.max(np.abs(audio)), 1.0)

    def test_voices_and_streaming(self):
        with tempfile.TemporaryDirectory() as directory:
            path, duration, _ = self.engine.generate(
                "The sun is shining, and the sky is blue.", voice=VOICES[1], style="happy",
                output=Path(directory) / "test.wav",
            )
            audio, rate = sf.read(path)
            self.assertEqual(rate, SAMPLE_RATE)
            self.assertAlmostEqual(len(audio) / rate, duration)
            self.check_audio(audio)
        chunks = list(self.engine.stream("Hello there. This is my voice running on your laptop."))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len(chunks[0]), int(0.32 * SAMPLE_RATE))
        self.check_audio(np.concatenate(chunks))

    @torch.inference_mode()
    def test_graph_replay_matches_eager(self):
        # Run the same noise through two schedules, reusing an existing graph.
        engine = self.engine
        lm, res, _, _, _, _ = engine._prepare_prefix("Hello.", VOICES[0], "normal", "flat125", 1)
        noise = torch.randn((1, engine.patch_size, engine.feat_dim), device="cuda", dtype=engine.dtype)
        previous = torch.zeros_like(noise)
        for steps, name in ((7, "flat125"), (10, "linear120_185")):
            schedule = engine._get_schedule(steps, name)
            try:
                engine.cuda_graphs = False
                eager = engine._denoise(noise, lm, res, previous, schedule)
            finally:
                engine.cuda_graphs = True
            replay = engine._denoise(noise, lm, res, previous, schedule)
            torch.testing.assert_close(replay, eager)


@unittest.skipUnless(torch.cuda.is_available() and (WEIGHTS / "model.safetensors").is_file(),
                     "requires CUDA and the Caramel-2 checkpoint")
class VramTests(unittest.TestCase):
    def test_offloaded_inference(self):
        for mode in ("balanced", "low", "minimal"):
            with self.subTest(mode=mode):
                self.check_profile(mode)

    @torch.inference_mode()
    def check_profile(self, mode):
        engine = CaramelEngine(device="cuda", vram_mode=mode)
        model = engine.model
        lm = "cuda" if mode == "balanced" else "cpu"
        local = "cpu" if mode == "minimal" else "cuda"
        self.assertEqual(model.base_lm.embed_tokens.weight.device.type, "cpu")
        self.assertEqual(model.base_lm.norm.weight.device.type, lm)
        self.assertEqual(model.residual_lm.norm.weight.device.type, lm)
        self.assertEqual(engine.voices[VOICES[0]]["bk"].device.type, lm)
        self.assertEqual(model.feat_encoder.in_proj.weight.device.type, local)
        self.assertEqual(engine.vocoder.device.type, local)
        self.assertEqual(model.estimator.in_proj.weight.device.type, "cuda")
        self.assertEqual(engine.vocoder.chunk_frames, 32)
        chunks = list(engine.stream("Hello there."))
        audio = np.concatenate(chunks)
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(np.max(np.abs(audio)), 0.001)
