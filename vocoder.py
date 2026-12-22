"""FP32 Caramel-2 waveform decoder with causal streaming state."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return torch.addcdiv(x, (x * a).sin_().square_(), a + 1e-9)


class CaramelVocoder:
    def __init__(self, path: Path, rates: list[int], device: torch.device, *, small_chunks: bool = False):
        self.device = torch.device(device)
        self.chunk_frames = 32 if small_chunks or self.device.type == "cpu" else 128
        self.rates = rates
        self.weights = {}
        for name, tensor in load_file(path).items():
            # Checkpoint kernels are [out, time, in]. PyTorch convolutions use
            # [out, in, time], or [in, out, time] for transposed convolutions.
            if name.endswith(".up_w"):
                tensor = tensor.permute(2, 0, 1)
            elif tensor.ndim == 3:
                # Also converts channel-wise parameters from [1, 1, C] to [1, C, 1].
                tensor = tensor.transpose(1, 2)
            elif name.endswith(".up_b"):
                tensor = tensor.view(1, -1, 1)
            self.weights[name] = tensor.contiguous().to(device, torch.float32)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, state: dict | None = None) -> np.ndarray:
        """Decode one [1, frames, channels] utterance, or reuse state for live chunks."""
        # Limit peak activation memory for long utterances. Each frame expands
        # to 1,920 samples. The same history handles internal and live chunks.
        frames = self.chunk_frames
        if latents.shape[1] > frames:
            if state is None:
                state = {}
            return np.concatenate([self._decode_chunk(chunk, state) for chunk in latents.split(frames, dim=1)])
        return self._decode_chunk(latents, state)

    def _decode_chunk(self, latents: torch.Tensor, state: dict | None) -> np.ndarray:
        w = self.weights

        def causal(key, x, weight, bias, groups=1, dilation=1):
            pad = (weight.shape[-1] - 1) * dilation
            if state is not None and key in state:
                x = torch.cat((state[key], x), dim=-1)
            else:
                x = F.pad(x, (pad, 0))
            if state is not None:
                # Copy the history so a tiny slice cannot retain a whole chunk.
                state[key] = x[..., -pad:].clone()
            return F.conv1d(x, weight, bias, dilation=dilation, groups=groups)

        x = latents.to(self.device, torch.float32).transpose(1, 2)
        x = causal("in", x, w["in0.w"], w["in0.b"], groups=x.shape[1])
        x = F.conv1d(x, w["in1.w"], w["in1.b"])
        for i, stride in enumerate(self.rates):
            block = f"b{i}"
            x = torch.addcmul(w[f"{block}.sr_bias"], x, w[f"{block}.sr_scale"])
            x = _snake(x, w[f"{block}.up_a"])
            x = F.conv_transpose1d(x, w[f"{block}.up_w"], stride=stride)
            if state is not None:
                # Kernels span two strides. Add the previous overlap before
                # bias and nonlinearities, then carry the new tail forward.
                if block in state:
                    x[..., :stride].add_(state[block])
                state[block] = x[..., -stride:].clone()
            x = x[..., :-stride] + w[f"{block}.up_b"]
            for j, dilation in enumerate((1, 3, 9)):
                unit = f"{block}.r{j}"
                y = _snake(x, w[f"{unit}.a0"])
                y = causal(unit, y, w[f"{unit}.w1"], w[f"{unit}.b1"], x.shape[1], dilation)
                y = _snake(y, w[f"{unit}.a2"])
                x.add_(F.conv1d(y, w[f"{unit}.w3"], w[f"{unit}.b3"]))
        x = causal("out", _snake(x, w["out.a"]), w["out.w"], w["out.b"])
        return x[0, 0].tanh_().cpu().numpy()
