"""PyTorch acoustic model for the original Caramel-2 safetensors checkpoint."""

import copy
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

KV = tuple[Tensor, Tensor]
VRAM_MODES = ("default", "balanced", "low", "minimal")


class RotaryTable(nn.Module):
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: list[float], long_factor: list[float], cache_len: int):
        super().__init__()
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        # from_numpy keeps these buffers materialized even during construction on meta.
        self.register_buffer("cos", torch.from_numpy(np.cos(angles) * factor), persistent=False)
        self.register_buffer("sin", torch.from_numpy(np.sin(angles) * factor), persistent=False)

    def slice(self, length: int, offset: int = 0) -> KV:
        return self.cos[offset:offset + length], self.sin[offset:offset + length]


def _apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> KV:
    # Rotate both projections in float32, even for a half precision model.
    x = torch.cat((q, k), dim=1).float()
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    y = torch.addcmul(x * cos, rotated, sin).to(q.dtype)
    return y.split((q.size(1), k.size(1)), dim=1)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def forward(self, x: Tensor, rope: Optional[KV], causal: bool, past_kv: Optional[KV] = None,
                mask: Optional[Tensor] = None, pos: Optional[int] = None):
        batch, length, _ = x.shape
        q, k, v = self.qkv_proj(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if pos is not None:
            # Only touch the new token. SDPA sees the populated prefix, never unused slots.
            kc, vc = past_kv
            kc[:, :, pos:pos + 1].copy_(k)
            vc[:, :, pos:pos + 1].copy_(v)
            k, v = kc[:, :, :pos + 1], vc[:, :, :pos + 1]
        elif past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=self.heads != self.kv_heads,
        )
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, self.q_dim)), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

    def forward(self, x: Tensor, rope: Optional[KV], causal: bool, past_kv: Optional[KV],
                mask: Optional[Tensor] = None, pos: Optional[int] = None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv, mask, pos)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)
        )
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._rope = rope

    def forward(self, x: Tensor, causal: bool = True, past_kvs: Optional[KV] = None, pos_offset: int = 0):
        length = x.size(1)
        rope = self._rope.slice(length, pos_offset) if self._rope is not None else None
        mask = None
        if causal and past_kvs is not None:
            # SDPA's is_causal aligns non-square masks at the upper left. Every
            # prompt token must also attend to the complete voice prefix.
            prefix = past_kvs[0].size(-2)
            if x.is_cuda:
                # This bias keeps Flash Attention available for grouped queries.
                from torch.nn.attention.bias import causal_lower_right
                mask = causal_lower_right(length, prefix + length)
            else:
                mask = torch.ones(length, prefix + length, device=x.device, dtype=torch.bool).tril_(prefix)
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal and mask is None, past, mask)
            if causal:
                kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x: Tensor, kcs: Sequence[Tensor], vcs: Sequence[Tensor], pos: int) -> Tensor:
        """Append one token to each layer's preallocated KV cache."""
        rope = self._rope.slice(1, pos) if self._rope is not None else None
        for i, layer in enumerate(self.layers):
            x, _ = layer(x, rope, False, (kcs[i], vcs[i]), pos=pos)
        return self.norm(x)


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, h))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, patches, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.expand(batch, length, 1, -1)
        seq = torch.cat((cls, h), dim=2).reshape(batch * length, patches + 1, -1)
        out, _ = self.encoder(seq, causal=False)
        return out[:, 0, :].reshape(batch, length, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def time_table(self, t_span: np.ndarray) -> Tensor:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        # The last time point is zero, also used for the delta-time conditioning.
        ang = 1000.0 * t_span[:, None] * freq
        emb = torch.from_numpy(np.concatenate((np.sin(ang), np.cos(ang)), axis=-1)).to(self.in_proj.weight)
        table = self.time_mlp(emb[:-1]) + self.delta_time_mlp(emb[-1:])
        return table[:, None, None, :]

    def velocity(self, x: Tensor, both_mu: Tensor, t_emb: Tensor, both_cond: Tensor) -> Tensor:
        xp = self.in_proj(x)
        time = t_emb.expand(both_mu.size(0), 1, -1)
        seq = torch.cat((both_mu, time, both_cond, torch.cat((xp, xp), dim=0)), dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, -x.size(1):])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"])
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        # The encoder and estimator may live on different devices.
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"],
                                         copy.deepcopy(local_rope), cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path, device: torch.device, dtype: torch.dtype, *,
                        vram_mode: str = "default") -> None:
        """Load directly to the final devices, including during projection fusion."""
        if vram_mode not in VRAM_MODES:
            raise ValueError(f"Unknown VRAM mode {vram_mode!r}. Choose from {', '.join(VRAM_MODES)}.")
        if device.type != "cuda" and vram_mode != "default":
            raise ValueError("VRAM offloading requires CUDA. Use the default mode for CPU inference.")
        raw = {k.removeprefix("feat_decoder."): v for k, v in load_file(path).items()}

        def take(key: str) -> Tensor:
            tensor = raw.pop(key)
            if vram_mode != "default" and key == "base_lm.embed_tokens.weight":
                # Keep the original memory-mapped table. Only the selected rows are transferred.
                return tensor
            if vram_mode in ("low", "minimal"):
                on_gpu = key.startswith("estimator.") or (vram_mode == "low" and key.startswith("feat_encoder."))
                if not on_gpu:
                    return tensor.float()
            return tensor.to(device=device, dtype=dtype)

        fused = {}
        for key in self.state_dict():
            if key.endswith(".self_attn.qkv_proj.weight"):
                prefix = key.removesuffix("qkv_proj.weight")
                parts = [take(prefix + p + "_proj.weight") for p in ("q", "k", "v")]
                fused[key] = torch.cat(parts, dim=0)
            elif key.endswith(".mlp.gate_up_proj.weight"):
                prefix = key.removesuffix("gate_up_proj.weight")
                parts = [take(prefix + p + "_proj.weight") for p in ("gate", "up")]
                fused[key] = torch.cat(parts, dim=0)
            else:
                fused[key] = take(key)
        if raw:
            raise ValueError(f"Unexpected acoustic checkpoint keys: {list(raw)}")
        self.load_state_dict(fused, strict=True, assign=True)
        # Rotary tables are non-persistent FP32 buffers, absent from the checkpoint.
        for stack in (self.base_lm, self.residual_lm, self.feat_encoder.encoder, self.estimator.decoder):
            if stack._rope is not None:
                stack._rope.to(device=stack.norm.weight.device)
        self.requires_grad_(False).eval()
