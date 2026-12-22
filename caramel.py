"""Caramel-2: text to speech with PyTorch on NVIDIA CUDA or CPU."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import ndimage, signal
from tokenizers import Tokenizer

from backbone import CaramelAcousticModel, VRAM_MODES
from vocoder import CaramelVocoder

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        enc = subprocess.check_output(
            ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                        "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
            input=(y * scale).astype("<f4").tobytes(),
        )
        dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"], input=enc)
        y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


def _runtime(device: str, dtype: str) -> Tuple[torch.device, torch.dtype]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cuda", "cpu"):
        raise ValueError("device must be auto, cuda or cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check nvidia-smi and the PyTorch CUDA build, or use --device cpu.")
    native_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    if dtype == "auto":
        dtype = "float32" if device == "cpu" else ("bfloat16" if native_bf16 else "float16")
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("dtype must be auto, float32, float16 or bfloat16")
    if dtype == "bfloat16" and device == "cuda" and not native_bf16:
        raise ValueError("This GPU lacks native bfloat16 support. Use --dtype auto.")
    return torch.device(device), getattr(torch, dtype)


def _flow_step(estimator, x, mu, cond, time_emb, weight, dt):
    pos, neg = estimator.velocity(x, mu, time_emb, cond).chunk(2)
    # Reductions and guidance scaling need FP32 even with half-precision projections.
    pf, nf = pos.float(), neg.float()
    scale = (pf * nf).sum((1, 2), keepdim=True) / ((nf * nf).sum((1, 2), keepdim=True) + 1e-8)
    base = neg * scale.to(pos.dtype)
    guided = base + (weight * (pos - base).float()).to(pos.dtype)
    return x - dt.to(x.dtype) * guided


class _FlowGraph:
    """Replay one denoising step at fixed addresses, independent of text and schedule."""

    def __init__(self, estimator, x, mu, cond, time_emb, weight, dt):
        self.x, self.mu, self.cond = x.clone(), mu.clone(), cond.clone()
        self.params = (time_emb.clone(), weight.clone(), dt.clone())
        args = (estimator, self.x, self.mu, self.cond, *self.params)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _flow_step(*args)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.x.copy_(_flow_step(*args))

    def run(self, x, mu, cond, schedule):
        self.x.copy_(x)
        self.mu.copy_(mu)
        self.cond.copy_(cond)
        for row in schedule:
            for buf, value in zip(self.params, row):
                buf.copy_(value)
            self.graph.replay()
        # The next patch will reuse the graph's storage.
        return self.x.clone()


def _allocate_cache(kvs, batch: int, capacity: int):
    """Broadcast the shared voice/text prefix once. Only initialized positions are read."""
    def allocate(tensor):
        _, heads, length, dim = tensor.shape
        cache = tensor.new_empty((batch, heads, capacity, dim))
        cache[:, :, :length].copy_(tensor)
        return cache

    return [allocate(k) for k, _ in kvs], [allocate(v) for _, v in kvs]


class CaramelEngine:
    """Reusable inference engine. Run one request at a time per engine."""

    def __init__(self, weights_dir: Path = WEIGHTS, *, device: str = "auto",
                 dtype: str = "auto", cuda_graphs: bool = True, vram_mode: str = "default"):
        self.device, self.dtype = _runtime(device, dtype)
        self.cuda_graphs = cuda_graphs and self.device.type == "cuda"
        self.vram_mode = vram_mode
        weights_dir = Path(weights_dir)
        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        # Allocate only the checkpoint tensors, without random initialization or a second model copy.
        with torch.device("meta"):
            self.model = CaramelAcousticModel(self.cfg)
        self.model.load_checkpoint(weights_dir / "model.safetensors", self.device, self.dtype, vram_mode=vram_mode)
        vocoder_device = torch.device("cpu") if vram_mode == "minimal" else self.device
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"],
                                      vocoder_device, small_chunks=vram_mode != "default")
        raw = load_file(weights_dir / "voices.safetensors")
        self.voices = {}
        for voice in VOICES:
            self.voices[voice] = {
                key: raw[f"{voice}.{key}"].to(self.model.base_lm.norm.weight) for key in ("bk", "bv", "rk", "rv")
            }
            self.voices[voice]["vec"] = raw[f"{voice}.vec"].float().numpy()

        self._graphs: Dict[int, _FlowGraph] = {}
        self._schedules = {}

    def _get_schedule(self, steps: int, schedule: str):
        key = (steps, schedule)
        if key not in self._schedules:
            t, weights, zero = _guidance_schedule(steps, schedule)
            embs = self.model.estimator.time_table(t)
            ws = torch.as_tensor(weights, device=self.device)
            dts = torch.as_tensor(t[:-1] - t[1:], device=self.device, dtype=self.dtype)
            self._schedules[key] = list(zip(embs[zero:], ws[zero:], dts[zero:]))
        return self._schedules[key]

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str, batch: int):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")
        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        prompt = f"({STYLES[style]}){text}" if STYLES[style] else text
        ids = self.tokenizer.encode(prompt) + [AUDIO_START_ID]
        v = self.voices[voice]
        offset = v["bk"].shape[3]
        prefix_len = offset + len(ids)
        cap = min(4096, 6 * (len(ids) - 1) + 10, self.max_length - prefix_len - 1)
        if cap < 4:
            raise ValueError("Text exceeds the model context. Split it into shorter passages.")

        m = self.model
        tokens = torch.tensor([ids], device=m.base_lm.embed_tokens.weight.device)
        embeddings = m.base_lm.embed_tokens(tokens).to(m.base_lm.norm.weight)
        enc, base_kvs = m.base_lm(embeddings, past_kvs=(v["bk"], v["bv"]), pos_offset=offset)
        res_in = m.fusion_concat_proj(torch.cat((enc, torch.zeros_like(enc)), dim=-1))
        res, res_kvs = m.residual_lm(res_in, past_kvs=(v["rk"], v["rv"]), pos_offset=offset)
        base_cache = _allocate_cache(base_kvs, batch, prefix_len + cap)
        res_cache = _allocate_cache(res_kvs, batch, prefix_len + cap)
        return (enc[:, -1].expand(batch, -1), res[:, -1].expand(batch, -1),
                base_cache, res_cache, prefix_len, cap)

    def _denoise(self, noise, lm_h, res_h, previous, schedule):
        m = self.model
        batch = noise.shape[0]
        mu = torch.stack((m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)), dim=1)
        mu = mu.to(noise)
        mu = torch.cat((mu, torch.zeros_like(mu)))
        cond = m.estimator.cond_proj(previous).repeat(2, 1, 1)
        if self.cuda_graphs:
            if batch not in self._graphs:
                self._graphs[batch] = _FlowGraph(m.estimator, noise, mu, cond, *schedule[0])
            return self._graphs[batch].run(noise, mu, cond, schedule)
        x = noise
        for row in schedule:
            x = _flow_step(m.estimator, x, mu, cond, *row)
        return x

    @torch.inference_mode()
    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str,
                 schedule: str, batch: int = 1):
        """Generate a batch in lockstep, yielding each patch and the stop lengths so far."""
        lm_h, res_h, base_cache, res_cache, prefix_len, cap = self._prepare_prefix(
            text, voice, style, schedule, batch
        )
        m = self.model
        rows = self._get_schedule(steps, schedule)
        # One local generator per take keeps other requests and global RNG state independent.
        noise = torch.stack([
            torch.randn((cap, self.patch_size, self.feat_dim), device=self.device, dtype=self.dtype,
                        generator=torch.Generator(device=self.device).manual_seed((seed + k) % (2**64)))
            for k in range(batch)
        ], dim=1)
        previous = torch.zeros_like(noise[0])
        finished = {}
        limit = cap
        for i in range(cap):
            pred = self._denoise(noise[i], lm_h, res_h, previous, rows)
            stops = m.stop_head(F.silu(m.stop_proj(lm_h))).argmax(dim=-1)
            features = m.feat_encoder(pred[:, None].to(m.feat_encoder.in_proj.weight))
            emb = m.enc_to_lm_proj(features.to(m.enc_to_lm_proj.weight))
            pos = prefix_len + i
            lm = m.fsq_layer(m.base_lm.step(emb, *base_cache, pos))
            res_in = m.fusion_concat_proj(torch.cat((lm, emb), dim=-1))
            res = m.residual_lm.step(res_in, *res_cache, pos)
            lm_h, res_h, previous = lm[:, 0], res[:, 0], pred

            if i > 2:
                for k, stop in enumerate(stops.tolist()):
                    if stop and k not in finished:
                        finished[k] = i + 1
                        if len(finished) >= (batch + 1) // 2:
                            limit = int(np.median(list(finished.values())) * 1.35) + 4
            yield pred, finished.copy()
            if len(finished) == batch or i + 1 >= limit:
                break

    @torch.inference_mode()
    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state, pending = {}, []
        for patch, _ in self._patches(text, voice, 697, 7, "normal", "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:
                yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    @torch.inference_mode()
    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                 output: Optional[Path] = None, best_of: int = 4) -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        if best_of not in (1, 2, 3, 4):
            raise ValueError("best_of must be between 1 and 4.")
        t0 = time.perf_counter()
        seq = []
        for patch, finished in self._patches(text, voice, seed, steps, style, schedule, best_of):
            seq.append(patch)
        patches = torch.cat(seq, dim=1)
        decoded = []
        for k in range(best_of):
            length = finished.get(k, len(seq)) * self.patch_size
            take = patches[k:k + 1, :length]
            wav = self.vocoder.decode(take)
            if not np.isfinite(wav).all():
                raise RuntimeError("Non-finite audio. Try --dtype float32.")
            decoded.append((take.float().cpu().numpy(), wav, k in finished))
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed


def add_runtime_args(parser: argparse.ArgumentParser):
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Use NVIDIA CUDA when available, otherwise CPU.")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto",
                        help="Acoustic model precision. Auto uses native BF16 or FP16 on CUDA, FP32 on CPU.")
    parser.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false",
                        help="Run the flow estimator eagerly without CUDA graph capture.")
    parser.add_argument("--vram-mode", choices=VRAM_MODES, default="default",
                        help="CUDA memory savings: balanced offloads embeddings, low also offloads language "
                             "models, minimal keeps only the flow estimator on GPU.")


def engine_from_args(args: argparse.Namespace) -> CaramelEngine:
    # The small per-token operations slow down with excessive CPU worker threads.
    # Keep this process-wide setting out of the library API.
    if not (os.getenv("OMP_NUM_THREADS") or os.getenv("MKL_NUM_THREADS")):
        torch.set_num_threads(min(6, torch.get_num_threads()))
    return CaramelEngine(device=args.device, dtype=args.dtype, cuda_graphs=args.cuda_graphs,
                         vram_mode=args.vram_mode)


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 speech synthesis on NVIDIA CUDA or CPU.")
    add_runtime_args(parser)
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--steps", type=int, default=16, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4),
                        help="Parallel candidates to generate and auto-select from (default: 4).")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("there is no text to speak")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")

    try:
        engine = engine_from_args(args)
        print(f"Running on {engine.device} ({engine.dtype}, VRAM mode {engine.vram_mode})", flush=True)
        path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, steps=args.steps,
                                                  style=args.tone, schedule=args.schedule, output=args.output,
                                                  best_of=args.best_of)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
