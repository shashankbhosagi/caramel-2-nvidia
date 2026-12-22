# Caramel-2 for NVIDIA GPUs

![Caramel-2](cover.png)

This PyTorch port runs [Cloudy's Caramel-2](https://cloudy.so/caramel) locally on NVIDIA CUDA, with a CPU fallback. It uses the original [1.1B-parameter model, tokenizer, vocoder and voice files](https://huggingface.co/naklecha/caramel-2) directly. Once downloaded, speech synthesis works offline.

Choose between two English voices and six tones, generate a mastered 48 kHz mono WAV, or stream audio as it is produced.

## Set up on Linux

Run these commands from the root of this checkout. The tested setup uses Python 3.12, `uv`, an NVIDIA driver that supports the CUDA 12.8 PyTorch build, and FFmpeg with libopus. FFmpeg is optional for the voice conditioning pass. Allow about 10 GiB for the environment and weights, plus download cache space.

```bash
nvidia-smi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cu128 -r requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

For a CPU-only installation, use `--torch-backend cpu` and skip the GPU checks. Keep all five model files together in `weights/` or at the repository root.

## Generate speech

```bash
.venv/bin/python caramel.py --device cuda --best-of 1 -o hello.wav "Hello there. This is my voice running on your laptop."
.venv/bin/python caramel.py --voice caramel-2-male --tone happy "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone thinking --seed 42 "I, um... <p:500> I think so."
```

The first command writes `generations/hello.wav`. An absolute output path overrides that directory. Run `.venv/bin/python caramel.py --help` for all options.

| Control | Values |
| --- | --- |
| Voice | `--voice caramel-2-female` (default) or `--voice caramel-2-male` |
| Tone | `--tone normal` (default), `thinking`, `happy`, `excited`, `serious` or `shout` |
| Pauses | `<p:200>`, `<p:500>` or `<p:900>` suggest short, medium or long pauses. Timing varies. |
| Take | `--seed 697` by default. Different runtimes and precisions may produce different audio for the same seed. |
| Candidates | `--best-of 4` generates four takes in parallel and selects one. Use `1`, `2` or `3` for less work. |
| Flow steps | `--steps 16` by default. Try `--steps 10 --best-of 1` for fast previews. |
| Guidance | `--schedule cosine125_180` (default), `cosine130_185`, `linear120_185` or `flat125` |

Use short passages and spell out numbers. Check names, codes and long lines by ear. Lower step counts can miss words. The model can produce laughter or breaths from context.

## Use the browser

```bash
.venv/bin/python web.py --device cuda
```

Open [127.0.0.1:7860](http://127.0.0.1:7860). The page shows the active device and precision. The server loads the model once, queues requests on one worker, and saves results in `generations/`. Stop it with Ctrl+C.

## Use Python

```python
import soundfile as sf
from caramel import CaramelEngine, SAMPLE_RATE

engine = CaramelEngine(device="cuda")
path, seconds, elapsed = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female", style="happy", best_of=1,
)

with sf.SoundFile("stream.wav", "w", SAMPLE_RATE, 1, subtype="PCM_24") as wav:
    for samples in engine.stream("Here comes the next line.", voice="caramel-2-male"):
        wav.write(samples)
```

Reuse the engine for successive lines. Process one request at a time per engine because CUDA graphs share buffers. The stream yields mono float32 NumPy arrays of up to 320 ms each. It uses a single seven-step take and skips ranking and final loudness mastering.

## Runtime and tuning

The CLI, web server and benchmark accept the same runtime options.

- `--device auto` uses CUDA when available and CPU otherwise. Use `--device cuda` to require GPU execution. If it fails, check `nvidia-smi` and the PyTorch device check above. A container also needs access to the NVIDIA devices.
- `--dtype auto` uses native BF16 on supported GPUs, FP16 on other CUDA GPUs, and FP32 on CPU. Override with `bfloat16`, `float16` or `float32`. The vocoder always uses FP32.
- `--no-cuda-graphs` runs the denoising steps eagerly if graph capture causes trouble. In Python pass `cuda_graphs=False`.
- For limited VRAM use `--best-of 1` and shorter passages. The CPU fallback is slower. The command-line tools cap PyTorch threads at six unless you set `OMP_NUM_THREADS` or `MKL_NUM_THREADS`.

The acoustic model fuses the query/key/value and feed-forward input projections while loading the checkpoint. It uses PyTorch scaled dot-product attention, shares the prompt computation across candidates, and updates preallocated key/value caches in place. CUDA graphs replay the flow estimator for each denoising step. The vocoder carries convolution history between chunks to bound memory on longer lines.

## Measured performance

Tested on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Arch Linux, PyTorch 2.11.0+cu128 and BF16. The input was “Hello there. This is my voice running on your laptop.” Times are medians of three runs per setting after one warm-up. File generation includes decoding, ranking where applicable, mastering and WAV output. Model loading is separate.

| Mode | Audio | With CUDA graphs | Without graphs |
| --- | ---: | ---: | ---: |
| Four takes, 16 steps (default) | 3.36 s | 2.291 s | 2.395 s |
| One take, 16 steps | 3.04 s | 1.029 s | 1.078 s |
| One take, 10 steps | 3.04 s | 0.752 s | 0.783 s |
| Streaming, 7 steps | 3.04 s | 0.516 s | 0.535 s |

The first streamed chunk arrived in a median of 60 ms with a warm engine. Peak allocated PyTorch GPU memory was 2.39 GiB in this benchmark. Driver overhead, reserved memory, text length and other processes can increase total GPU memory use. Power limits and clock speeds affect timing.

```bash
.venv/bin/python benchmark.py --device cuda
.venv/bin/python benchmark.py --device cuda --no-cuda-graphs
.venv/bin/python -m unittest discover -s tests -v
```

Unit tests use small synthetic tensors. The two integration tests also run when CUDA and the model checkpoint are available. They check graph replay against eager inference, generation with the original weights, and streaming. The benchmark accepts `--runs` and `--text` and uses temporary WAV files.

## License and credit

This repository adapts the original Caramel-2 inference code by [Cloudy](https://cloudy.so) for PyTorch and NVIDIA CUDA. Caramel-2 was distilled from VoxCPM2 by OpenBMB. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache 2.0 terms and attribution.
