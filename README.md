# Run Caramel-2 on your laptop

Turn English text into speech with two voices and six tones. This PyTorch port of [Cloudy's Caramel-2](https://cloudy.so/caramel) runs on an NVIDIA GPU or your CPU. You can use a local browser interface, save 48 kHz mono WAV files from the terminal, or stream audio from Python.

**Already set up?** Open a terminal in the project folder, run `.venv/bin/python web.py`, and visit [http://127.0.0.1:7860](http://127.0.0.1:7860).

![Caramel-2](cover.png)

## 1. Check your laptop

These commands are for **Linux**. The NVIDIA setup was tested on Arch Linux with an RTX 4060 Laptop GPU (8 GB), Python 3.12 and PyTorch 2.11 with CUDA 12.8.

- Allow about **10 GiB of free disk space** for the Python environment and model, plus extra room for the download cache.
- You need an internet connection for setup. Once the files are on your laptop, generation works offline.
- Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. uv can install Python 3.12 for you. FFmpeg with libopus is optional for the final voice conditioning pass.

Check your tools in a terminal.

```bash
git --version
uv --version
nvidia-smi
```

If `nvidia-smi` lists your GPU, use the **NVIDIA** instructions below. You need a driver compatible with CUDA 12.8. If you have an NVIDIA GPU but the check fails, install or update the driver through your Linux distribution. You can also choose **CPU only** to get started without CUDA. Generation will be slower.

## 2. Get the NVIDIA port and install Python packages

If you already have this repository, open its folder and skip the first two commands.

```bash
git clone https://github.com/shashankbhosagi/caramel-2-nvidia.git
cd caramel-2-nvidia
uv venv --python 3.12 .venv
```

Run all remaining commands from this folder. The commands use the project's own Python environment, so you can leave your system Python alone.

### NVIDIA

```bash
uv pip install --python .venv/bin/python --torch-backend cu128 -r requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

The second command should print your PyTorch version and GPU name. If it does, continue to step 3.

### CPU only

```bash
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt
```

## 3. Download the model once

This downloads about 2.4 GB from [Hugging Face](https://huggingface.co/naklecha/caramel-2). Both voices are included.

```bash
.venv/bin/hf download naklecha/caramel-2 \
  config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors \
  --local-dir weights
```

Run `ls -lh weights/` to check that all five files are present. If the download stops partway through, rerun the same command.

## 4. Make your first recording

### In your browser

```bash
.venv/bin/python web.py
```

1. Wait for the terminal to say **Ready**. Leave it open while you use the app.
2. Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Check the device shown at the top. `CUDA` means the GPU is active.
3. Type a short sentence, choose a voice and tone, then click **Generate**.
4. Play the recording under **Generations**. The WAV file is also in the `generations/` folder.

Press **Ctrl+C** in the terminal to stop the server and release its memory. Next time, just start `web.py` again.

### From the terminal

You can also generate a file directly. Stop the web server first if you have limited GPU memory, since each process loads its own model.

```bash
.venv/bin/python caramel.py --best-of 1 -o hello.wav "Hello there. This is my voice running on your laptop."
```

Open `generations/hello.wav` in your audio player. Both the web app and the terminal automatically choose CUDA when available and fall back to CPU. Add `--device cuda` to require the GPU or `--device cpu` to keep the GPU free.

## 5. Try different voices and settings

```bash
.venv/bin/python caramel.py --voice caramel-2-male --tone happy "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone thinking --seed 42 "I, um... <p:500> I think so."
```

| What you want | What to use |
| --- | --- |
| Switch voices | `--voice caramel-2-female` (default) or `--voice caramel-2-male` |
| Change delivery | `--tone normal` (default), `thinking`, `happy`, `excited`, `serious` or `shout` |
| Add a pause | Put `<p:200>`, `<p:500>` or `<p:900>` inside the quoted text. The timing is approximate. |
| Try another take | Change `--seed`. The default is `697`. |
| Get a quick preview | Use `--best-of 1 --steps 10`. Fewer steps can cause missed words. |
| Select the cleanest take | The defaults are `--best-of 4 --steps 16`. You can choose one to four takes. |
| Choose a file name | Use `-o story.wav` for `generations/story.wav` or provide an absolute path. |

For longer scripts, generate a few sentences at a time. Spell out numbers and listen back to names and codes. Run `.venv/bin/python caramel.py --help` for all options.

## Share your GPU with another model

If you're running a local language model alongside Caramel, start with **low** mode. It moves both language models inside Caramel and their caches into system RAM. Use **minimal** if the GPU is still short on memory.

```bash
.venv/bin/python web.py --device cuda --vram-mode low
```

For a single recording with the smallest CUDA footprint, run this instead.

```bash
.venv/bin/python caramel.py --device cuda --vram-mode minimal --best-of 1 "Can you hear me?"
```

| VRAM mode | When to choose it | Observed GPU memory | Time for 3.04 s of speech |
| --- | --- | ---: | ---: |
| `default` | You have plenty of GPU memory | 2,686 MiB | 1.03 s |
| `balanced` | You need a little more room without much slowdown | 2,398 MiB | 1.03 s |
| `low` | You're sharing the GPU with another model | 1,372 MiB | 1.65 s |
| `minimal` | You want to leave most GPU memory free | 642 MiB | 2.30 s |

These figures come from the RTX 4060 laptop. Actual usage depends on your hardware and input. Each mode ran in a fresh process with one take, 16 steps and the sentence from step 4. Memory is the highest process usage sampled by `nvidia-smi`. Times are medians of three warm runs, excluding model loading.

Both `low` and `minimal` also worked while another process held 5 GiB of GPU memory. An actively running second model can slow generation. Allow several extra GiB of system RAM for these modes. For CPU-only use, omit `--vram-mode`.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| The terminal can't find `.venv/bin/python` | Run `ls caramel.py requirements.txt` to check you're in the project folder. If the environment is missing, repeat step 2. |
| The app shows CPU when you expected CUDA | Repeat both GPU checks in steps 1 and 2. If you installed CPU-only PyTorch, create a fresh environment with the NVIDIA build. |
| The model or tokenizer is missing | Check `weights/` for the five files in step 3 and repeat the download. |
| CUDA runs out of memory | Stop duplicate servers, restart with `--vram-mode low` or `minimal`, and use one take. In the browser, open **Sampling options** and set **Best of** to **1**. |
| CUDA graph capture fails | Restart with `--no-cuda-graphs`. |
| Port 7860 is busy | Run `.venv/bin/python web.py --port 7861` and open [http://127.0.0.1:7861](http://127.0.0.1:7861). |

## Use Caramel in a Python project

Save this as `demo.py` next to `caramel.py` and run `.venv/bin/python demo.py`. It saves one mastered recording in `generations/` and writes streamed audio to `stream.wav` in the current folder.

```python
import soundfile as sf
from caramel import CaramelEngine, SAMPLE_RATE

engine = CaramelEngine()
path, seconds, elapsed = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female", style="happy", best_of=1,
)
print(path, seconds, elapsed)

with sf.SoundFile("stream.wav", "w", SAMPLE_RATE, 1, subtype="PCM_24") as wav:
    for samples in engine.stream("Here comes the next line.", voice="caramel-2-male"):
        wav.write(samples)
```

Reuse one engine for successive lines and run one request at a time. For shared GPU use, initialize it with `CaramelEngine(device="cuda", vram_mode="low")`. Streaming yields mono float32 NumPy arrays of up to 320 ms each. It uses one seven-step take and skips ranking and final loudness mastering.

## Measure performance on your laptop

```bash
.venv/bin/python benchmark.py --device cuda --best-of 1
.venv/bin/python benchmark.py --device cuda --vram-mode low --best-of 1
.venv/bin/python -m unittest discover -s tests -v
```

Omit `--best-of 1` to measure four takes, fast previews and streaming too. Use `--device cpu` for a CPU benchmark. The benchmark writes temporary files and reports PyTorch memory separately from driver overhead. CUDA integration tests run when both CUDA and the checkpoint are available.

## License and credit

This repository adapts [Cloudy's Caramel-2](https://cloudy.so/caramel) for PyTorch and NVIDIA CUDA. Caramel-2 was distilled from VoxCPM2 by OpenBMB. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache 2.0 terms and attribution.
