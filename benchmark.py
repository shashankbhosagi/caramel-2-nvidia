"""Measure warm file generation and streaming on the local Caramel-2 installation."""

import argparse
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from caramel import SAMPLE_RATE, add_runtime_args, engine_from_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions after one warm-up per setting.")
    parser.add_argument("--text", default="Hello there. This is my voice running on your laptop.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    t0 = time.perf_counter()
    engine = engine_from_args(args)
    cuda = engine.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
    load = time.perf_counter() - t0
    name = torch.cuda.get_device_name() if cuda else "CPU"
    print(f"{name}, {torch.__version__}, {engine.dtype}, CUDA graphs {engine.cuda_graphs}, load {load:.2f}s")
    print(f"{args.runs} timed runs per setting, excluding first run. Text: {args.text!r}")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bench.wav"
        for batch, steps in [(4, 16), (1, 16), (1, 10), (1, 7)]:
            times, lengths, first = [], [], []
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            for _ in range(args.runs + 1):
                if steps == 7:
                    start = time.perf_counter()
                    chunks = engine.stream(args.text)
                    head = next(chunks)
                    first.append(time.perf_counter() - start)
                    samples = np.concatenate([head, *chunks])
                    elapsed = time.perf_counter() - start
                    duration = len(samples) / SAMPLE_RATE
                else:
                    _, duration, elapsed = engine.generate(args.text, steps=steps, best_of=batch, output=path)
                times.append(elapsed)
                lengths.append(duration)

            audio, wall = median(lengths[1:]), median(times[1:])
            label = "stream" if first else f"best-of {batch}"
            result = f"{label:10} {steps:2} steps  {audio:.2f}s audio in {wall:.3f}s  {audio / wall:.2f}x real time"
            if first:
                result += f"  first chunk {median(first[1:]) * 1000:.0f}ms"
            if cuda:
                result += f"  peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
            print(result, flush=True)


if __name__ == "__main__":
    main()
