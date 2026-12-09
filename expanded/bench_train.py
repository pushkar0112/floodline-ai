"""CPU training-throughput benchmark: threads, batch size, architecture, loader.

Used to choose the training configuration from measurement rather than default.

    python -m expanded.bench_train
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch

from . import models
from .dataset import ROOT, collect_index, loader

RESULTS = ROOT / "results" / "expanded"


def dataloader_rate(entries, batch_size: int, batches: int = 25) -> float:
    started = time.perf_counter()
    seen = 0
    for features, target in loader(entries, batch_size=batch_size, shuffle=True,
                                   seed=0):
        seen += len(features)
        if seen >= batch_size * batches:
            break
    return seen / (time.perf_counter() - started)


def step_rate(model, batch_size: int, threads: int, steps: int = 12) -> float:
    torch.set_num_threads(threads)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    features = torch.rand(batch_size, 12, 15, 15)
    target = torch.rand(batch_size, 1, 15, 15) * 0.4
    land = torch.ones(batch_size, 1, 15, 15)

    for _ in range(3):  # warm up oneDNN kernels
        loss = models.masked_mse(model(features), target, land)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.set_num_threads(threads)
    started = time.perf_counter()
    for _ in range(steps):
        loss = models.masked_mse(model(features), target, land)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    return batch_size * steps / elapsed


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    entries = collect_index("train", max_plan_rows=20_000)
    print(f"train rows available in 20k prefix: {len(entries)}")

    loader_rates = {str(size): round(dataloader_rate(entries, size), 1)
                    for size in (64, 128, 256)}
    print(f"dataloader only: {loader_rates} samples/s")

    physical = 14
    configurations = []
    for arch in sorted(models.REGISTRY):
        for batch_size in (64, 128):
            for threads in (4, 8, physical):
                model = models.build(arch)
                rate = step_rate(model, batch_size, threads)
                parameters = models.count_parameters(model)
                configurations.append({
                    "arch": arch, "parameters": parameters,
                    "batch_size": batch_size, "threads": threads,
                    "samples_per_second": round(rate, 1),
                    "seconds_per_epoch_70k": round(70_000 / rate, 1),
                })
                print(f"{arch:22s} batch {batch_size:3d} threads {threads:2d}: "
                      f"{rate:7.1f} samples/s | 70k epoch "
                      f"{70_000 / rate:6.1f}s | {parameters:,} params")

    report = {
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "interop_threads": torch.get_num_interop_threads(),
        "dataloader_samples_per_second": loader_rates,
        "configurations": configurations,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (RESULTS / "training_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    best = max(configurations, key=lambda item: item["samples_per_second"])
    print(f"\nbest: {best['arch']} batch {best['batch_size']} threads "
          f"{best['threads']} -> {best['samples_per_second']:.1f} samples/s")


if __name__ == "__main__":
    main()
