"""Preliminary generation benchmark: cost, storage and safe worker count.

Runs before any large generation so the 20k/50k/100k targets are chosen from
measured throughput rather than guesswork.

    python -m expanded.bench_gen
"""
from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .plan import build_plan
from .scenario import CHANNEL_NAMES, build_scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "expanded"
ROWS_PER_CONFIG = 300


def _run_chunk(rows):
    started = time.perf_counter()
    stats = {"flooded": 0, "zero": 0, "partial": 0, "max": 0.0, "interventions": 0}
    for row in rows:
        x, y, meta = build_scenario(row)
        assert x.shape == (len(CHANNEL_NAMES), 15, 15)
        assert y.shape == (15, 15)
        fraction = meta["flooded_fraction"]
        stats["flooded"] += 1 if fraction > 0 else 0
        stats["zero"] += 1 if fraction == 0 else 0
        stats["partial"] += 1 if 0 < fraction < 1 else 0
        stats["max"] = max(stats["max"], meta["max_depth_m"])
        stats["interventions"] += meta["n_interventions"]
    return len(rows), time.perf_counter() - started, stats


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_plan(20_000)
    rows = plan[:ROWS_PER_CONFIG]

    # --- single-scenario timing and diversity -----------------------------
    started = time.perf_counter()
    sample = [build_scenario(row) for row in rows[:40]]
    single = (time.perf_counter() - started) / 40
    print(f"single-process: {single * 1000:.1f} ms/scenario")

    x0, y0, meta0 = sample[0]
    print(f"input {x0.shape} range {x0.min():.3f}..{x0.max():.3f} | "
          f"label max {y0.max():.3f} m | land {meta0['land_cells']} cells")
    flooded = [item[2]["flooded_fraction"] for item in sample]
    print(f"flooded fraction over 40 rows: min {min(flooded):.3f} "
          f"median {sorted(flooded)[20]:.3f} max {max(flooded):.3f}")

    bytes_per_row = (len(CHANNEL_NAMES) * 15 * 15 + 15 * 15) * 4
    configs = []
    for workers in (1, 2, 4, 6, 8, 10):
        # Split the work into one chunk per worker; sending a single chunk to a
        # pool would serialise the whole run through one process.
        chunks = [rows[index::workers] for index in range(workers)]
        began = time.perf_counter()
        if workers == 1:
            count, seconds, stats = _run_chunk(chunks[0])
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Warm every worker before timing so start-up is excluded.
                list(pool.map(_run_chunk, [chunk[:5] for chunk in chunks]))
                began = time.perf_counter()
                results = list(pool.map(_run_chunk, chunks))
            count = sum(item[0] for item in results)
            seconds = sum(item[1] for item in results)
            stats = {key: sum(item[2][key] for item in results)
                     for key in results[0][2]}
        wall = time.perf_counter() - began
        rate = count / wall
        entry = {
            "workers": workers,
            "rows": count,
            "wall_seconds": round(wall, 2),
            "rows_per_second": round(rate, 2),
            "per_scenario_ms": round(1000 / rate, 2),
            "estimated_minutes_20k": round(20_000 / rate / 60, 2),
            "estimated_minutes_50k": round(50_000 / rate / 60, 2),
            "estimated_minutes_100k": round(100_000 / rate / 60, 2),
            "flooded_rows": stats["flooded"],
            "zero_flood_rows": stats["zero"],
            "partial_flood_rows": stats["partial"],
            "max_depth_m": round(stats["max"], 3),
        }
        configs.append(entry)
        print(f"workers {workers}: {rate:6.2f} rows/s | "
              f"100k in {entry['estimated_minutes_100k']:6.2f} min | "
              f"flooded {stats['flooded']}/{count} partial {stats['partial']}")

    best = max(configs, key=lambda item: item["rows_per_second"])
    report = {
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "channels": len(CHANNEL_NAMES),
        "bytes_per_row": bytes_per_row,
        "storage_mib_20k": round(bytes_per_row * 20_000 / 2**20, 1),
        "storage_mib_50k": round(bytes_per_row * 50_000 / 2**20, 1),
        "storage_mib_100k": round(bytes_per_row * 100_000 / 2**20, 1),
        "single_process_ms_per_scenario": round(single * 1000, 2),
        "configurations": configs,
        "best_workers": best["workers"],
        "best_rows_per_second": best["rows_per_second"],
        "rows_per_config": ROWS_PER_CONFIG,
    }
    (OUT / "generation_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nbest: {best['workers']} workers at {best['rows_per_second']:.1f} rows/s")
    print(f"storage estimate for 100k rows: {report['storage_mib_100k']:.0f} MiB")
    print(f"saved {OUT / 'generation_benchmark.json'}")


if __name__ == "__main__":
    main()
