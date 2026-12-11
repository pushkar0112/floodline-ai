"""Phase 3.8 Native Display Probe & Uninstrumented Performance Benchmark.

Measures separately:
1. Native display availability (explicitly reports OS/sandbox failure without claiming dummy mode is native).
2. Uninstrumented frame times (update / draw / flip, median FPS, P95 ms) for each model mode.
3. Cold-start & warm prediction latency (simulator, General CNN V2.1, Navapur CNN V2.2).
4. Dedicated tracemalloc memory footprint pass isolated from frame timing loops.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
from typing import Any
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def probe_native_display() -> dict[str, Any]:
    """Attempt real OS Pygame window creation in an isolated subprocess without dummy drivers."""
    code = (
        "import os, pygame\n"
        "os.environ.pop('SDL_VIDEODRIVER', None)\n"
        "os.environ.pop('SDL_AUDIODRIVER', None)\n"
        "pygame.init()\n"
        "drv = pygame.display.get_driver()\n"
        "s = pygame.display.set_mode((1280, 760))\n"
        "size = s.get_size()\n"
        "pygame.quit()\n"
        "print(f'OK driver={drv} size={size}')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode == 0 and "OK driver=" in proc.stdout:
        return {
            "native_gui_available": True,
            "details": proc.stdout.strip(),
            "probe_ms": round(elapsed_ms, 2),
        }
    err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
    return {
        "native_gui_available": False,
        "returncode": proc.returncode,
        "error": err_lines[-1] if err_lines else "Unknown display init failure",
        "probe_ms": round(elapsed_ms, 2),
    }


def benchmark_headless_screens_and_models(frames_per_screen: int = 60) -> dict[str, Any]:
    """Benchmark uninstrumented screen frames and model prediction latencies cleanly."""
    import pygame
    from ai.predictor_router import (
        MODEL_MODE_SIMULATOR,
        MODEL_MODE_V2_1,
        MODEL_MODE_V2_2,
        clear_router_cache,
        predict_with_model_mode,
    )
    from game.game_state import CityState
    from game.main import FloodlineGame
    from game.settings import (
        SCREEN_INTELLIGENCE,
        SCREEN_MENU,
        SCREEN_PREPARATION,
        SCREEN_RESULTS,
        SCREEN_STORM,
        SCREEN_WHAT_IF,
        clear_font_cache,
    )

    # 1. Cold & warm prediction latency (uninstrumented)
    clear_router_cache()
    cs = CityState()
    model_latencies: dict[str, dict[str, Any]] = {}
    for mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
        c0 = time.perf_counter()
        res_cold = predict_with_model_mode(cs, 145.0, mode=mode)
        cold_ms = (time.perf_counter() - c0) * 1000.0

        warm_times: list[float] = []
        for _ in range(40):
            w0 = time.perf_counter()
            _ = predict_with_model_mode(cs, 145.0, mode=mode)
            warm_times.append((time.perf_counter() - w0) * 1000.0)

        model_latencies[mode] = {
            "source": res_cold["source"],
            "runtime_backend": res_cold["runtime_backend"],
            "cold_ms": round(cold_ms, 3),
            "warm_mean_ms": round(float(np.mean(warm_times)), 3),
            "warm_median_ms": round(float(np.median(warm_times)), 3),
            "warm_p95_ms": round(float(np.percentile(warm_times, 95)), 3),
        }

    # 2. Boot & screen frame benchmark per mode (NO tracemalloc active during frame timings)
    t_boot0 = time.perf_counter()
    game = FloodlineGame(headless=True)
    boot_ms = (time.perf_counter() - t_boot0) * 1000.0

    screen_benchmarks: dict[str, dict[str, Any]] = {}
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        drain = next(t for r in game.city_state.grid[10:] for t in r if t.tile_type == "drainage" and t.drain_clogged)
        game.city_state.selected_tile = (drain.row, drain.col)
        game.interventions_panel.trigger_intervention(0)

        for mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
            game.switch_screen(SCREEN_INTELLIGENCE)
            game.intelligence_screen.select_model_mode(mode)
            mode_results: dict[str, Any] = {}

            for sid in (
                SCREEN_MENU,
                SCREEN_PREPARATION,
                SCREEN_INTELLIGENCE,
                SCREEN_WHAT_IF,
                SCREEN_STORM,
                SCREEN_RESULTS,
            ):
                if sid == SCREEN_RESULTS:
                    game.switch_screen(SCREEN_STORM)
                    game.storm_screen.start_storm()
                    for _ in range(30):
                        game.update(0.4)
                    game.storm_screen._go_to_results()
                else:
                    game.switch_screen(sid)
                    if sid == SCREEN_STORM:
                        game.storm_screen.start_storm()

                totals, updates, draws, flips = [], [], [], []
                for _ in range(frames_per_screen):
                    t0 = time.perf_counter()
                    game.update(0.016)
                    t1 = time.perf_counter()
                    game.screens[game.current_screen_id].draw(game.screen)
                    game.toast.draw(game.screen)
                    t2 = time.perf_counter()
                    pygame.display.flip()
                    t3 = time.perf_counter()

                    updates.append((t1 - t0) * 1000.0)
                    draws.append((t2 - t1) * 1000.0)
                    flips.append((t3 - t2) * 1000.0)
                    totals.append((t3 - t0) * 1000.0)

                med_ms = float(np.median(totals))
                mode_results[sid] = {
                    "mean_ms": round(float(np.mean(totals)), 3),
                    "median_ms": round(med_ms, 3),
                    "p95_ms": round(float(np.percentile(totals, 95)), 3),
                    "median_unthrottled_fps": round(1000.0 / max(1e-6, med_ms), 1),
                    "update_mean_ms": round(float(np.mean(updates)), 3),
                    "draw_mean_ms": round(float(np.mean(draws)), 3),
                    "flip_mean_ms": round(float(np.mean(flips)), 3),
                }
            screen_benchmarks[mode] = mode_results
    finally:
        clear_font_cache()
        pygame.quit()

    # 3. Dedicated memory trace (separated from timing!)
    tracemalloc.start()
    g_mem = FloodlineGame(headless=True)
    mem_results: dict[str, float] = {}
    try:
        cur0, peak0 = tracemalloc.get_traced_memory()
        mem_results["boot_current_mb"] = round(cur0 / 1e6, 2)
        g_mem.start_new_mission()
        g_mem.prep_screen.dismiss_briefing()
        for mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
            g_mem.switch_screen(SCREEN_INTELLIGENCE)
            g_mem.intelligence_screen.select_model_mode(mode)
            g_mem.switch_screen(SCREEN_WHAT_IF)
            g_mem.update(0.016)
            g_mem.draw()
        g_mem.switch_screen(SCREEN_STORM)
        g_mem.storm_screen.start_storm()
        for _ in range(30):
            g_mem.update(0.4)
        g_mem.storm_screen._go_to_results()
        g_mem.update(0.016)
        g_mem.draw()
        cur1, peak1 = tracemalloc.get_traced_memory()
        mem_results["post_session_current_mb"] = round(cur1 / 1e6, 2)
        mem_results["session_peak_mb"] = round(peak1 / 1e6, 2)
    finally:
        tracemalloc.stop()
        clear_font_cache()
        pygame.quit()

    return {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "boot_ms": round(boot_ms, 2),
        "model_latencies": model_latencies,
        "headless_software_frames": screen_benchmarks,
        "memory_mb": mem_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3.8 native probe and headless benchmarks.")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    payload = {
        "native_display_probe": probe_native_display(),
        **benchmark_headless_screens_and_models(frames_per_screen=args.frames),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
