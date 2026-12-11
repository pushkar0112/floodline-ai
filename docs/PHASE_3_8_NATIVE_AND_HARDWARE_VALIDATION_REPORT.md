# FLOODLINE AI — Phase 3.8: Native Gameplay & Hardware Validation Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` was not accessed or modified).  
**Default Mode Status:** `simulator` (`NUMERICAL_SIMULATOR_V1`) remains the default; no model weights, checkpoints, or datasets were modified.

---

## 1. Execution Environment & Native macOS GUI Status

- **Host OS / Architecture:** `macOS-26.6-arm64-arm-64bit` (Apple Silicon `arm64`)
- **Runtime Versions:** Python `3.11.17`, Pygame `2.6.1`, PyTorch `2.15.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, NumPy `2.4.6` (`openvino`: `NOT_INSTALLED`).
- **Native macOS Window Probe (`scripts/benchmark_floodline.py::probe_native_display`):**
  - Ran `pygame.init(); pygame.display.set_mode((1280, 760))` in a clean subprocess with `SDL_VIDEODRIVER` / `SDL_AUDIODRIVER` unset.
  - **Result:** `native_gui_available = false` (`returncode = 1`, `error = "pygame.error: No hardware accelerated renderers available"`, `com.apple.hiservices-xpcservice` WindowServer IPC rejected by the sandbox).
  - **Honest Status:** Because native Cocoa display access is blocked in this sandboxed shell, **native macOS desktop window rendering is explicitly reported as PENDING manual desktop launch** (we do **not** treat headless `SDL_VIDEODRIVER=dummy` results as native Cocoa pass).

### Native macOS Manual Desktop QA Checklist (Run Outside Sandbox)

```zsh
cd /Users/pushkarbhuyar/Documents/floodline-ai
.venv/bin/python -m game.main
```

- [ ] Verify window opens cleanly at `1280×760`, scales smoothly on resize, and renders crisp dark-navy UI typography.
- [ ] Click `Start New Mission` → skip Commissioner Briefing (`Escape`) → deploy `Clean Drains` + `Build Retention Pond`.
- [ ] Switch to `Intelligence Centre` → verify default active engine reads `AUTHORITATIVE SIMULATOR (NUMERICAL_SIMULATOR_V1)`.
- [ ] Click `General CNN V2.1` and `Navapur CNN V2.2` pills → check active state highlight, immediate heatmap update, simulator MAE comparison badge, `100/145/195 mm` rainfall buttons, and `Commissioner Advisor`.
- [ ] Open `What-If` → verify side-by-side maps and `Sim Ref: Mean ... • HH ...` readout.
- [ ] Run `Storm Simulation` (`Start` → `Pause` → `Resume` → complete) → verify `Results` uses `NUMERICAL_SIMULATOR_V1` scores and `Save` / `Continue Game` restore cleanly.

---

## 2. Investigation of Phase 3.7 `41–60 ms` Frame Duration

Profiling `update()`, `draw()`, and `pygame.display.flip()` with `cProfile` (`166,666` calls across `20` frames) + isolated uninstrumented timings in [benchmark_floodline.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/scripts/benchmark_floodline.py) proved the exact root cause:

1. **Cause of the `41–60 ms` reading:** In Phase 3.7, `tracemalloc.start()` remained active while timing the frame loop. Because `CityMapView.draw()` issues ~`4,100` Python/C drawing & tuple operations across two `15×15` maps (`what_if`), `tracemalloc`'s per-allocation hook added `~40–58 ms` of allocator profiling overhead per frame.
2. **True Uninstrumented Software Loop Performance:** With `tracemalloc` disabled, every screen renders in **`0.65–2.42 ms`** (well inside the `16.67 ms` 60 FPS budget), `update_mean_ms` is **`0.002–0.004 ms`** on static screens (`0.21–0.22 ms` on animating Storm frames), and **`ensure_fresh()` makes zero redundant AI or simulator calls** during idle frames. No speculative UI code optimizations were needed or added.

---

## 3. Separated Benchmark Results (`ai/training/runs/navapur_v2_2/phase38_benchmark.json`)

> **Methodology Warning:** Frame durations below were measured using `FloodlineGame(headless=True)` (`SDL_VIDEODRIVER=dummy` software surface), **not** hardware-accelerated macOS Cocoa display blitting. Inference latencies and isolated `tracemalloc` memory numbers were measured in separate non-overlapping passes.

### 3.1 Application Boot & Prediction Latencies (`145.0 mm`, `40` Warm Iterations)

- **Game Initialization (`FloodlineGame(headless=True)`):** `39.95 ms` (warm imports)

| Model Mode | Source / Backend | Cold Start (`ms`) | Warm Mean (`ms`) | Warm Median (`ms`) | Warm P95 (`ms`) |
| --- | --- | --- | --- | --- | --- |
| `simulator` | `NUMERICAL_SIMULATOR_V1` / `NUMERICAL_SOLVER_V1` | `4.528` | `3.983` | `3.950` | `3.998` |
| `v2_1_general` | `ONNX_V2_1` / `ONNX_RUNTIME` | `318.252` *(first ORT load)* | `1.079` | `1.019` | `1.298` |
| `v2_2_navapur` | `ONNX_V2_2` / `ONNX_RUNTIME` | `3.112` *(ORT reused)* | `1.151` | `1.017` | `2.037` |

### 3.2 Uninstrumented Headless Software Screen Render Times (`60` Frames per Screen)

| Screen | `simulator` Med / P95 (`ms`) / FPS | `v2_1_general` Med / P95 (`ms`) / FPS | `v2_2_navapur` Med / P95 (`ms`) / FPS |
| --- | --- | --- | --- |
| `menu` | `0.677` / `0.730` (`1476.8`) | `0.652` / `0.673` (`1533.4`) | `0.654` / `0.681` (`1528.6`) |
| `preparation` | `1.988` / `2.100` (`503.0`) | `1.944` / `1.982` (`514.3`) | `1.942` / `1.977` (`514.9`) |
| `intelligence` | `1.954` / `2.007` (`511.9`) | `2.027` / `2.082` (`493.2`) | `2.005` / `2.070` (`498.8`) |
| `what_if` | `2.162` / `2.212` (`462.5`) | `2.419` / `2.473` (`413.4`) | `2.416` / `2.458` (`414.0`) |
| `storm` | `1.809` / `1.958` (`552.7`) | `1.856` / `1.992` (`538.8`) | `1.868` / `1.986` (`535.3`) |
| `results` | `0.971` / `1.003` (`1030.0`) | `0.991` / `1.021` (`1008.6`) | `0.993` / `1.022` (`1007.5`) |

### 3.3 Dedicated `tracemalloc` Session Memory Trace (Isolated Pass)

- Boot traced delta: `0.28 MB` | Post full 3-mode + Storm + Results session delta: `0.33 MB` | Session peak traced delta: `0.99 MB`.

---

## 4. Intel Windows Compatibility & OpenVINO Preparation

Created dedicated cross-platform setup and hardware verification scripts (Intel hardware execution remains **explicitly pending** actual Windows/Intel access):

1. [setup_intel_windows.ps1](file:///Users/pushkarbhuyar/Documents/floodline-ai/scripts/setup_intel_windows.ps1): Reproducible Python `3.11` venv setup for `requirements.txt` (`pygame>=2.6.0`, `numpy>=1.26.0`) + CPU `torch`, `onnx`, `onnxruntime`, `pytest`, plus optional `-InstallOpenVINO` switch (`openvino>=2026.5.0`).
2. [intel_windows_verify.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/scripts/intel_windows_verify.py): Verifies package versions, `simulator` default without env var, V2.1 & V2.2 loading, cold/warm CPU latencies, V2.2 PyTorch-vs-ONNX parity across `100/145/195/300/450 mm`, exact `0.0 m` relocation invariance, `CityState` non-mutation, and optional `--test-openvino` temp IR conversion/parity without overwriting `flood_cnn_v2_2.onnx` or creating placeholder IR files.

**Verified script dry-run on Apple Silicon Mac (`scripts/intel_windows_verify.py --timed-runs 50 --test-openvino`):**
- `default_mode_without_env == "simulator"`
- `v2_2_pytorch_vs_onnx_max_abs_diff_m = 1.073e-06 m`
- `v2_2_relocation_max_abs_diff_m = 0.0 m`
- `openvino = {"openvino_installed": false, "status": "SKIPPED_OPENVINO_NOT_INSTALLED"}`

---

## 5. Regression & Preservation Checks

- **Phase 3.8 Script Tests ([test_phase38_platform_scripts.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase38_platform_scripts.py)):** **`2 passed`** (`3.32 s`) — verifies uninstrumented `update_mean_ms < 2.0 ms`, `what_if p95 < 16.67 ms`, `intel_windows_verify` parity/relocation/default assertions, zero placeholder XML/BIN artifacts, and preserved model/dataset SHA-256 checksums.
- **Full Project Regression Suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`):** **`113 passed, 2 skipped`** (`7.98 s`, `20` warnings from Pygame dummy renderer and legacy TorchScript ONNX export; the 2 existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible).

---

## 6. Remaining Limitations & Recommendations

1. **Native macOS Cocoa Launch:** Execute `.venv/bin/python -m game.main` interactively outside the sandbox to visually confirm desktop scaling, mouse responsiveness, and display flip behaviour.
2. **Intel Windows Execution Pending:** Run `scripts/setup_intel_windows.ps1` and interactive `python -m game.main` on target Intel Windows hardware before claiming Intel compatibility.
3. **Optional OpenVINO IR Conversion Pending:** Run `scripts/setup_intel_windows.ps1 -InstallOpenVINO` on Intel Windows to validate ONNX-vs-OpenVINO CPU parity and optionally generate production V2.2 `.xml`/`.bin` artifacts.
