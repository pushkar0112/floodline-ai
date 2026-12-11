# FLOODLINE AI — Phase 3.7: End-to-End Gameplay & Cross-Platform Verification Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` was not accessed or modified).  
**Default Model Status:** `simulator` (`NUMERICAL_SIMULATOR_V1`) remains the default engine; General V2.1 and Navapur V2.2 remain selectable optional engines; no model checkpoints or datasets were modified.

---

## 1. Mac Test Environment & Display Note

- **OS / Hardware:** `macOS-26.6-arm64` (Apple Silicon `arm64`)
- **Python & Packages:** Python `3.11.17`, Pygame `2.6.1`, PyTorch `2.15.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, NumPy `2.4.6` (`openvino` not installed).
- **Display Note:** Native Cocoa/WindowServer hardware-accelerated display creation inside this sandboxed terminal failed cleanly with `No hardware accelerated renderers available` (`com.apple.hiservices-xpcservice` unavailable inside sandbox). All gameplay, mouse-click events, rendering frames (`1280×760`), timings, and state checks executed reliably under `FloodlineGame(headless=True)` (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`). Native onscreen macOS Cocoa display interaction should be spot-checked outside the sandbox, alongside Intel Windows hardware testing (Section 9).

---

## 2. Gameplay, Model Switching & State Preservation Verification

Verified via automated mouse-click UI flows (`pygame.MOUSEBUTTONDOWN` / `MOUSEBUTTONUP` on screen buttons) in [test_phase37_e2e_qa.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase37_e2e_qa.py):

- **Main Menu & City Preparation:** Launch defaults cleanly to `simulator` (`FLOODLINE_MODEL` unset); `Start New Mission`, onboarding skip (`Escape`), tile inspection, and budget/eligibility checks work cleanly.
- **Intelligence Centre & Three Selector Buttons:** Clicking `Navapur CNN V2.2`, `General CNN V2.1`, and `Numerical Simulator` immediately switches `model_mode`, refreshes depth/risk maps without stale state, updates Commissioner Advisor 3-bullet analysis cleanly, and renders `"Sim Ref: ... • MAE ...mm"` without UI overlap (`173 px` horizontal clearance confirmed on What-If panel header).
- **CityState Preservation Across Switching:** Rapidly cycling `simulator → v2_2_navapur → v2_1_general → simulator` across Intelligence and What-If left `budget_lakhs`, `rainfall_mm`, `revision`, `selected_tile`, `intervention_history`, `baseline_grid_snapshot`, and every field of all `225` tiles (`tile_type`, `drain_clogged`, `drainage_capacity`, `elevation_m`, `has_retention_pond`, `road_raised`, `residents_relocated`, `population`, `households`, `interventions_applied`) byte-for-byte identical.

---

## 3. Multi-Rainfall What-If Verification (`100 / 145 / 195 / 300 / 450 mm`)

Observed outputs on Navapur `CityState` across Baseline, `Clean Drains`, `Build Retention Pond` (South `empty`), `Raise Road`, and `Relocate Residents`:

| Rainfall (`mm`) | Case | `simulator` Mean / Peak / Flooded / HH | `v2_1_general` Mean / Peak / Flooded / HH | `v2_2_navapur` Mean / Peak / Flooded / HH |
| --- | --- | --- | --- | --- |
| `100` | `baseline` | `0.0732` / `0.242` / `0` / `0` | `0.0873` / `0.628` / `3` / `80` | `0.0735` / `0.243` / `0` / `0` |
| `100` | `retention_pond` | `0.0731` / `0.236` / `0` / `0` | `0.0872` / `0.628` / `4` / `106` | `0.0735` / `0.261` / `0` / `0` |
| `145` | `baseline` | `0.1091` / `0.346` / `0` / `0` | `0.1205` / `0.681` / `5` / `106` | `0.1092` / `0.340` / `0` / `0` |
| `145` | `clean_drains` | `0.1090` / `0.340` / `0` / `0` | `0.1204` / `0.687` / `5` / `106` | `0.1091` / `0.335` / `0` / `0` |
| `195` | `baseline` | `0.1489` / `0.433` / `0` / `0` | `0.1561` / `0.778` / `9` / `129` | `0.1492` / `0.433` / `0` / `0` |
| `195` | `clean_drains` | `0.1488` / `0.428` / `0` / `0` | `0.1560` / `0.776` / `8` / `129` | `0.1491` / `0.428` / `0` / `0` |
| `300` | `baseline` | `0.2325` / `0.591` / `13` / `148` | `0.2357` / `0.953` / `26` / `307` | `0.2328` / `0.593` / `13` / `148` |
| `300` | `retention_pond` | `0.2322` / `0.591` / `13` / `148` | `0.2355` / `0.925` / `26` / `307` | `0.2327` / `0.598` / `12` / `148` |
| `450` | `baseline` | `0.3521` / `0.809` / `56` / `480` | `0.3499` / `1.114` / `57` / `476` | `0.3524` / `0.808` / `57` / `480` |
| `450` | `retention_pond` | `0.3517` / `0.809` / `55` / `480` | `0.3496` / `1.114` / `57` / `476` | `0.3522` / `0.813` / `56` / `480` |
| `450` | `relocate_residents` | `0.3521` / `0.809` / `56` / `454` | `0.3499` / `1.114` / `57` / `450` | `0.3524` / `0.808` / `57` / `454` |

- **Relocation Invariance Verified:** `relocate_residents` yielded zero physical water-depth change across all 5 rainfalls under `simulator`, `v2_1_general`, and `v2_2_navapur`, while properly reducing exposed households (`480 → 454` at `450 mm` in both `simulator` and `v2_2_navapur`).

---

## 4. Storm Consistency, Save/Load & Failure Handling

- **Identical Storm Outcomes Across All 3 Modes:** Loading an identical `300 mm` prepared save across `simulator`, `v2_1_general`, and `v2_2_navapur` and running `StormSimulationScreen` → `ResultsScreen` yielded bit-for-bit equal `summary` and `_baseline_summary` dictionaries (`source == "NUMERICAL_SIMULATOR_V1"`, identical flooded tiles, roads, buildings, households, population protected, resilience score, and remaining budget).
- **Save/Load Consistency:** Missions saved under `simulator`, `v2_1_general`, and `v2_2_navapur` produced identical JSON save payloads with zero runtime model-mode pollution. Reloading restores city state, budget, rainfall, and interventions; model selection follows session state / `FLOODLINE_MODEL` (defaulting to `simulator` when unset).
- **Failure Handling (Temporary Artifacts Only):** Redirecting `DEFAULT_V2_2_ONNX` and `DEFAULT_V2_2_PTH` to temporary corrupted files in `tmp_path` while `FLOODLINE_MODEL=v2_2_navapur` caused `IntelligenceCentreScreen` and `WhatIfComparisonScreen` to display explicit `FALLBACK -> SIMULATOR` status (`fallback_used=True`, `source="NUMERICAL_SIMULATOR_V1"`), preserve Advisor notes, and allow `StormSimulationScreen` → `ResultsScreen` to complete without error.

---

## 5. Observed Performance Measurements (Headless Mac ARM64)

- **Game Initialization:** `782.5 ms` boot time (`FloodlineGame(headless=True)`), traced heap `12.49 MB` current / `12.98 MB` peak.
- **Screen Software-Render + Update Times (`1280×760`, 10-frame sample):**
  - `menu`: mean `41.64 ms` (max `43.94 ms`)
  - `preparation`: mean `51.27 ms` (max `53.09 ms`)
  - `intelligence`: mean `51.67 ms` (max `53.52 ms`)
  - `what_if`: mean `59.94 ms` (max `61.51 ms`)
  - `storm`: mean `50.13 ms` (max `50.59 ms`)
  - `results`: mean `43.42 ms` (max `44.83 ms`)
- **Prediction Latency (`145.0 mm`, `25` warm runs):**
  - `simulator`: `4.48 ms` cold / `3.953 ms` warm mean (`4.034 ms` max)
  - `v2_1_general`: `269.20 ms` cold (first ONNX Runtime init) / `1.089 ms` warm mean (`1.391 ms` max)
  - `v2_2_navapur`: `1.93 ms` cold (reusing ONNX Runtime) / `1.028 ms` warm mean (`1.136 ms` max)

---

## 6. Bugs Discovered & Fixed

1. **What-If Fallback Banner Color Consistency (`game/what_if_screen.py`):** Previously `WhatIfComparisonScreen` rendered a blue border/tag even when `fallback_used=True`, whereas `IntelligenceCentreScreen` switched to warning amber. Updated `game/what_if_screen.py` (`draw`) to style `fallback_used` / `is_demo` / `unavailable` states consistently in warning amber (`COLORS.WARNING`).

---

## 7. Full Automated Regression Suite Results

- `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest tests/test_phase37_e2e_qa.py -v`: **`5 passed`** (`2.44 s`)
- Full suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`): **`111 passed, 2 skipped`** (`19` warnings from Pygame dummy renderer and legacy ONNX TorchScript exporter; the 2 existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible).

---

## 8. Intel Windows Cross-Platform Verification Guide & Checklist

*(Pending execution on actual Intel Windows hardware — do not mark Intel/OpenVINO checks passed until executed there.)*

### A. Python Environment & Dependencies (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt pytest
```

### B. Automated Regression & Headless Contract Check

```powershell
$env:SDL_VIDEODRIVER="dummy"
$env:SDL_AUDIODRIVER="dummy"
pytest tests/test_phase36_v2_2_integration.py tests/test_phase37_e2e_qa.py -v
pytest -q
```

Expected: Zero failures on all local unit/integration/QA tests.

### C. Interactive Pygame GUI Startup & Manual Walkthrough

```powershell
Remove-Item Env:SDL_VIDEODRIVER -ErrorAction SilentlyContinue
Remove-Item Env:SDL_AUDIODRIVER -ErrorAction SilentlyContinue
python -m game.main
```

Checklist:
- [ ] Window opens cleanly at `1280×760` (`60 FPS`, responsive resize/hover/click).
- [ ] `Start New Mission` → `City Preparation` → skip briefing → deploy 1 `Clean Drains` + 1 `Build Retention Pond`.
- [ ] Open `Intelligence Centre`: confirm default badge shows `AUTHORITATIVE SIMULATOR (NUMERICAL_SIMULATOR_V1)`.
- [ ] Click `Navapur CNN V2.2` → confirm badge switches to `AI MODEL (ONNX_V2_2)` + `Sim Ref` MAE appears; test `100 / 145 / 195 mm` presets (`0` flooded cells predicted).
- [ ] Open `What-If`: confirm `Navapur CNN V2.2 (ONNX_V2_2)` + `Sim Ref: Mean ... • HH ...` render cleanly with no clipping.
- [ ] Click `Proceed to Storm Simulation` → start/pause/resume/complete storm → verify `Results` reports `CONNECTED ENGINE OUTCOME (NUMERICAL_SIMULATOR_V1)`.
- [ ] Repeat launch with `$env:FLOODLINE_MODEL="v2_2_navapur"` and verify startup mode honors env var without mutating `data/saved_mission.json`.

### D. ONNX Runtime CPU & Latency Check on Intel

```powershell
python -c "
import time, numpy as np
from ai.predictor_router import predict_with_model_mode
from game.game_state import CityState
cs = CityState()
for m in ('simulator', 'v2_1_general', 'v2_2_navapur'):
    _ = predict_with_model_mode(cs, 145.0, mode=m)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        res = predict_with_model_mode(cs, 145.0, mode=m)
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(m, res['source'], f'mean={np.mean(ts):.3f}ms', f'p95={np.percentile(ts,95):.3f}ms')
"
```

### E. Optional OpenVINO IR Conversion & Parity Verification on Intel Windows

```powershell
python -c "import openvino as ov; print('OpenVINO:', ov.__version__)"
python -c "
import openvino as ov, numpy as np, onnxruntime as ort
from pathlib import Path
onnx_path = Path('ai/models/v2_2/flood_cnn_v2_2.onnx')
ir_xml = Path('ai/models/v2_2/flood_cnn_v2_2.xml')
ov_model = ov.convert_model(str(onnx_path))
ov.save_model(ov_model, str(ir_xml))
core = ov.Core()
compiled = core.compile_model(str(ir_xml), 'CPU')
sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
with np.load('data/navapur_v2_2_challenge/navapur_challenge_dataset.npz') as d:
    X = d['X'][:20]
iname = sess.get_inputs()[0].name
max_diff = max(
    float(np.abs(sess.run(None, {iname: X[i:i+1]})[0] - compiled({0: X[i:i+1]})[compiled.output(0)]).max())
    for i in range(len(X))
)
print('ONNX vs OpenVINO CPU max_abs_diff_m:', max_diff)
"
```

Expected: `max_abs_diff_m < 1e-4`.

### F. Intel Windows Troubleshooting

- **`ImportError: DLL load failed` (ONNX Runtime / OpenVINO):** Install Microsoft Visual C++ Redistributable (`2015–2022 x64`) and verify 64-bit Python 3.11.
- **High DPI / clipped Pygame window:** Windows scaling (`125%`–`150%`) is handled by `pygame.RESIZABLE | pygame.SCALED`; verify display drivers if black screen appears (`$env:SDL_RENDER_DRIVER="software"` fallback).
- **Missing model error:** Confirm `ai/models/v2_2/flood_cnn_v2_2.onnx` and `.pth` were pulled (not git-ignored/LFS-stubbed).
