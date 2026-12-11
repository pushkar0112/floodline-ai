# FLOODLINE AI — Phase 3.6: Controlled CNN V2.2 Game Integration Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` was not accessed or modified).  
**Integration Status:** Controlled opt-in integration complete. **`simulator` (`NUMERICAL_SIMULATOR_V1`) remains the default mode**; General CNN V2.1 and Navapur CNN V2.2 are selectable alongside the authoritative numerical simulator without changing flood outcomes, household impact, budget rules, or save/load data.

---

## 1. Model-Selection Layer (`ai/predictor_router.py`)

Added an isolated model-selection router preserving `ai/inference.py` (10-channel legacy V1 contract + `DEMO_PLACEHOLDER` fallback) and `simulation/flood_engine.py` untouched:

- **Supported Modes:**
  - `simulator` (`Numerical Simulator`, **default**) → runs authoritative 12-step `simulation.flood_engine.run_flood_simulation` (`NUMERICAL_SIMULATOR_V1`, `is_demo=False`).
  - `v2_1_general` (`General CNN V2.1`) → uses `ai/models/v2_1/flood_cnn_v2_1.onnx` (ONNX Runtime CPU preferred) with compatible PyTorch fallback (`ai/models/v2_1/flood_cnn_v2_1_best.pth`), `source="ONNX_V2_1"` or `"PYTORCH_V2_1"`.
  - `v2_2_navapur` (`Navapur CNN V2.2`) → uses `ai/models/v2_2/flood_cnn_v2_2.onnx` (ONNX Runtime CPU preferred) with compatible PyTorch fallback (`ai/models/v2_2/flood_cnn_v2_2_best.pth`), `source="ONNX_V2_2"` or `"PYTORCH_V2_2"`.
- **Environment Variable (`FLOODLINE_MODEL`):** Reads `FLOODLINE_MODEL=simulator|v2_1_general|v2_2_navapur`; defaults to `simulator` when unset or blank (`get_configured_model_mode()`). Unknown explicit values passed to `validate_model_mode()` raise `ValueError`; invalid env values fall back safely to `simulator` in `strict=False` mode.
- **Lazy Loading & Validation:** Zero CNN artifacts are loaded on import or in `simulator` mode. Each `_LazyCNNRunner` initializes only on first prediction request for its mode, converts `CityState` / serialized dicts via `city_state_to_reference_grid()` and `encode_city_v2_1()` (`(11, 15, 15)` `float32`, channel 5 `== 0.0`), verifies ONNX via `onnx.checker.check_model`, validates `(1, 1, 15, 15) → (15, 15)` `float32` finite/nonnegative/`water == 0.0` outputs, and verifies compliance with `ai.inference.validate_prediction_output()`.
- **No OpenVINO Placeholders:** OpenVINO is not installed in `.venv` (`macOS-26.6-arm64`), and no `.xml`/`.bin` IR files were created under `ai/models/v2_2/`.

---

## 2. Game UI & Authoritative Simulation Preservation

- **`game/main.py` (`FloodlineGame`):**
  - Stores active `model_mode` initialized from `get_configured_model_mode()` (`simulator` by default) on the game controller rather than inside `CityState`, keeping save/load (`data/saved_mission.json`), budget, rainfall, interventions, and revision counters completely independent of model selection.
  - Exposes `get_model_mode()` and `set_model_mode()` to `IntelligenceCentreScreen` and `WhatIfComparisonScreen`.
- **`game/intelligence_centre.py` (`IntelligenceCentreScreen`):**
  - Adds three compact model-selector pills (`Numerical Simulator`, `General CNN V2.1`, `Navapur CNN V2.2`) cleanly in the right half of the existing top status row (`x=736..1256, y=74`), without altering panel structure or game layout.
  - Clearly displays the active engine (`AUTHORITATIVE SIMULATOR (NUMERICAL_SIMULATOR_V1)`, `AI MODEL (ONNX_V2_2)`, `AI MODEL (ONNX_V2_1)`, or `FALLBACK -> SIMULATOR` on failure).
  - Runs `compare_model_with_simulator(...)` so when a CNN is active, users immediately see both the CNN prediction map/metrics and simulator comparison telemetry (`vs Sim MAE` and flooded-tile count `Sim Ref: X flooded (AI Y) • MAE Z.Zmm`).
- **`game/what_if_screen.py` (`WhatIfComparisonScreen`):**
  - Evaluates the selected model mode for original baseline vs prepared city alongside `sim_comparison` (authoritative `Numerical Simulator` baseline vs prepared) when a CNN mode is active, displaying a clear `"Sim Ref: Mean X->Ym • HH A->B"` readout header on the metrics panel.
  - Increased mean/peak rounding resolution in `compute_what_if_comparison` (`3 → 4` decimals for mean depth, `2 → 3` for peak depth) so genuine sub-millimeter `NUMERICAL_SIMULATOR_V1` reductions at `145 mm` are not collapsed to `0.000 m`.
- **`simulation/flood_engine.py`, `StormSimulationScreen`, and `ResultsScreen`:**
  - Left 100% authoritative (`NUMERICAL_SIMULATOR_V1`). Even when `Navapur CNN V2.2` is selected in Intelligence Centre, `StormSimulationScreen` and `ResultsScreen` compute all storm water depths, affected households, flooded roads/homes, infrastructure damage, budget, and resilience scores strictly from the numerical simulator.

---

## 3. Failure Handling

Verified in [test_phase36_v2_2_integration.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase36_v2_2_integration.py):

1. **Missing ONNX with valid `.pth`:** Falls back cleanly from ONNX Runtime to `PYTORCH_V2_2` (`runtime_backend="PYTORCH_CPU"`).
2. **Missing or corrupted both `.onnx` & `.pth`:** Never crashes or pretends to return a CNN output; catches safely (`fallback_used=True`, `requested_mode="v2_2_navapur"`, `source="NUMERICAL_SIMULATOR_V1"`, explicit `fallback_reason`) and renders a visible amber `FALLBACK -> SIMULATOR` warning banner in the UI. Passing `fallback_on_error=False` raises `RuntimeError`.
3. **Relocation Invariance:** Exact `0.0 m` predicted depth difference verified across `simulator`, `v2_1_general`, and `v2_2_navapur`.

---

## 4. Regression & Preservation Checksums

### Files Created / Updated

- **Created:**
  - `ai/predictor_router.py`
  - `tests/test_phase36_v2_2_integration.py`
  - `docs/PHASE_3_6_V2_2_CONTROLLED_INTEGRATION_REPORT.md`
- **Modified (minimal integration updates):**
  - `game/main.py` (controller `model_mode` state + router callbacks)
  - `game/intelligence_centre.py` (3-way model selector pills + simulator comparison readout)
  - `game/what_if_screen.py` (router integration, side-by-side simulator reference strip, `4`-decimal mean depth precision)
  - `tests/test_phase13_polish.py` (updated line 53 default expectation from pre-integration `DEMO_PLACEHOLDER` `is_demo is True` to `NUMERICAL_SIMULATOR_V1` `is_demo is False`)

### Preserved Artifact Checksums (`SHA-256`, verified unchanged)

| Preserved File | SHA-256 |
| --- | --- |
| `ai/models/v2_1/flood_cnn_v2_1_best.pth` | `e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582` |
| `ai/models/v2_1/flood_cnn_v2_1.onnx` | `4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e` |
| `ai/models/v2_1/flood_cnn_v2_1.xml` | `862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5` |
| `ai/models/v2_1/flood_cnn_v2_1.bin` | `11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5` |
| `ai/models/v2_2/flood_cnn_v2_2_best.pth` | `9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163` |
| `ai/models/v2_2/flood_cnn_v2_2.onnx` | `eb1a4874e71538d0c918920c2c51a0e2d9339e91ba486b4a9875e95b38c6c46d` |
| `data/navapur_v1/navapur_dataset_pilot.npz` | `6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123` |
| `data/navapur_v1/navapur_dataset_pilot.json` | `21a6e61a7ad5943a32249ca43237fdd5b774373731d2156a75600dd801841737` |
| `data/navapur_v2_2_challenge/navapur_challenge_dataset.npz` | `667f6f342744b7e4c6a0f0cb7398f8c3fd7a8db208adbeb8d021fede5b0fc26c` |

### Test Results

- `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest tests/test_phase36_v2_2_integration.py -v`: **`5 passed`**
- Full regression suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`): **`106 passed, 2 skipped`** (`15` warnings from Pygame dummy renderer and legacy ONNX TorchScript exporter; the 2 existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible).

---

## 5. Known Limitations & Pending Work

1. **Intel Windows & OpenVINO IR Pending:** `ai/models/v2_2/flood_cnn_v2_2.xml`/`.bin` conversion and Intel OpenVINO CPU inference remain pending on an OpenVINO-enabled Intel Windows environment; on Apple Silicon macOS, V2.1 and V2.2 run via ONNX Runtime (`CPUExecutionProvider`) with PyTorch CPU fallback.
2. **Navapur-Specific Scope for V2.2:** V2.2 is valid strictly for Navapur's fixed `15×15` topology (`simulator` remains default, and General V2.1 remains available).
3. **Borderline `195 mm` Clogged-Drain Cell:** Retained from Phase 3.5 audit (`1` South clogged-drain cell at `0.4564 m` vs `0.45 m` threshold); clearly visible against the side-by-side Numerical Simulator comparison readout.
