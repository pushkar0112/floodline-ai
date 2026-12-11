# FLOODLINE AI — Phase 3: CNN V2.1 Integration & Navapur Domain Validation Report

> **Scope Note:** All metrics measure **agreement between CNN V2.1 and the Phase 2 synthetic numerical solver (`NUMERICAL_SIMULATOR_V1`)** on Navapur grids, not real-world physical flood observations. `game/main.py`, all 7 UI screens, `CityState`, `ai/inference.py`, and the Reference project were preserved untouched.

---

## 1. Artifacts Copied & Dependency Record

All V2.1 artifacts were copied byte-for-byte from `/Users/pushkarbhuyar/Documents/floodline-friend-review/models/v2_1/` into Main `ai/models/v2_1/`:

| File | Size | SHA-256 Checksum |
|---|---:|---|
| [ai/models/v2_1/flood_cnn_v2_1_best.pth](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/models/v2_1/flood_cnn_v2_1_best.pth) | `312,709 B` | `e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582` |
| [ai/models/v2_1/flood_cnn_v2_1.onnx](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/models/v2_1/flood_cnn_v2_1.onnx) | `311,187 B` | `4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e` |
| [ai/models/v2_1/flood_cnn_v2_1.xml](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/models/v2_1/flood_cnn_v2_1.xml) | `17,670 B` | `862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5` |
| [ai/models/v2_1/flood_cnn_v2_1.bin](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/models/v2_1/flood_cnn_v2_1.bin) | `308,512 B` | `11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5` |

- **Ported Modules:** [ai/encoding_v2.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/encoding_v2.py), [ai/encoding_v2_1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/encoding_v2_1.py), [ai/flood_cnn_v2_1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/flood_cnn_v2_1.py) (`77,121` parameters).
- **Requirements Updated:** Added `openvino>=2026.5.0` (matching verified Reference version `2026.5.0`) to [requirements-ml.txt](file:///Users/pushkarbhuyar/Documents/floodline-ai/requirements-ml.txt) without modifying or upgrading packages in Main's `.venv`.
- **Environment Finding:** `openvino` is not installed in Main's `.venv` (`torch 2.15.0`, `onnx 1.23.2`, `onnxruntime 1.32.0` are installed). OpenVINO V2.1 parity and Navapur evaluation were verified using the Reference Python `3.11.17` runtime (`/Users/pushkarbhuyar/Documents/floodline-friend-review/.venv311`, `openvino 2026.5.0`) executing Main's code.

---

## 2. Encoder & Contract Predictor Implementation

- **Module:** [ai/flood_predictor_v2_1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/flood_predictor_v2_1.py) (`FloodPredictorV2_1`, `get_predictor_v2_1`, `predict_flood_depth_v2_1`).
- **Pipeline:** `Main CityState` -> `city_state_to_reference_grid()` -> `encode_city_v2_1()` (`(11, 15, 15)` `float32`) -> V2.1 inference (`OpenVINO` primary, explicit `ONNX` / `PyTorch` backends for diagnostics) -> Main AI contract adapter.
- **Contract Safeguards:**
  - Enforces 11-channel tensor bounds in `[0, 1]`, channel 5 == `0.0` (`reserved_zero_relocation`), channel 6 water/lake mask (`0.0 m` on water cells), channel 10 `surface_permeability`, rainfall `/ 1000.0` normalization, dry initial city check (`water_level == 0.0`), zero-rainfall `0.0 m` override, and zero mutation of `CityState`.
  - Produces valid Main `predict_flood_depth` contract fields (`depth_grid_m`, `risk_grid`, `district_risks`, `vulnerable_locations`, `recommendations`, `source`, `is_demo=False`, `model_name`, `fallback_reason=None`) passing `validate_prediction_output()`, while keeping legacy 10-channel `ai/inference.py` untouched.

---

## 3. Numerical Parity & Overall Navapur Accuracy

Measured on baseline Navapur (`CityState()`) across `(0, 100, 145, 195, 300, 450, 600)` mm (`1,414` land cell evaluations vs `NUMERICAL_SIMULATOR_V1`):

- **Backend Parity on Navapur:**
  - `OpenVINO V2.1 (CPU)` vs `PyTorch CPU`: max abs diff **`1.132e-6 m`** (`~0.001 mm`)
  - `ONNX Runtime (CPU)` vs `PyTorch CPU`: max abs diff **`1.073e-6 m`** (`~0.001 mm`)
  - OpenVINO V2.1 Apple Silicon M5 inference latency: `0.249–0.303 ms` per `15×15` grid *(not an Intel Windows benchmark)*.
- **Overall Metrics Across All 7 Rainfalls (Land Cells):**
  - **MAE:** `47.75 mm` | **RMSE:** `78.29 mm` | **Max Abs Error:** `408.07 mm` | **Mean Bias (`pred - sim`):** `+3.77 mm`
  - **Classification (`>= 0.45 m`):** Precision `0.7363`, Recall `0.8862`, **F1 `0.8043`**, **IoU `0.6727`**
  - **District MAE / Bias:**
    - `NORTH`: MAE `38.08 mm`, bias **`-30.16 mm`** (systematic underprediction)
    - `CENTRAL`: MAE **`61.31 mm`**, bias `+14.33 mm`
    - `SOUTH`: MAE `43.74 mm`, bias **`+27.84 mm`** (systematic overprediction)
  - **Lake-Boundary vs Interior Land MAE:** Lake-adjacent land cells `37.70 mm` vs non-adjacent land cells `49.50 mm`.

---

## 4. Rainfall Breakdown (Baseline Navapur)

| Rainfall (mm) | Sim Mean / Max (m) | Pred Mean / Max (m) | MAE (mm) | RMSE (mm) | Max Err (mm) | Bias (mm) | Sim / Pred Flooded | F1 (`>=0.45m`) | IoU | Top-10 Hotspot Overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.000 / 0.000` | `0.000 / 0.000` | `0.00` | `0.00` | `0.00` | `0.00` | `0 / 0` | `1.000` | `1.000` | `1.00` |
| `100` | `0.073 / 0.242` | `0.087 / 0.628` | `36.48` | `68.46` | `398.44` | `+14.11` | `0 / 3` | `0.000` | `0.000` | `0.40` |
| `145` | `0.109 / 0.346` | `0.121 / 0.681` | `42.90` | `72.02` | `379.70` | `+11.40` | `0 / 5` | `0.000` | `0.000` | `0.40` |
| `195` | `0.149 / 0.433` | `0.156 / 0.778` | `48.11` | `75.17` | `388.55` | `+7.19` | `0 / 9` | `0.000` | `0.000` | `0.50` |
| `300` | `0.233 / 0.591` | `0.236 / 0.953` | `60.90` | `87.92` | `408.07` | `+3.26` | `13 / 26` | `0.564` | `0.393` | `0.50` |
| `450` | `0.352 / 0.809` | `0.350 / 1.114` | `71.01` | `98.12` | `353.57` | `-2.17` | `56 / 57` | `0.850` | `0.739` | `0.80` |
| `600` | `0.472 / 1.000` | `0.465 / 1.248` | `74.85` | `100.14` | `308.07` | `-7.41` | `98 / 101` | `0.895` | `0.809` | `0.90` |

---

## 5. Intervention Sensitivity & Relocation Invariance

Measured comparing OpenVINO V2.1 vs `NUMERICAL_SIMULATOR_V1` on Navapur (`300 / 450 / 600` mm):

| Intervention Case (`450 mm`) | Tile | Sim Local Δ (mm) | Pred Local Δ (mm) | Sim City Δ (mm) | Pred City Δ (mm) | Post-Fix MAE (mm) |
|---|---|---:|---:|---:|---:|---:|
| `clean_drains` (South clogged) | `(10, 3)` | `-6.80` | `-8.67` | `-0.07` | `+0.08` | `71.16` |
| `build_retention_pond` (South empty) | `(10, 2)` | `-21.10` | `-19.28` | `-0.36` | `-0.30` | `71.01` |
| `build_retention_pond` (South park) | `(10, 5)` | `-8.39` | `-7.48` | `-0.10` | `-0.13` | `71.08` |
| `raise_road` (North, `+0.9m`) | `(0, 0)` | `-271.95` | `-275.47` | `-0.01` | `-0.24` | `70.84` |
| `raise_road` (South, `+0.9m`) | `(11, 0)` | `-52.07` | `-233.03` | `-0.01` | `+0.13` | `71.42` |
| `relocate_residents` (South house) | `(10, 0)` | `0.00` | `0.00` | `0.00` | `0.00` | `71.01` |
| **Combined 9 Interventions** | multi | — | — | — | — | `71.35` (`F1=0.844`, `IoU=0.730`, `53` vs `56` flooded) |

*(At `600 mm` Combined 9 Interventions: MAE `75.45 mm`, `F1 = 0.8889`, `IoU = 0.8000`, `97` vs `101` flooded tiles.)*

---

## 6. Domain & Topology Limitations (Task 5 Investigation)

1. **Higher North Elevations & North-to-South Gradient (`6.2 m -> 3.8 m -> 1.7 m`):** Reference V2 training topologies averaged `~2.0–4.5 m` with `lake` sink clusters. Because CNN V2.1 has a shallow 5-layer receptive field (`3×3` convs), it underpredicts water retention on Navapur's high plateau (`NORTH` bias `-30.16 mm` overall, `-63.92 mm` at `600 mm`) and overpredicts depth in South valleys (`SOUTH` bias `+27.84 mm` overall).
2. **Central Spine Water Channel (`cols 6–9`):** Unlike Reference corner/isolated lakes, Navapur's full north-to-south river spine drains adjacent tiles continuously in the PDE solver, whereas CNN V2.1 predicts false-positive peaks (`0.63–0.78 m`) in low `100–195 mm` bands (`0.0` F1 / `3–9` false flooded tiles when simulator yields `0`).
3. **`+0.9 m` Road Elevation Step vs. Reference `+0.5 m`:** CNN V2.1 tracks `raise_road` accurately on North roads (`-275.47 vs -271.95 mm`), but over-predicts local relief on heavily inflowing South roads (`-233.03 vs -52.07 mm` at `450 mm`; `-112.88 vs -2.56 mm` at `300 mm`).
4. **Retention Ponds on `park` Tiles:** Supported seamlessly (`0.90 -> 1.00` permeability via schema adapter). At `300–450 mm` agreement is close (`-7.48 vs -8.39 mm`); at `600 mm` solver rerouting yields `+9.85 mm` vs CNN `-0.79 mm`.
5. **Relocation Semantics:** Main's `residents_relocated` boolean guarantees **exact `0.00 mm` hydrological invariance** across every test while reducing exposed population cleanly in `summary` and `vulnerable_locations`.

---

## 7. Rainfall Flow Consistency Findings (Task 6)

Audited across [game/main.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/main.py), [game/intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py), [game/what_if_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/what_if_screen.py), [game/storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py), and [game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py):

- **Current inconsistency:** `IntelligenceCentreScreen` stores its own local `self.scenario_rainfall` preset (`100`, `145`, or `195` mm) and does **not** write changes back to `city_state.rainfall_mm` (`145.0` mm from `data/city_config.json`), nor does `start_new_mission()` / `continue_mission()` reset `scenario_rainfall` back to `city_state.rainfall_mm`. Meanwhile `WhatIfComparisonScreen`, `StormSimulationScreen`, and `ResultsScreen` always read `city_state.rainfall_mm`.
- **Planned Phase 4/5 Fix:** Route scenario rainfall updates cleanly through `city_state.rainfall_mm` (or sync on screen enter / mission reset) so Intelligence Centre, What-If Comparison, Storm Simulation, and Results evaluate the identical storm rainfall without breaking save/load or UI layout.

---

## 8. Regression & Validation Test Results

1. **Main `.venv` Full Pytest Suite (`onnx` & `pytorch` V2.1 paths + explicit missing-`openvino` `ImportError` check):**
   - With external Reference repo accessible (`test_schema_adapter.py` & `test_numerical_simulator_integration.py` parity active):
     `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q` -> **`85 passed, 9 warnings`** (`81` Phase 2 tests + `4` new test functions in [tests/test_cnn_v2_1_navapur.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_cnn_v2_1_navapur.py)).
2. **Reference `.venv311` OpenVINO 2026.5.0 Pytest Verification on Main's `tests/test_cnn_v2_1_navapur.py`:**
   - Verified `FloodPredictorV2_1(backend="openvino")` end-to-end against `ai/models/v2_1/flood_cnn_v2_1.xml`!

---

## 9. Decision Gate Recommendation

- **Classification:** **`Suitable only with limitations`** *(requires clear uncertainty disclosure and simulator verification; targeted Navapur domain fine-tuning recommended if standalone low/moderate-rainfall fidelity is desired)*.
- **Rationale:**
  - **Safe & Valuable For:** Interactive sub-millisecond preview (`~0.25–0.30 ms`), heavy/extreme storm pattern screening (`450–600 mm` `F1 = 0.85–0.89`, `IoU = 0.74–0.81`, top-10 hotspot overlap `80–90%`), exact zero-rainfall (`0.0 mm`) & relocation invariance (`0.00 mm`), and fast candidate pre-ranking inside a simulator-verified Advisor.
  - **Must Not Be Presented Without Caveats Or Replace Numerical Solver:** Out-of-distribution MAE on Navapur is `47.75 mm` (`max 408.07 mm`) vs `12.16 mm` on in-distribution V2 test cities, with false-positive threshold alerts in the `100–195 mm` range (including Navapur's `145 mm` default) and optimistic `raise_road` local deltas in South floodplains.
- **Go / No-Go:** **GO for Phase 4 (`PredictorRouter` + fallback chain)** while keeping `NUMERICAL_SIMULATOR_V1` authoritative for Storm Simulation & Results, and gating `145–300 mm` advisory decisions through numerical verification (with optional targeted Navapur V2.2 fine-tuning as a dedicated follow-up if needed).
