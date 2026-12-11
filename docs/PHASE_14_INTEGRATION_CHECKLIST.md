# FLOODLINE AI — Phase 14 Teammate Integration Checklist

This checklist defines exact ownership boundaries, file locations, model/engine contracts, and verification commands for connecting the trained **Intel OpenVINO AI model** and **hydrodynamic flood simulation engine** into the FLOODLINE AI game.

---

## 1. File Ownership Boundaries

### Game / Client Developer Files (Do Not Overwrite)
- `game/main.py`, `game/settings.py`, `game/game_state.py`, `game/ui_components.py`
- `game/menu.py`, `game/city_map.py`, `game/dashboard.py`, `game/interventions_ui.py`
- `game/intelligence_centre.py`, `game/what_if_screen.py`, `game/storm_screen.py`, `game/results_screen.py`
- `data/city_config.json`, `data/interventions.json`
- `tests/fixtures/synthetic_integration_fixtures.py`, `tests/*`

### AI / Flood-Engine Developer Files (Teammate Deliverables)
- **Trained Model Artifacts**:
  - `ai/models/flood_model.xml` + `ai/models/flood_model.bin` (OpenVINO IR — preferred), **or**
  - `ai/models/flood_model.onnx` (ONNX loaded by OpenVINO), **or** custom path via `FLOODLINE_AI_MODEL_PATH`.
- **Simulation Solver**:
  - Real hydrodynamic implementation inside `simulation/flood_engine.py` (`run_flood_simulation`, keeping it independent of `pygame` and preserving `validate_simulation_output` / `normalize_simulation_output` / `compute_storm_summary`).
- **Evaluation Ground-Truth Dataset** (for Phase 12/14 model evaluation):
  - `.npz` or `.json` file containing `depth_true` (`(15, 15)` float32, meters) and/or `risk_labels` (`(15, 15)` strings in `{"LOW", "MODERATE", "HIGH", "CRITICAL"}`).

---

## 2. AI Model Contract

- **Model Location**: `ai/models/flood_model.xml` (with `.bin`) or `ai/models/flood_model.onnx`
- **Input Tensor Shape & Dtype**: `(1, 10, 15, 15)`, `np.float32`, all values normalized to `[0.0, 1.0]`
- **Exact 10-Channel Input Feature Order** (`ai/inference.py:MODEL_FEATURE_NAMES`):
  1. `0`: `elevation_norm` — `clip(elevation_m / 10.0, 0.0, 1.0)`
  2. `1`: `drainage_capacity` — `clip(drainage_capacity, 0.0, 1.0)`
  3. `2`: `drain_clogged` — `1.0` if clogged else `0.0`
  4. `3`: `has_retention_pond` — `1.0` if retention pond built else `0.0`
  5. `4`: `road_raised` — `1.0` if road raised else `0.0`
  6. `5`: `residents_relocated` — `1.0` if residents evacuated else `0.0`
  7. `6`: `is_water_channel` — `1.0` if `tile_type == "water"` else `0.0`
  8. `7`: `is_residential` — `1.0` if `tile_type == "residential"` else `0.0`
  9. `8`: `is_impervious_road` — `1.0` if `tile_type == "road"` else `0.0`
  10. `9`: `rainfall_norm` — `clip(rainfall_mm / 300.0, 0.0, 1.0)`
- **Expected Model Outputs**:
  - **Tensor 0 (Required)**: Predicted flood depth in meters, shape `(1, 1, 15, 15)`, `(1, 15, 15)`, or `(15, 15)`, `float32`, finite (`no NaN/Inf`), `>= 0.0`.
  - **Tensor 1 (Optional)**: Normalized flood risk score in `[0.0, 1.0]`, same spatial shape. (If omitted, derived from `clip(depth_grid_m / 1.25, 0.0, 1.0)`.)
- **Mode Flags**: When OpenVINO inference succeeds, `predict_flood_depth` sets `"is_demo": False`, `"source": "OPENVINO_MODEL"`, and `"fallback_reason": None`.

---

## 3. Flood Simulation Engine Contract

- **Function Signature**:
  ```python
  def run_flood_simulation(
      city_state: CityState | dict,
      rainfall_mm: float,
      steps: int = 12,
  ) -> dict[str, Any]:
  ```
- **Required Simulation Return Fields**:
  - `"source"`: `"FLOOD_ENGINE_V1"` (set `"is_demo": False`)
  - `"is_demo"`: `False`
  - `"rainfall_mm"`: `float` (`>= 0.0`)
  - `"steps"`: `int` (`>= 1`)
  - `"flood_threshold_m"`: `0.45`
  - `"frames"`: `list[np.ndarray]`, each `shape=(15, 15)`, `dtype=float32`, finite, `>= 0.0` meters
  - `"final_depth_grid_m"`: `np.ndarray`, `shape=(15, 15)`, `dtype=float32`, finite, `>= 0.0` meters (`frames[-1]`)
  - `"summary"`: dict containing:
    - `flooded_tiles`, `land_tiles`, `flooded_roads`, `flooded_buildings`
    - `households_affected`, `total_households`, `population_protected`, `total_population`
    - `infrastructure_damage_lakhs`, `budget_remaining_lakhs`, `resilience_score` (`0..100`)
    - `district_metrics`: keys `"NORTH"`, `"CENTRAL"`, `"SOUTH"`, each with `flooded_tiles`, `land_tiles`, `households_affected`, `max_depth_m`, `mean_depth_m`

---

## 4. Verification & Integration Test Commands

### Run Full Integration & Game Test Suite (Cross-Platform)
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy pytest -v
```

### Run OpenVINO Verification on Intel Windows Target
```powershell
# 1. Activate Python 3.11 venv and install OpenVINO
.venv\Scripts\activate
pip install openvino

# 2. Verify model loading, CPU inference latency, and ground-truth metrics
python -m ai.validate_model `
  --model-path ai\models\flood_model.xml `
  --eval-data data\eval_ground_truth.npz `
  --device CPU `
  --report-out docs\MODEL_EVALUATION_REPORT.md

# 3. Run full pytest suite on Windows
set SDL_VIDEODRIVER=dummy
set SDL_AUDIODRIVER=dummy
pytest -v

# 4. Launch interactive Pygame window to inspect CONNECTED AI MODEL mode
python -m game.main
```

---

## 5. Required Evaluation Data Format

Provide `data/eval_ground_truth.npz` (or `.json`) for `ai.validate_model`:
- `depth_true`: NumPy `float32` array of shape `(15, 15)` in meters (used for **MAE** and **RMSE**).
- `risk_labels`: NumPy string array of shape `(15, 15)` with values in `{"LOW", "MODERATE", "HIGH", "CRITICAL"}` (used for **Accuracy**, **Macro-F1**, and per-class **Precision / Recall**).

---

## 6. Known Limitations

1. Demo fallback (`DEMO_PLACEHOLDER` / `DEMO_FALLBACK`) remains active whenever no model file is present, `openvino` is missing, or model/simulation outputs fail validation.
2. Live Intel CPU OpenVINO execution and real ground-truth accuracy benchmarks cannot be measured on non-Intel development machines or before the teammate delivers the trained model and evaluation dataset.
3. `apply_intervention(city_state, district_id, intervention_type)` applies district-level interventions via the tile rules in `data/interventions.json`; if the real flood engine introduces custom district-wide modifiers, keep the return dictionary schema unchanged.
