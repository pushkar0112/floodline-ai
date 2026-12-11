# FLOODLINE AI — Teammate Integration Contract (Phase 11)

This document defines the authoritative software architecture and data contracts between:
- **Game Frontend** (`game/`)
- **AI Inference Module** (`ai/inference.py`, Intel OpenVINO / ONNX)
- **Flood Simulation Engine** (`simulation/flood_engine.py`, UI-independent)

> **Demo vs Real Mode:** Currently, `ai/inference.py` and `simulation/flood_engine.py` run deterministic **demo/placeholder implementations** (`"is_demo": True`, `"source": "DEMO_PLACEHOLDER"`). Both modules are wired with validation and safe fallback so the game never crashes if model files, OpenVINO runtime, or simulation fields are missing.

---

## 1. Shared `city_state` Input Schema

All integration entry points accept either a `game.game_state.CityState` instance or a plain JSON-serializable `dict` produced by `city_state.to_dict()`.

### Top-Level Fields
| Field | Type | Range / Values | Description |
|---|---|---|---|
| `city_name` | `str` | non-empty | City name (`"Navapur"`) |
| `grid_size` | `int` | `15` | Square grid dimension $N \times N$ |
| `budget_lakhs` | `int` | `0..120` | Remaining budget in INR Lakhs |
| `rainfall_mm` | `float` | `0.0..500.0` | Forecast or storm rainfall in mm |
| `districts` | `list[dict]` | 3 districts (`NORTH`, `CENTRAL`, `SOUTH`) | District bounds (`row_start`, `row_end`) |
| `grid` | `list[list[dict]]` | $15 \times 15$ tiles | Per-tile state objects |

### Per-Tile Fields (`grid[r][c]`)
| Field | Type | Range / Values | Description |
|---|---|---|---|
| `row`, `col` | `int` | `0..14` | Grid coordinates |
| `district_id` | `str` | `"NORTH"`, `"CENTRAL"`, `"SOUTH"` | District membership |
| `tile_type` | `str` | `"residential"`, `"road"`, `"park"`, `"drainage"`, `"empty"`, `"water"` | Underlying land use |
| `elevation_m` | `float` | `0.2..10.0` | Tile elevation in meters |
| `drainage_capacity` | `float` | `0.0..1.0` | Normalized drainage capacity |
| `drain_clogged` | `bool` | `true \| false` | Whether drainage tile is blocked |
| `households` | `int` | `>= 0` | Household count on residential tiles |
| `population` | `int` | `>= 0` | Resident count on residential tiles |
| `road_raised` | `bool` | `true \| false` | Road elevation intervention applied |
| `has_retention_pond` | `bool` | `true \| false` | Retention pond built on tile |
| `residents_relocated` | `bool` | `true \| false` | Households evacuated before storm |

---

## 2. AI Model Contract (`ai/inference.py`, Intel OpenVINO / ONNX)

### 2.1 Feature Tensor Specification (`build_model_input_tensor`)
The standardized input tensor fed to an OpenVINO IR (`.xml`) or ONNX (`.onnx`) model has shape `(1, 10, 15, 15)` and dtype `np.float32`:

| Channel | Feature Name | Dtype | Expected Range | Encoding / Normalization |
|---|---|---|---|---|
| `0` | `elevation_norm` | `float32` | `[0.0, 1.0]` | `clip(elevation_m / 10.0, 0.0, 1.0)` |
| `1` | `drainage_capacity` | `float32` | `[0.0, 1.0]` | `clip(drainage_capacity, 0.0, 1.0)` |
| `2` | `drain_clogged` | `float32` | `{0.0, 1.0}` | `1.0` if clogged else `0.0` |
| `3` | `has_retention_pond` | `float32` | `{0.0, 1.0}` | `1.0` if retention pond built else `0.0` |
| `4` | `road_raised` | `float32` | `{0.0, 1.0}` | `1.0` if raised road else `0.0` |
| `5` | `residents_relocated` | `float32` | `{0.0, 1.0}` | `1.0` if evacuated else `0.0` |
| `6` | `is_water_channel` | `float32` | `{0.0, 1.0}` | `1.0` if `tile_type == "water"` else `0.0` |
| `7` | `is_residential` | `float32` | `{0.0, 1.0}` | `1.0` if `tile_type == "residential"` else `0.0` |
| `8` | `is_impervious_road` | `float32` | `{0.0, 1.0}` | `1.0` if `tile_type == "road"` else `0.0` |
| `9` | `rainfall_norm` | `float32` | `[0.0, 1.0]` | Broadcast `clip(rainfall_mm / 300.0, 0.0, 1.0)` |

### 2.2 Raw Model Output Contract
An OpenVINO / ONNX model must output either:
- **Single-tensor output**: flood depth grid `(1, 1, 15, 15)`, `(1, 15, 15)`, or `(15, 15)` in meters (`float32`, finite, `>= 0.0`, clipped to `[0.0, 5.0]`). Risk scores are derived deterministically if not returned directly.
- **Two-tensor output** (optional): `[depth_grid_m, risk_grid]` where `risk_grid` has the same spatial shape and values in `[0.0, 1.0]`.

### 2.3 Risk Classification Thresholds
| Risk Level | Risk Score Range | Equivalent Land Depth Guide |
|---|---|---|
| `"LOW"` | `< 0.25` | `< 0.31 m` |
| `"MODERATE"` | `0.25 .. 0.449` | `0.31 – 0.56 m` |
| `"HIGH"` | `0.45 .. 0.649` | `0.56 – 0.81 m` |
| `"CRITICAL"` | `>= 0.65` | `>= 0.81 m` |

### 2.4 Public Prediction Interface
```python
def predict_flood_depth(
    city_state: CityState | dict,
    rainfall_mm: float,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
```
Returned dictionary schema (validated by `validate_prediction_output`):
- `"source"`: `"OPENVINO_MODEL"` (real) or `"DEMO_PLACEHOLDER"` (fallback)
- `"is_demo"`: `bool` (`False` only when real OpenVINO/ONNX inference succeeded)
- `"model_name"`: `str`
- `"fallback_reason"`: `str | None` (populated whenever real model loading/inference falls back to demo)
- `"rainfall_mm"`: `float`
- `"depth_grid_m"`: `np.ndarray`, `shape=(15, 15)`, `dtype=np.float32`, finite, `>= 0.0`
- `"risk_grid"`: `np.ndarray`, `shape=(15, 15)`, `dtype=np.float32`, finite, `[0.0, 1.0]`
- `"district_risks"`: `dict[str, dict]` for `"NORTH"`, `"CENTRAL"`, `"SOUTH"` (`risk_score`, `level`, `mean_depth_m`, `max_depth_m`)
- `"vulnerable_locations"`: `list[dict]` (top hotspots)
- `"recommendations"`: `list[str]` (1–4 model recommendations)

### 2.5 OpenVINO Loading, Error, and Fallback Rules
1. Model path resolution order: explicit `model_path` argument → `FLOODLINE_AI_MODEL_PATH` environment variable → `ai/models/flood_model.xml` → `ai/models/flood_model.onnx`.
2. If the model path does not exist, `openvino` is not installed, `core.compile_model(...)` raises, inference raises, or output fails `validate_prediction_output(...)` (wrong shape, `NaN`/`Inf`, negative depth), `predict_flood_depth` **never crashes**—it logs/records `fallback_reason` and returns valid `DEMO_PLACEHOLDER` output (`"is_demo": True`).

---

## 3. Flood Simulation Engine Contract (`simulation/flood_engine.py`)

`simulation/flood_engine.py` is **UI-independent** (must not import `pygame` or depend on screen classes).

### 3.1 Simulation Entry Point
```python
def run_flood_simulation(
    city_state: CityState | dict,
    rainfall_mm: float,
    steps: int = 12,
) -> dict[str, Any]:
```

### 3.2 Simulation Return Schema (normalized by `normalize_simulation_output`)
| Key | Type | Description |
|---|---|---|
| `"source"` | `str` | `"FLOOD_ENGINE_V1"` (real) or `"DEMO_PLACEHOLDER"` / `"DEMO_FALLBACK"` |
| `"is_demo"` | `bool` | `False` when real physics engine is active |
| `"fallback_reason"` | `str \| None` | Populated if invalid/failed simulation output triggered demo fallback |
| `"rainfall_mm"` | `float` | Storm rainfall in mm (`>= 0.0`) |
| `"steps"` | `int` | Number of simulation timesteps (`>= 1`) |
| `"flood_threshold_m"` | `float` | Authoritative land flooding threshold (`0.45 m`) |
| `"frames"` | `list[np.ndarray]` | Each frame `shape=(15, 15)`, `dtype=np.float32`, meters |
| `"final_depth_grid_m"` | `np.ndarray` | `shape=(15, 15)`, `dtype=np.float32`, equal to `frames[-1]` |
| `"summary"` | `dict` | Authoritative summary for live storm telemetry & Results |

### 3.3 `summary` and `district_metrics` Schema
- `flood_threshold_m` (`float`, `0.45`)
- `land_tiles` (`int`)
- `flooded_tiles` (`int`, sum of district `flooded_tiles`)
- `flooded_roads` (`int`)
- `flooded_buildings` (`int`)
- `households_affected` (`int`)
- `total_households` (`int`)
- `population_protected` (`int`)
- `total_population` (`int`)
- `infrastructure_damage_lakhs` (`float`)
- `budget_remaining_lakhs` (`int`)
- `resilience_score` (`int`, `0..100`)
- `district_metrics`: keyed by `"NORTH"`, `"CENTRAL"`, `"SOUTH"`, each with `flooded_tiles`, `land_tiles`, `households_affected`, `max_depth_m`, `mean_depth_m`.

### 3.4 District Intervention Entry Point
```python
def apply_intervention(
    city_state: CityState,
    district_id: str,
    intervention_type: str,
) -> dict[str, Any]:
```
Supported `intervention_type` values: `"clean_drains"`, `"build_retention_pond"`, `"raise_road"`, `"relocate_residents"`.
Returns `{"ok": bool, "district_id": str, "intervention_type": str, "tile": tuple[int, int] | None, "message": str, "budget_remaining": int}`.

---

## 4. Teammate Integration Checklist

1. **AI Model**: Export your trained PyTorch/TensorFlow/ONNX model accepting `(1, 10, 15, 15)` `float32` matching Section 2.1 and save it as `ai/models/flood_model.xml` (OpenVINO IR) or `ai/models/flood_model.onnx` (or set `FLOODLINE_AI_MODEL_PATH`).
2. **Verify OpenVINO**: Install `openvino>=2024.0` in the environment and run `pytest -v`. The Intelligence Centre & What-If banners will automatically switch from `SAMPLE / DEMO DATA MODE` to `CONNECTED AI MODEL` (`is_demo: False`).
3. **Flood Simulation**: Implement your solver inside `simulation/flood_engine.py:run_flood_simulation` returning the Section 3.2 dict with `"source": "FLOOD_ENGINE_V1"` and `"is_demo": False` (without importing `pygame`).
