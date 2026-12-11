# FLOODLINE AI — Dataset Generation Feasibility & Implementation Plan

**Inspection Scope:** `simulation/flood_engine.py`, `ai/inference.py`, `game/game_state.py`, `game/city_map.py`, `data/city_config.json`, `data/interventions.json`, and `docs/INTEGRATION_CONTRACT.md`.

---

## 1. Answers to Feasibility Questions

### 1. What exact function executes the numerical flood simulation?
`run_flood_simulation` in `simulation/flood_engine.py` (lines 71–124).

### 2. What arguments does it require?
```python
run_flood_simulation(
    city_state: CityState | dict[str, Any],
    rainfall_mm: float,
    steps: int = 12,
) -> dict[str, Any]
```
- `city_state`: A `CityState` instance or a JSON-compatible dictionary matching `CityState.to_dict()`.
- `rainfall_mm`: Total storm rainfall in millimeters (`float`).
- `steps`: Number of simulation timesteps to return (`int`, clamped to `>= 2`, default `12`).

### 3. What is the exact structure of the city state?
Defined in `game/game_state.py` (`CityState.to_dict()`) and `docs/INTEGRATION_CONTRACT.md`:
- **Top-level keys:** `city_name` (`str`), `grid_size` (`15`), `initial_budget_lakhs` (`int`), `budget_lakhs` (`int`), `countdown_seconds` (`float`), `weather_label` (`str`), `rainfall_mm` (`float`), `alert_level` (`str`), `districts` (`list[dict]`, 3 entries for `NORTH`, `CENTRAL`, `SOUTH`), and `grid` (`15 × 15` nested `list[list[dict]]`).
- **Per-tile keys (`grid[r][c]`):** `row`, `col`, `district_id`, `tile_type` (`"residential" | "road" | "park" | "drainage" | "empty" | "water"`), `elevation_m`, `drainage_capacity`, `drain_clogged`, `households`, `population`, `road_raised`, `has_retention_pond`, `residents_relocated`, `interventions_applied`, and `water_depth_m`.

### 4. How can we programmatically create a new 15×15 city configuration?
Two clean paths exist:
1. **Via `CityState` (`game/game_state.py`)**: Instantiate `CityState()` (loads `data/city_config.json`), then deterministically perturb `tile.elevation_m`, `tile.drainage_capacity`, `tile.drain_clogged` (or modify `tile_type`, `households`, `population`), and refresh `baseline_grid_snapshot`. (This is already implemented in `ai/training/generate_dataset.py:build_scenario_city_state`.)
2. **Pure `dict` construction**: Load `data/city_config.json` directly and construct the `grid` list-of-lists dictionary without importing `game.*` (verified in standalone execution).

### 5. How are the 10 input channels constructed?
In `ai/inference.py:build_model_input_tensor` (lines 52–75), producing shape `(1, 10, 15, 15)` (`np.float32`, clipped to `[0.0, 1.0]`):
- `0` `elevation_norm`: `clip(elevation_m / 10.0, 0.0, 1.0)`
- `1` `drainage_capacity`: `clip(drainage_capacity, 0.0, 1.0)`
- `2` `drain_clogged`: `1.0` if `drain_clogged` else `0.0`
- `3` `has_retention_pond`: `1.0` if `has_retention_pond` else `0.0`
- `4` `road_raised`: `1.0` if `road_raised` else `0.0`
- `5` `residents_relocated`: `1.0` if `residents_relocated` else `0.0`
- `6` `is_water_channel`: `1.0` if `tile_type == "water"` else `0.0`
- `7` `is_residential`: `1.0` if `tile_type == "residential"` else `0.0`
- `8` `is_impervious_road`: `1.0` if `tile_type == "road"` else `0.0`
- `9` `rainfall_norm`: `clip(rainfall_mm / 300.0, 0.0, 1.0)` broadcast across all `(15, 15)` cells.

### 6. Can we reuse the exact input tensor builder from `ai/inference.py`?
**Yes.** `build_model_input_tensor(city_state, rainfall_mm)` is self-contained (depends only on `numpy` and the `city_state` schema) and does not import `pygame` or require an OpenVINO model. Reusing it guarantees zero training/inference preprocessing skew.

### 7. What does the simulator return, and where is the final 15×15 flood-depth grid?
`run_flood_simulation` returns a dictionary with keys:
`source`, `is_demo`, `fallback_reason`, `rainfall_mm`, `steps`, `flood_threshold_m`, `frames`, `final_depth_grid_m`, and `summary`.
- The final 15×15 flood-depth grid (in meters, `np.ndarray`, `shape=(15, 15)`, `dtype=float32`) is at **`result["final_depth_grid_m"]`** (which also equals `result["frames"][-1]`).

### 8. Can the simulator run independently without launching Pygame?
**Yes.**
- `simulation.flood_engine` and `ai.inference` do **not** import `pygame` at module load or during `run_flood_simulation(city_dict, ...)` / `build_model_input_tensor(city_dict, ...)` (`'pygame' in sys.modules == False` verified directly).
- Note: `game/game_state.py` imports `game/settings.py`, which imports `pygame` at module top (`game/settings.py` line 7), though it does **not** initialize a Pygame window (`pygame.display.set_mode` is only called in `game/main.py`). Passing plain `dict`s avoids importing `pygame` altogether; using `CityState` runs headless without opening any window.

### 9. Can we reset the city state between scenarios?
**Yes.** Call `city_state.load_from_config()` (or instantiate a fresh `CityState()` / `deepcopy` a base dict) and call `city_state.reset_water_depths()` between scenarios so budget, tile flags, intervention history, and `water_depth_m` are completely isolated per scenario.

### 10. Can we vary rainfall and all four interventions programmatically?
**Yes.**
- **Rainfall:** Pass any `rainfall_mm` (`float`) to `run_flood_simulation(city_state, rainfall_mm, steps=...)` and `build_model_input_tensor(city_state, rainfall_mm)`.
- **All four interventions (`data/interventions.json`):**
  - Tile-targeted: `game/interventions_ui.py:apply_tile_intervention(city_state, row, col, spec)` for `clean_drains`, `build_retention_pond`, `raise_road`, and `relocate_residents`.
  - District-level: `simulation/flood_engine.py:apply_intervention(city_state, district_id, intervention_type)`.
  - Or pure dict mutations matching `data/interventions.json` (`drain_clogged=False` + `drainage_capacity=0.92`, `has_retention_pond=True` + `drainage_capacity=0.96`, `road_raised=True` + `elevation_m += 0.9`, `residents_relocated=True`).

### 11. Is the existing simulator sufficiently complete to generate valid paired training examples, or does it currently return demo/fallback results?
**It currently returns demo/fallback results (`"is_demo": True`, `"source": "DEMO_PLACEHOLDER"`).**
Inspecting `simulation/flood_engine.py` lines 78–80 confirms that `run_flood_simulation` currently delegates to `ai/inference.py:predict_flood_depth` (the deterministic heuristic fallback) and interpolates frames toward that heuristic depth grid. It is **not** yet the teammate's independent hydrodynamic flood solver.
- **Implication:** Generating `data/flood_dataset.npz` right now from the placeholder engine would train a CNN solely to imitate the placeholder heuristic, not physical flood dynamics. Therefore, production dataset generation must remain gated on `is_demo == False` (real simulator integrated).

---

## 2. Implementation Plan for Dataset Generation (`data/flood_dataset.npz` & `.json`)

The dataset generation interface (`ai/training/generate_dataset.py`) and validator (`ai/training/validate_dataset.py`) are already scaffolded and ready for the teammate's real simulator. Once the teammate replaces `simulation/flood_engine.py:run_flood_simulation` with the real hydrodynamic solver (`"is_demo": False`, `"source": "FLOOD_ENGINE_V1"`):

1. **Seed Independent City Topologies (`group_ids`):**
   - Generate `200–500` independent base city configurations (`base_seed` values) by varying non-water tile elevations, drainage capacities, and initial clogged-drain patterns, assigning each base topology a unique `group_id` (`city_seed_XXXX`).
2. **Enumerate Rainfall & Intervention Scenarios per Group:**
   - For each base topology, sample `5–10` combinations of rainfall (`60–240 mm`) and intervention plans (baseline, single interventions, and combined interventions across North/Central/South), yielding `1,000–5,000` paired scenarios.
3. **Paired Input/Target Extraction:**
   - Reset/construct a fresh scenario state `city_state` (never leaking state across runs).
   - Build `inputs[i]` via `ai.inference.build_model_input_tensor(city_state, rainfall_mm)[0]` → `(10, 15, 15)` `float32`.
   - Execute `sim_out = run_flood_simulation(city_state, rainfall_mm=rainfall_mm, steps=12)`.
   - Verify `sim_out["is_demo"] is False` and `validate_simulation_output(sim_out)` passes.
   - Store `targets[i] = sim_out["final_depth_grid_m"]` → `(15, 15)` `float32`, guaranteed to come from the exact same scenario state and rainfall as `inputs[i]`.
4. **Save & Validate Artifacts:**
   - Write `data/flood_dataset.npz` (`inputs`, `targets`, `group_ids`) and `data/flood_dataset.json` (`dataset_version`, `simulator_version`, `sample_count`, `unique_group_count`, `steps`, `feature_names`, `rainfall_levels_mm`, `scenarios`, `created_at_utc`).
   - Run `python -m ai.training.validate_dataset --dataset data/flood_dataset.npz --report-out docs/DATASET_READINESS_REPORT.md` to confirm `VALIDATED` status and zero group/topology leakage across the 70/15/15 split before starting CNN training.

---

## 3. Finalized Generator Readiness Status

### What Is Implemented
- **`ai/training/generate_dataset.py`:**
  - Uses `ai.inference.build_model_input_tensor` directly without duplicating 10-channel preprocessing.
  - Starts every scenario from a fresh independent `CityState()` (`build_scenario_city_state`) and shares identical `group_id` (`city_seed_XXXX`) across variants of the same base city.
  - Strictly rejects `is_demo=True`, `source="DEMO_PLACEHOLDER"`, `source="DEMO_FALLBACK"`, missing/invalid simulation output, wrong dimensions, `NaN`, `Inf`, and negative target depths (`_validate_simulator_response`, `_validate_input_tensor`).
  - Records full per-scenario metadata (`city_seed`, `group_id`, `rainfall_mm`, `interventions`, `steps`, `simulator_version`).
  - Includes non-destructive `--dry-run` mode (`run_dataset_dry_run`) verified on 6 scenarios across 3 groups (`(6, 10, 15, 15) float32`, `files_written=false`, `simulator_ready=false` because `simulation/flood_engine.py` still returns `DEMO_PLACEHOLDER`).
- **`ai/training/validate_dataset.py` & `ai/training/dataset.py`:**
  - Validates NPZ tensors, dtypes, ranges, JSON metadata, per-scenario metadata consistency, and zero group/topology leakage across the 70/15/15 split.

### What Is Still Pending
- Replacing `DEMO_PLACEHOLDER` inside `simulation/flood_engine.py:run_flood_simulation` with the teammate's real numerical flood simulator (`is_demo=False`, `source="FLOOD_ENGINE_V1"`).
- Generating `data/flood_dataset.npz` and `data/flood_dataset.json` (`1,000–5,000` paired scenarios) and running production CNN training.

### Ready to Consume Real Numerical Simulator?
**Yes.** Once `simulation/flood_engine.py:run_flood_simulation` returns `is_demo=False` and valid `(15, 15)` `float32` `final_depth_grid_m` outputs, `python -m ai.training.generate_dataset` can immediately generate the paired dataset with zero changes to game screens or integration contracts.
