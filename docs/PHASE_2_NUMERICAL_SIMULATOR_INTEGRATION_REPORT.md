# FLOODLINE AI — Phase 2: Real Numerical Flood Simulator Integration Report

## 1. Solver Source Provenance

- **Reference Source:** `/Users/pushkarbhuyar/Documents/floodline-friend-review/simulation/flood_engine.py`
- **Reference SHA-256:** `72026de43fa9d40b78250057d838e22dd0d2b13fec39b239e876acd612afd29c`
- **Ported Destination (Self-Contained in Main):** [simulation/numerical_solver_v1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/numerical_solver_v1.py)
- **Strict Scope Compliance:**
  - Zero edits made to the Reference project.
  - Zero edits made to `game/main.py`, `game/city_map.py`, `game/dashboard.py`, `game/interventions_ui.py`, `game/intelligence_centre.py`, `game/what_if_screen.py`, `game/storm_screen.py`, `game/game_state.py`, `data/city_config.json`, `data/interventions.json`, or `ai/inference.py`.
  - No `openvino` installation; CNN V2.1 remains unintegrated until Phase 3+.

---

## 2. Files Created and Modified

### Created
- [simulation/numerical_solver_v1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/numerical_solver_v1.py) — Self-contained, UI-independent 3-hour numerical flood solver ported verbatim from Reference equations/constants.
- [tests/test_numerical_simulator_integration.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_numerical_simulator_integration.py) — Phase 2 physical, parity, intervention, and Results baseline-step consistency test suite (`10` test cases).
- [docs/PHASE_2_NUMERICAL_SIMULATOR_INTEGRATION_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/PHASE_2_NUMERICAL_SIMULATOR_INTEGRATION_REPORT.md) — This report.

### Modified
- [simulation/flood_engine.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/flood_engine.py) — Replaced `DEMO_PLACEHOLDER` frame generation inside `run_flood_simulation` with `CityState -> city_state_to_reference_grid -> numerical_solver_v1.run_flood_simulation -> compute_storm_summary`, returning `is_demo=False`, `source="NUMERICAL_SIMULATOR_V1"`, `fallback_reason=None`, and preserving `normalize_simulation_output` & `DEEP_FLOOD_THRESHOLD_M = 0.90` for raised roads. Removed unused `ai.inference` import.
- [game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py) — Fixed baseline comparison in `_refresh_baseline_summary()` from `steps=2` to `steps=12` to match `StormSimulationScreen`.
- Pre-integration tests updated for real non-demo physics (4 files):
  - [tests/test_contracts.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_contracts.py) (`is_demo is False`, `source == "NUMERICAL_SIMULATOR_V1"` on `run_flood_simulation`)
  - [tests/test_dataset_generation_and_validation.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_dataset_generation_and_validation.py) (uses explicit demo stub for blocking guard verification while verifying `run_flood_simulation` reports `simulator_ready=True`)
  - [tests/test_end_to_end_validation.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_end_to_end_validation.py) (uses `450.0 mm` stress storm where `>= 0.45 m` threshold floods occur and strategic corridor roads `(11,6)`/`(11,13)` avoid spillover)
  - [tests/test_storm_polish.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_storm_polish.py) (uses `450.0 mm` for flooded road/home threshold assertions)

---

## 3. Physics and Equations Preserved

All Reference solver constants and update rules in [simulation/numerical_solver_v1.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/numerical_solver_v1.py) match `/Users/pushkarbhuyar/Documents/floodline-friend-review/simulation/flood_engine.py` identically:

- `SIMULATION_DURATION_HOURS = 3.0`, `DEFAULT_SIMULATION_STEPS = 12`, `REFERENCE_STEP_HOURS = 0.25`.
- `DRAINAGE_RATE_M_PER_HOUR_AT_FULL_CAPACITY = 0.0015 / 0.25 = 0.006 m/h`.
- `REFERENCE_WATER_TRANSFER_FRACTION = 0.15`, `REFERENCE_SURFACE_DIFFERENCE_FRACTION = 0.10`.
- Per-step timestep scaling via `_scaled_fraction(ref_fraction, timestep_hours) = 1.0 - (1.0 - ref_fraction) ** (timestep_hours / 0.25)`.
- Per-step water balance per non-lake cell:
  - `rain_added = (rainfall_mm / 1000.0) / steps`
  - `infiltrated = rain_added * surface_permeability * 0.35`
  - `effective_drainage = (drainage_capacity / 100.0) * (1.0 - drainage_blockage)`
  - `drained = min(depth + rain_added - infiltrated, effective_drainage * 0.006 * timestep_hours)`
- Downhill redistribution (`_move_water`) to the lowest orthogonal neighbor (`elevation + depth`, or lake outlet), treating `"lake"` (mapped from Navapur `"water"`) cells as exact `0.0 m` zero-depth outlet sinks.

---

## 4. Adapter & Facade Integration

The execution flow inside [`run_flood_simulation`](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/flood_engine.py#L72-L108) is:

`CityState / dict` -> `city_state_to_reference_grid()` -> `numerical_solver_v1.run_flood_simulation()` -> `compute_storm_summary()`

Returned contract keys:
- `frames` (`12` × `(15, 15)` `float32` `ndarray`), `final_depth_grid_m` (`(15, 15)` `float32` `ndarray`)
- `flood_threshold_m` (`0.45`), `simulation_duration_hours` (`3.0`), `timestep_hours` (`0.25`), `steps` (`12`), `rainfall_mm`
- `summary` (from original `compute_storm_summary()`, preserving `households_affected`, `population_protected`, `infrastructure_damage_lakhs`, `budget_remaining_lakhs`, `resilience_score`, and the raised-road `DEEP_FLOOD_THRESHOLD_M = 0.90 m` rule)
- `district_metrics` (`summary["district_metrics"]` across `NORTH`, `CENTRAL`, `SOUTH`)
- `is_demo: False`, `source: "NUMERICAL_SIMULATOR_V1"`, `fallback_reason: None`

`normalize_simulation_output()` continues to emit `"is_demo": True`, `"source": "DEMO_FALLBACK"` only when an external provider supplies malformed/NaN/negative/missing simulation data.

---

## 5. Reference Parity Results

Verified on both baseline and 4-intervention-prepared Navapur grids across all 6 test rainfall levels `(0.0, 100.0, 145.0, 195.0, 300.0, 600.0)` mm in `test_parity_with_reference_numerical_solver`:
- **Ported `numerical_solver_v1` vs. Reference `flood_engine.py`:** Exact equality (`0.0 m` difference across all 12 frames, final grids, and solver summaries).
- **Facade `simulation/flood_engine.py` vs. Reference:** Matches within strict `float32` tolerance (`atol = 1e-6`, `rtol = 0.0`).

---

## 6. Navapur Rainfall Verification (`steps = 12`)

Measured on baseline unprepared `CityState()` (`land_tiles = 202`, `total_population = 5,724`):

| Rainfall (mm) | Mean Depth (m) | Peak Depth (m) | Flooded Land Tiles | Households Affected | Population Protected | Resilience Score | North Flooded | Central Flooded | South Flooded |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `0.0000` | `0.0000` | `0 / 202` | `0` | `5,724` | `100` | `0` | `0` | `0` |
| `100.0` | `0.0657` | `0.2415` | `0 / 202` | `0` | `5,724` | `100` | `0` | `0` | `0` |
| `145.0` | `0.0979` | `0.3458` | `0 / 202` | `0` | `5,724` | `100` | `0` | `0` | `0` |
| `195.0` | `0.1337` | `0.4329` | `0 / 202` | `0` | `5,724` | `100` | `0` | `0` | `0` |
| `300.0` | `0.2087` | `0.5911` | `13 / 202` | `148` | `5,132` | `86` | `2` | `4` | `7` |
| `600.0` | `0.4239` | `0.9997` | `98 / 202` | `791` | `2,560` | `24` | `30` | `30` | `38` |

*Physical observation:* Because the Reference solver distributes total rainfall (`rainfall_mm / 1000.0` m) minus infiltration and drainage over a 3-hour storm, Navapur's default pre-monsoon `145.0 mm` forecast produces shallow runoff (`0.3458 m` peak) without crossing the `0.45 m` inundation threshold; extreme storm runoff crosses `0.45 m` around `~210–300+ mm`, matching the Reference solver's `0–1000 mm` design scale.

---

## 7. Intervention & Population Exposure Results (`450.0 mm`, `steps = 12`)

Baseline at `450.0 mm`: mean depth `0.31608 m`, peak `0.8087 m`, `flooded = 56`, `roads = 23`, `households_affected = 480`, `population_protected = 3,804`, `resilience_score = 50`.

1. **Clean Drains** at `(10, 3)` (`drain_clogged=True -> False`, `drainage_blockage 0.45 -> 0.0`, `drainage_capacity 32.0 -> 92.0`):
   - Local depth drops `0.65769 m -> 0.65090 m`; mean grid depth drops `0.316083 m -> 0.316024 m`.
2. **Build Retention Pond** at `(10, 2)` (`has_retention_pond=True`, `surface_permeability 0.50 -> 0.90`, `drainage_capacity 45.0 -> 96.0`):
   - Local depth drops `0.46137 m -> 0.44028 m`; mean depth drops `0.316083 m -> 0.315762 m`; `flooded_tiles` improves `56 -> 55`.
3. **Raise Road** (preserving Main's `+0.9 m` elevation boost & `0.90 m` threshold):
   - Strategic corridor road `(11, 6)`: local depth drops `0.61804 m -> 0.17507 m`; `flooded_roads` improves `23 -> 22`; `flooded_tiles` improves `56 -> 55`.
   - Hydraulic displacement verified on `(11, 2)` (`0.631 m -> 0.172 m`): displaced runoff slightly raises orthogonal neighbor depth, confirming real Reference water-redistribution physics were preserved rather than suppressed.
4. **Relocate Residents** at `(10, 0)`:
   - Exact **`0.000000 m`** hydrological depth change across all `15×15` cells.
   - `population` and `households` remain unmutated while `households_affected` improves `480 -> 454` and `population_protected` increases `3,804 -> 3,908` via `residents_relocated=True`.

---

## 8. Baseline Step Consistency

- Inspected `game/storm_screen.py` (`total_steps = 12`), `game/results_screen.py`, and `game/what_if_screen.py`.
- Fixed `ResultsScreen._refresh_baseline_summary()` ([game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py#L66-L70)) from `steps=2` to `steps=12`.
- Verified in `test_results_screen_baseline_uses_12_steps_matching_storm`: with zero interventions deployed, `ResultsScreen` baseline and prepared `StormSimulationScreen` metrics are identical across all summary and district fields.

---

## 9. Regression Test Results

- **Full test suite with Reference cross-repo parity enabled:**
  `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q` -> **`81 passed, 9 warnings in 2.86s`** (`0` failures, `0` skipped).
- **Full test suite inside restricted sandbox (Reference parity & encoder tests safely skipped):**
  `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q` -> **`79 passed, 2 skipped, 9 warnings in 2.39s`** (`0` failures).

---

## 10. Known Limitations & Remaining Scope

1. **AI Inference Still Pending Phase 3+:** `ai/inference.py` (used by `IntelligenceCentreScreen` and `WhatIfComparisonScreen`) still executes `DEMO_PLACEHOLDER` predictions and has not yet been connected to `PredictorRouter` or CNN V2.1 (`flood_engine` and `ai/inference` currently diverge until Phase 3/4).
2. **Low-Intensity Default Storm Threshold:** At `145.0 mm` (Navapur's pre-monsoon forecast), the Reference physics engine yields `0` cells `>= 0.45 m`, whereas the current UI dashboard cards display baseline flooding clearly once heavy monsoon rainfall (`300+ mm`) is simulated.
3. **Numerical Solver Calibration:** As documented in the Reference source, `numerical_solver_v1.py` uses game-scale prototype parameters and is not calibrated against physical hydrological gauge data.
