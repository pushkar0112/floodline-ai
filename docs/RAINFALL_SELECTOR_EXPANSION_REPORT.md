# FLOODLINE AI — Rainfall Selector Expansion & Heavy Monsoon Report

## 1. Objective

Expand the Intelligence Centre rainfall selector from three scenarios (`100`, `145`, `195 mm`) to six standardized monsoon presets (`100`, `145`, `195`, `300`, `450`, `600 mm`) plus validated custom rainfall entry (`0–600 mm`), unified through `CityState.set_rainfall(rainfall_mm)` across every screen without altering Navapur geography, simulator physics, CNN weights, datasets, or save/load compatibility.

---

## 2. Implemented Changes

### Authoritative Rainfall State (`game/game_state.py`)
- Added `MAX_RAINFALL_MM = 600.0`, `RAINFALL_PRESETS`, and `classify_rainfall_forecast(rainfall_mm)`:
  - `0 – <120 mm`: `Light` / `"Light Monsoon Showers"` / `BLUE`
  - `120 – <170 mm`: `Forecast` / `"Pre-Monsoon Squall Watch"` / `ORANGE`
  - `170 – <240 mm`: `Severe` / `"Severe Monsoon Warning"` / `ORANGE`
  - `240 – <375 mm`: `Heavy` / `"Heavy Monsoon Downpour"` / `RED`
  - `375 – <525 mm`: `Extreme` / `"Extreme Monsoon Surge"` / `RED`
  - `525 – 600 mm`: `Catastrophic` / `"Catastrophic Deluge Alert"` / `CRITICAL`
- Updated `CityState.set_rainfall(rainfall_mm)` to:
  - Enforce finite `0.0 <= rain <= 600.0` mm (raising `ValueError` for negative, non-numeric/non-finite, or `> 600 mm` inputs).
  - Clear `storm_results = None` and call `reset_water_depths()` when rainfall changes so post-storm water depths cannot leak into subsequent scenarios.
  - Synchronize `weather_label` and `alert_level` automatically.
  - Increment `revision` so downstream screens refresh immediately.
- Updated `CityState.load_from_dict()` to validate saved `rainfall_mm` within `[0, 600] mm` while preserving existing mission save fields.

### Intelligence Centre Two-Row Selector & Custom Entry (`game/intelligence_centre.py`)
- Replaced the single-row 3-button control bar with a compact two-row layout beneath the city grid (`x=24..534`, leaving `Apply Fixes` visible and `Risk Scale` unclipped below):
  - Row 1 (`y=630`): `btn_light` (`100 mm • Light`), `btn_forecast` (`145 mm • Forecast`), `btn_extreme` (`195 mm • Severe`), custom text field (`custom_rainfall_rect`), and `btn_custom_apply` (`Set`).
  - Row 2 (`y=666`): `btn_heavy` (`300 mm • Heavy`), `btn_extreme_rain` (`450 mm • Extreme`), `btn_catastrophic` (`600 mm • Catastrophic`), and `btn_jump_prep` (`Apply Fixes`).
- Added `apply_custom_rainfall()` with click-to-focus, typing, `Enter`/`Escape`/`Backspace` support, and validation rejecting empty, non-numeric, negative, non-finite, or `> 600 mm` values via error toast without mutating `CityState.rainfall_mm`.
- Updated active status banner and `build_commissioner_advisor_notes()` to include the current forecast rainfall (`mm`) and severity label.

### Cross-Screen Synchronization (`game/dashboard.py`, `game/storm_screen.py`)
- `game/dashboard.py`: Styled Card B (`Monsoon Weather`) badge colors dynamically for `BLUE`, `GREEN`, `ORANGE`, `RED`, and `CRITICAL` alerts, and updated the Commissioner briefing mission line to display `self.city_state.rainfall_mm` dynamically rather than hardcoded `145 mm`.
- `game/storm_screen.py`: Added stale-rainfall detection in `StormSimulationScreen.update()` so if `city_state.rainfall_mm` changed after an earlier storm run, `reset_view()` clears stale `sim_data` automatically.
- `game/what_if_screen.py` & `game/results_screen.py`: Already read `city_state.rainfall_mm` directly with rainfall-keyed cache checks.

---

## 3. Heavy Monsoon Simulator Verification (Baseline Navapur, 12 Steps)

Verified with `simulation/flood_engine.py::run_flood_simulation` on a fresh baseline `CityState` across all six presets:

| Rainfall | Alert Level | Weather Label | Flooded Tiles (>= 0.45 m) | Flooded Roads | Flooded Homes | Households Affected | Mean Depth | Peak Depth | Resilience Score |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100 mm | BLUE | Light Monsoon Showers | 0 | 0 | 0 | 0 | 0.066 m | 0.242 m | 100 |
| 145 mm | ORANGE | Pre-Monsoon Squall Watch | 0 | 0 | 0 | 0 | 0.098 m | 0.346 m | 100 |
| 195 mm | ORANGE | Severe Monsoon Warning | 0 | 0 | 0 | 0 | 0.134 m | 0.433 m | 100 |
| 300 mm | RED | Heavy Monsoon Downpour | 13 | 6 | 6 | 148 | 0.209 m | 0.591 m | 86 |
| 450 mm | RED | Extreme Monsoon Surge | 56 | 23 | 20 | 480 | 0.316 m | 0.809 m | 50 |
| 600 mm | CRITICAL | Catastrophic Deluge Alert | 98 | 36 | 33 | 791 | 0.424 m | 1.000 m | 24 |

### Visual & 450 mm Scenario Inspection
Headless rendered screenshots of the 450 mm extreme scenario (`IntelligenceCentreScreen`, `CityPreparationScreen`, `StormSimulationScreen`, `ResultsScreen`) and custom 275 mm scenario (`IntelligenceCentreScreen`) confirmed:
- Zero overlap or clipped labels in the 2-row preset selector, custom box (`mm` unit indicator), `Apply Fixes`, and `Risk Scale` bar.
- Storm Simulation renders the completed 450 mm depth matrix identically across the North (14/68), Central (21/68), and South (21/66) districts (total `56` flooded land tiles, `23` flooded roads, `20` flooded homes, `0.81 m` peak surge), matching the Results screen (`450 mm`, score `50`, `480` households affected).

---

## 4. Files Modified / Added

- Modified: [game/game_state.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/game_state.py)
- Modified: [game/intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py)
- Modified: [game/dashboard.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/dashboard.py)
- Modified: [game/storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py)
- Added: [tests/test_rainfall_expansion.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_rainfall_expansion.py)
- Added: [docs/RAINFALL_SELECTOR_EXPANSION_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/RAINFALL_SELECTOR_EXPANSION_REPORT.md)

Unmodified per constraints: `data/city_config.json`, `simulation/flood_engine.py`, `simulation/numerical_solver_v1.py`, `ai/predictor_router.py`, `ai/models/*`, `data/navapur_*`.

---

## 5. Regression Test Suite Results

Command:
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q
```
- **Total:** `120 passed, 2 skipped` (`tests/test_rainfall_expansion.py` adds 4 regression tests covering all 6 presets, custom `0–600 mm` validation, multi-screen cache invalidation, `100–600 mm` simulator parity, and save/load persistence; remaining 2 skipped tests are existing environment-conditional OpenVINO IR tests).
