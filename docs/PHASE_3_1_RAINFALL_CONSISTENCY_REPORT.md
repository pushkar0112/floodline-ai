# FLOODLINE AI — Phase 3.1: Rainfall & Scenario State Consistency Report

## 1. Previous Rainfall Flow & Discrepancy

Prior to Phase 3.1:
- `CityState.rainfall_mm` initialized from [data/city_config.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/city_config.json) (`145.0 mm`), and `WhatIfComparisonScreen`, `StormSimulationScreen`, `ResultsScreen`, and `CityPreparationScreen` read `city_state.rainfall_mm`.
- However, [IntelligenceCentreScreen](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py) maintained an independent local `self.scenario_rainfall` variable updated by clicking `100 mm`, `145 mm (Forecast)`, or `195 mm (Severe)`.
- Changing the rainfall preset in Intelligence Centre did **not** update `city_state.rainfall_mm`, causing:
  1. `WhatIfComparisonScreen` to compare baseline vs prepared city at the stale `city_state.rainfall_mm` instead of the selected preset.
  2. `StormSimulationScreen` and `ResultsScreen` to simulate `city_state.rainfall_mm` instead of the selected preset.
  3. `start_new_mission()` and `continue_mission()` to leave stale local `scenario_rainfall` active in Intelligence Centre when starting a fresh mission or loading a save.

---

## 2. Changes Implemented

- **[game/game_state.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/game_state.py):**
  - Added `CityState.set_rainfall(rainfall_mm: float)` enforcing finite non-negative rainfall, clearing stale `storm_results = None` when rainfall changes, updating `self.rainfall_mm`, and incrementing `self.revision`.
  - Hardened `CityState.load_from_dict()` to validate finite non-negative saved `rainfall_mm` so corrupt save files cleanly fail `load_from_file()` -> `False`.
- **[game/intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py):**
  - Removed the unsynchronized local `self.scenario_rainfall` attribute; exposed read-only `@property scenario_rainfall` delegating directly to `self.city_state.rainfall_mm`.
  - Updated `_set_rainfall()` to call `self.city_state.set_rainfall(rainfall_mm)` and immediately refresh `self.prediction`.
  - Updated `ensure_fresh()`, `refresh_prediction()`, and `update()` button highlight states to read `self.city_state.rainfall_mm` directly.
- **[game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py):**
  - Reset `self._baseline_summary = None` and `self._baseline_cache_key = None` inside `on_enter()` so mission restarts/loads always recompute the 12-step baseline comparison cleanly at current `city_state.rainfall_mm` while keeping frame-level draw caching intact.
- **[tests/test_rainfall_consistency.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_rainfall_consistency.py):**
  - Added 6 integration tests (`100`, `145`, `195` mm presets, cache invalidation, save/load, continue, new mission reset, invalid rainfall rejection, baseline vs prepared consistency, 12-step storm & results parity).

*Preserved untouched:* numerical simulator physics, CNN V2.1 weights/architecture, V2.1 encoder, intervention costs, save/load JSON structure, and existing screen layouts.

---

## 3. New Authoritative Rainfall Behaviour

- **`CityState.rainfall_mm` is the single source of truth** across the entire application.
- Selecting `100 mm`, `145 mm`, or `195 mm` in `IntelligenceCentreScreen` updates `city_state.rainfall_mm`, increments `city_state.revision`, invalidates cached `storm_results`, refreshes Intelligence Centre predictions immediately, invalidates `WhatIfComparisonScreen` caches (`_last_revision`, `_last_rainfall`, `_baseline_cache_key`) on entry, and sets the storm rainfall for `StormSimulationScreen` and `ResultsScreen` (both using `steps=12`, 3-hour duration).
- Switching between screens never alters `city_state.rainfall_mm`.

---

## 4. Save / Load & Lifecycle Verification

- **Start New Mission:** Initializes `rainfall_mm` from `data/city_config.json` (`145.0 mm`), clears stale caches, and updates both `IntelligenceCentreScreen` and `WhatIfComparisonScreen`.
- **Save & Continue Game:** Persists `city_state.rainfall_mm` to `data/saved_mission.json` and restores it cleanly across all screens (`IntelligenceCentreScreen` preset highlight, prediction, `WhatIfComparisonScreen` baseline/prepared predictions, `StormSimulationScreen`, and `ResultsScreen`).
- **Corrupt / Negative / NaN Rainfall Protection:** Both `CityState.set_rainfall()` and `CityState.load_from_dict()` reject invalid negative or non-finite values without mutating valid mission state.

---

## 5. Test Results

- **Phase 3.1 Rainfall Consistency Tests:**
  `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest tests/test_rainfall_consistency.py -v` -> **`6 passed, 5 warnings in 0.48s`**.
- **Full Main Regression Suite (`.venv`, external Reference parity active):**
  `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q` -> **`91 passed, 14 warnings in 3.90s`** (`0` failures, `0` skipped).

---

## 6. Remaining Issues / Next Considerations

1. **AI Inference Backend Alignment (Phase 4):** `IntelligenceCentreScreen` and `WhatIfComparisonScreen` still call `ai/inference.py` (`DEMO_PLACEHOLDER`), which has not yet been connected to `PredictorRouter` (V2.1 / V1 / Numerical Simulator Fallback).
2. **Threshold Visibility at Default Forecast (`145 mm`):** Once `NUMERICAL_SIMULATOR_V1` is active in Storm/Results, `100`, `145`, and `195 mm` produce peak depths below `0.45 m` (`0.24 / 0.35 / 0.43 m`); adding a higher extreme monsoon preset (e.g., `300+ mm` or continuous slider) may be helpful in future UI/router integration phases if players want to trigger threshold-crossing floods from preset buttons.
