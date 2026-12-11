# FLOODLINE AI — Phase 5.0: Intelligent Protection Planner Report

## 1. Objective

Phase 5.0 deepens the flood-management strategy loop of FLOODLINE AI by letting the Commissioner inspect risk across city subsystems, preview exact 12-step simulator counterfactuals before spending budget, compare up to three eligible target locations side-by-side, and read clearly attributed simulator vs heuristic vs advisory CNN recommendations.

No campaign missions, model weights, training datasets, intervention prices, or solver physics were modified.

---

## 2. Architecture Overview

### Core Engine — [`game/protection_planner.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/protection_planner.py)

1. **Isolated Cloning & Caching (`clone_city_state_isolated`, `PlannerSimulatorCache`):**
   - Deep-copies `CityState` via `to_dict()` / `load_from_dict()`, clears transient `water_depth_m` via `reset_water_depths()`, and caches 12-step `run_flood_simulation()` runs keyed by physical geometry + rainfall.
   - Guarantees zero mutation to the player's live `CityState`, `budget_lakhs`, `intervention_history`, or mission saves, and zero floodwater accumulation between preview runs.

2. **Selectable City Risk Analysis Overlays (`compute_risk_overlay_data`):**
   - `none` (`Off`): Clean city terrain and structures.
   - `flood_depth` (`Flood Depth`): Normalized 12-step simulator final depth heatmap across Navapur land cells.
   - `household_exposure` (`Exposure`): Occupied non-relocated residential exposure weighted against the `0.45 m` flooding threshold (non-residential cells masked transparently).
   - `clogged_drainage` (`Drainage`): Highlights clogged drains (`<= 40%` capacity) in red vs clean drains / retention ponds in green.
   - `road_vulnerability` (`Roads`): Highlights submerged unraised roads (`>= 0.45 m`), shallow wet roads (`0.12–0.45 m`), and elevated passable roads.
   - `intervention_eligibility` (`Eligibility`): Highlights legal targets for the active intervention card or all currently affordable options.
   - Accessible directly in **City Preparation** (`overlay_buttons` + `[V]` hotkey) and **Full Map Mode** (`btn_overlay` + `[V]` hotkey), and supported in both isometric and orthographic renderers ([`isometric_city_map.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py), [`city_map.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py)).

3. **Pre-Deployment Counterfactual Preview (`evaluate_intervention_counterfactual`):**
   - Evaluates State A (current prepared city) and State B (cloned city + proposed intervention) with identical rainfall using `run_flood_simulation(..., steps=12)`.
   - Integrated directly into [`InterventionsPanel.request_tile_deployment`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/interventions_ui.py) and rendered inside the Confirmation Dialog before money is spent:
     - Location, district, intervention name, cost, and remaining budget after deployment
     - Current vs projected affected households (`households_protected`)
     - Current vs projected flooded homes and flooded roads
     - Current vs projected mean and peak land water depth
     - **Separate Relocation Accounting:** Reports `households_relocated`, `people_relocated`, exposure change, and physical flood-depth delta separately without double counting.
     - **Investment Efficiency:** Computes `cost_lakhs / additional_households_protected` as a labelled comparison metric when positive, or states `"No measurable household exposure reduction at this rainfall"` honestly.

4. **Up-to-3 Candidate Location Comparison (`compare_candidate_locations`, `suggest_top_eligible_candidates`):**
   - Triggered via **`Compare 0/3`** (click up to 3 eligible tiles on the map), **`Add to Compare`** inside any preview dialog, or **`Top 3`** inside [`InterventionsPanel`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/interventions_ui.py).
   - Displays numbered map pins (`#1`, `#2`, `#3 BEST`) and a structured 6-column comparison table (Location, District, Cost, Household Impact + Efficiency, Physical Flood, Remaining Budget), highlighting the best simulator-verified outcome without auto-deploying.

5. **Commissioner Advisor Attribution (`build_structured_advisor_report` in [`game/protection_planner.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/protection_planner.py) & [`game/intelligence_centre.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py)):**
   - Identifies the highest-exposure district, deepest occupied residential blocks, clogged drains, flooded road corridors, and candidate interventions.
   - Explicitly separates `SIMULATOR-MEASURED` facts, `HEURISTIC SUGGESTION` hints, and `ADVISORY CNN ONLY` forecasts.

---

## 3. Observed Simulator Counterfactual Results (`450 mm` Mission 2 Baseline)

Measured directly using the authoritative 12-step `NUMERICAL_SIMULATOR_V1` on Navapur (`budget = ₹120L`, `rainfall = 450.0 mm`, zero prior deployments):

| Intervention | Location | Cost | Households Exposed (Before -> After) | Flooded Roads / Tiles (Before -> After) | Mean Land Depth | Comparison Efficiency Metric |
|---|---|---:|---|---|---|---|
| Clean Drains | `(10, 3)` SOUTH | ₹8L | `480 -> 480` (`+0`) | `23 -> 23` / `56 -> 56` | `0.352 m -> 0.352 m` | No measurable household exposure reduction at this rainfall |
| Build Retention Pond | `(10, 2)` SOUTH | ₹18L | `480 -> 480` (`+0`) | `23 -> 23` / `56 -> 55` | `0.352 m -> 0.352 m` | No measurable household exposure reduction at this rainfall |
| Raise Road | `(11, 13)` SOUTH | ₹12L | `480 -> 480` (`+0`) | `23 -> 22` / `56 -> 56` | `0.352 m -> 0.352 m` | No measurable household exposure reduction at this rainfall |
| Relocate Residents | `(5, 4)` CENTRAL | ₹15L | `480 -> 453` (`+27`) | `23 -> 23` / `56 -> 56` | `0.352 m -> 0.352 m` | `₹0.56L / home protected (comparison metric)` |

**Three-Location Comparison (`Relocate Residents`, `450 mm`):**
- `#1 (5, 11) CENTRAL`: `+24 homes protected` (`₹0.6L/home`), `0.000 m` depth delta
- `#2 (10, 4) SOUTH`: `+26 homes protected` (`₹0.6L/home`), `0.000 m` depth delta
- `#3 (5, 4) CENTRAL` **(BEST)**: `+27 homes protected` (`₹0.56L/home` exact), `0.000 m` depth delta, `₹105L` remaining

---

## 4. Visual Deliverables (`artifacts/phase_5_0/`)

1. [`01_household_exposure_heatmap.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/01_household_exposure_heatmap.png) — Household Exposure overlay & legend at `450 mm`
2. [`02_flood_depth_overlay.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/02_flood_depth_overlay.png) — Flood Depth risk overlay in Full Map Mode
3. [`03_drainage_vulnerability_overlay.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/03_drainage_vulnerability_overlay.png) — Clogged vs Clean Drainage overlay
4. [`04_intervention_impact_preview.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/04_intervention_impact_preview.png) — Pre-deployment counterfactual preview for `Build Retention Pond`
5. [`05_three_location_comparison.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/05_three_location_comparison.png) — Three-location counterfactual comparison modal + map badges
6. [`06_final_confirmation_dialog.png`](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_5_0/06_final_confirmation_dialog.png) — Final confirmation dialog with separate relocation accounting & investment efficiency

---

## 5. Test Coverage

Added [`tests/test_phase50_intelligent_planner.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase50_intelligent_planner.py) and executed both full isometric regression and orthographic fallback suites after final edits.
