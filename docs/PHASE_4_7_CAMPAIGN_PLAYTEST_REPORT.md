# FLOODLINE AI — Phase 4.7 Complete Campaign End-to-End Playtest Report

## 1. Playtest Overview
Conducted an end-to-end interactive playtest of the entire **FLOODLINE AI** strategy campaign across `Practice`, `Mission 1`, `Mission 2`, `Mission 3`, and `Commissioner's Challenge` using isolated temporary profile files (`tmp_path`), leaving the user's [campaign_progress.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/campaign_progress.json), `saved_mission.json`, and `user_preferences.json` completely untouched.

Verified initial state:
- `Start New Mission` opens **Campaign Selection** (`SCREEN_CAMPAIGN`).
- Initially unlocked: `Practice — Become Commissioner` and `Mission 1 — Drainage Emergency`.
- Initially locked: `Mission 2 — The Extreme Monsoon`, `Mission 3 — Catastrophic Basin`, and `Commissioner's Challenge`.

---

## 2. Complete Campaign Walkthrough (Observed Outcomes)

| Stage | Rainfall | Budget Used | Baseline Exposed | Prepared Exposed | Households Protected | Relocated Homes | Physical Flooded Homes | Official Medal | Progression Result |
|---|---|---|---|---|---|---|---|---|---|
| **Practice** | `145 mm` | `₹0L / ₹120L` | `0` | `0` | `0` (`0.0%`) | `0` | `0` | `PRACTICE` (Unscored) | M2 stays locked |
| **Mission 1** | `300 mm` | `₹68L / ₹120L` (4 types) | `148` | `92` | `56` (`37.84%`) | `56` | `6` | `GOLD` (`>= 30%`) | Unlocks Mission 2 |
| **Mission 2** | `450 mm` | `₹98L / ₹120L` (all 4 types) | `480` | `361` | `119` (`24.79%`) | `119` | `20` | `SILVER` (`15–29.99%`) | Unlocks Mission 3 |
| **Mission 3** | `600 mm` | `₹120L / ₹120L` (8 optimal evac) | `791` | `558` | `233` (`29.46%`) | `233` | `33` | `GOLD` (`>= 25%`) | Unlocks Challenge |
| **Challenge** | `520 mm` (Custom) | Freeplay / Unscored | Varied | Varied | Varied | Varied | Varied | `CHALLENGE` | Does not alter campaign |

### Physical Flood vs Evacuation Separation Confirmed
- In **Mission 2 (`450 mm`)**, deploying Drain Cleaning + Retention Pond + Road Elevation + 3 Resident Relocations reduced `prepared_affected_households` by `119` (`480 -> 361`), while `flooded_homes` physically remained `20` (because flooded evacuated structures still register depth `>= 0.45 m` without double-counting families as injured/affected).

---

## 3. Bugs Found & Fixed During Playtesting

1. **Bug 1 — Plan Lock Bypass via Top Navigation Bar (`game/storm_screen.py`)**
   - *Issue:* A player could skip `LOCK PROTECTION PLAN & RUN STORM`, click `Storm Sim` in the navigation bar, press `Start Storm`, inspect flooded locations, return to `City Prep`, and continue modifying tiles.
   - *Fix:* Updated `StormSimulationScreen.start_storm()` in [storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py#L151-L154) so starting an active campaign mission storm automatically sets `city_state.plan_locked = True`.

2. **Bug 2 — Scored Mission Rainfall Mutation via AI Intelligence (`game/intelligence_centre.py`)**
   - *Issue:* Switching rainfall presets (`100–600 mm`) inside `IntelligenceCentreScreen` mutated `city_state.rainfall_mm` even during fixed campaign Missions 1–3 (`300 / 450 / 600 mm`), potentially letting a player alter the official campaign storm intensity.
   - *Fix:* Guarded `IntelligenceCentreScreen._set_rainfall()` in [intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py#L353-L364) so fixed-rainfall campaign missions (`practice`, `mission_1`, `mission_2`, `mission_3`) display an explanatory toast and remain locked to their canonical forecast, while Freeplay (`active_mission_id=None`) and `Commissioner's Challenge` (`challenge`) preserve full `0–600 mm` freedom.

3. **Bug 3 — Confusing Post-Lock Button Label & Recording Key Robustness (`game/results_screen.py`, `game/campaign_screen.py`)**
   - *Issue:* After locking a campaign plan, the secondary button on `ResultsScreen` read `"Adjust City Strategy"` even though returning showed locked intervention cards instead of editable planning. Additionally, `_recorded_storm_id` tracked only `id(storm_results)` rather than `(id(storm_results), city_state.revision)`, and the `CampaignSelectionScreen` Bronze/Silver upper bound formatted `29.99%` as `30.0%` at 1 decimal place.
   - *Fix:* Updated [results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py) to switch the label to `"Inspect City Map"` when `plan_locked=True`, clarify the relocated homes subtitle (`"Evacuated safely • X homes flooded"`), use `(id(storm_results), revision)` as the recording key, and formatted Campaign medal ranges to 2 decimal places (`15%–29.99%`, `5%–14.99%`) in [campaign_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/campaign_screen.py).

---

## 4. Balancing & Player-Experience Observations

- **Balancing (`300 / 450 / 600 mm`):**
  - Under the `12`-step conservation solver, `Drain Cleaning`, `Retention Ponds`, and `Raise Road` protect roads, curb shallow flooding, and reduce runoff spillover; at `>= 300 mm`, physical defenses alone rarely pull low residential basins below `0.45 m`, making `Relocate Residents (₹15L)` essential for high household protection medals.
  - Because Mission 3 (`600 mm`) has a mathematical `₹120L` triage ceiling of `233 / 791 = 29.46%`, calibrating Mission 3 Gold to `25%` (`5% / 15% / 25%`) keeps Gold genuinely earnable through disciplined high-density evacuation rather than impossible.
- **Player Experience & Clarity:**
  - `Main Menu -> Campaign Selection -> Mission Briefing -> City Prep (Place -> Confirm -> Ledger -> Lock Plan) -> AI Intelligence / What-If -> Storm Sim -> Results` flows smoothly without dead ends.
  - `Retry Mission`, `Next Mission`, `Campaign Map`, failed-retry medal preservation, and cross-restart `campaign_progress.json` + `saved_mission.json` persistence all verified end-to-end.

---

## 5. Screenshots Verified (`artifacts/phase_4_6/`)
- `09_campaign_selection_initial.png` — Initial stage locks (`Practice`, `Mission 1` ready; `M2/M3/Challenge` locked)
- `10_mission_1_briefing.png` — Mission 1 dynamic Commissioner Briefing (`300 mm`, `148` baseline exposed homes)
- `11_mission_1_results_gold.png` — Mission 1 Results (`GOLD MEDAL`, separated household protection & relocation metrics)
- `12_campaign_selection_m2_unlocked.png` — Mission 1 Gold recorded & Mission 2 unlocked (`450 mm`, `480` exposed baseline)
- `13_mission_3_results_gold.png` — Mission 3 Results (`GOLD MEDAL • 29.5% PROTECTED`, `Next: Challenge` enabled)
- `14_challenge_unlocked.png` — `Commissioner's Challenge` unlocked with `100–600 mm` custom rainfall controls

---

## 6. Dual-Renderer Parity & Full Test Verification
- Added [test_phase47_playtest_verification.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase47_playtest_verification.py) executing the complete 3-mission + Challenge playthrough in both `FLOODLINE_MAP_RENDERER=isometric` and `FLOODLINE_MAP_RENDERER=orthographic` and asserting exact equality across all simulator outcomes (`medal`, `households_protected`, `protection_rate`, `relocated_households`, `flooded_homes`, `flooded_roads`, `flooded_tiles`, spending, and `resilience_score`).
- All temporary profiles remain isolated to `tmp_path`; existing models, datasets, user preferences, and user campaign progress are untouched.
