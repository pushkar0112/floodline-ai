# FLOODLINE AI — Phase 4.6 Strategy Campaign & Mission Progression Report

## 1. Objective & Campaign Architecture
Phase 4.6 transforms FLOODLINE AI into a structured multi-stage urban flood-defense strategy campaign centered around Navapur's City Commissioner role: **protecting the maximum number of exposed households within a ₹120 Lakh budget**.

Implemented campaign components:
- [campaign_missions.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/campaign_missions.json) — Immutable definitions for Practice, Missions 1–3, and Commissioner's Challenge.
- [campaign_progress.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/campaign_progress.json) — Separate progression persistence isolated from [saved_mission.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/saved_mission.json) and [user_preferences.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/user_preferences.json).
- [campaign.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/campaign.py) — `CampaignManager`, authoritative simulator baselines (`compute_baseline_metrics`), non-double-counted household protection calculation (`evaluate_mission_outcome`), medal classification, and failure-safe progress recording (`record_mission_result`).
- [campaign_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/campaign_screen.py) — `CampaignSelectionScreen` (`SCREEN_CAMPAIGN`) with stage locks, medal badges, live baseline preview, and custom `100–600 mm` Challenge controls.
- [results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py) — Medal evaluation hero panel, separated household vs physical inundation metrics, relocation tracking, remaining risks, Commissioner feedback, `Retry Mission`, and `Next Mission`.

---

## 2. Numerical Simulator Calibration & Medal Threshold Evidence

Before finalizing thresholds, actual intervention strategies within `₹120L` were executed through the authoritative 12-step simulator (`simulation/flood_engine.py`):

| Scenario | Rainfall | Baseline Affected Households | Flooded Tiles | Light Strategy (`₹34L`) | Balanced Mixed (`₹114L`) | Optimal ₹120L Triage | Max Physical Only (`₹116L`) |
|---|---|---|---|---|---|---|---|
| Practice | `145 mm` | `0` | `0` | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) |
| Mission 1 | `300 mm` | `148` | `13` | `0` (`0.00%`) | `56` (`37.84%`) | `148` (`100.00%`, `₹90L`) | `0` (`0.00%`) |
| Mission 2 | `450 mm` | `480` | `56` | `0` (`0.00%`) | `63` (`13.12%`) | `225` (`46.88%`, `₹120L`) | `0` (`0.00%`, `55` tiles) |
| Mission 3 | `600 mm` | `791` | `98` | `0` (`0.00%`) | `63` (`7.96%`) | `233` (`29.46%`, `₹120L`) | `0` (`0.00%`, `98` tiles) |

### Key Evidence-Based Threshold Decision (Section 6)
- **Practice (`145 mm`):** Produces `0` baseline affected households (`zero_baseline=True`); handled safely without division by zero or awarding artificial medals (`MEDAL_PRACTICE` / `MEDAL_UNSCORED`).
- **Mission 1 (`300 mm`) & Mission 2 (`450 mm`):** Proposed thresholds (`Bronze >= 5%`, `Silver >= 15%`, `Gold >= 30%`, `Failed < 5%`) are verified achievable and reward strong household protection within `₹120L`.
- **Mission 3 (`600 mm`):** Under the `₹120L` budget, the mathematical simulator ceiling across the 8 densest exposed residential blocks is **`233 / 791 = 29.46%`** (since physical measures alone at 600 mm cannot reduce depth below `0.45 m` across those homes). Therefore, **Mission 3 Gold was calibrated from `30%` -> `25%`** (`Bronze >= 5%`, `Silver >= 15%`, `Gold >= 25%`) so optimal high-density evacuation (`7–8` targeted deployments = `25%–29.46%`) can earn Gold while keeping the target highly demanding.

---

## 3. Player Experience & State Isolation
- **Full Flow:** `Main Menu` -> `Campaign Selection` -> `Mission Briefing` -> `City Preparation` (Phase 4.6A cards, highlight, confirmation, ledger) -> `AI Intelligence` -> `What-If` -> `Lock Protection Plan` -> `Run Monsoon` -> `Mission Results` -> `Retry Mission` / `Next Mission`.
- **AI Independence:** General CNN V2.1 and Navapur CNN V2.2 predictions remain strictly advisory; switching model modes never influences simulator outcomes or medal calculation.
- **Zero Regression & Failure Preservation:** Earning `BRONZE` or better on Mission 1 unlocks Mission 2, Mission 2 unlocks Mission 3, and completing all three unlocks `Commissioner's Challenge`. Retrying and failing a completed mission never erases prior best medals or locks unlocked missions.

---

## 4. Verification Summary
- Automated tests added in [test_phase46_campaign_gameplay.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase46_campaign_gameplay.py) covering mission init, budget reset, zero-baseline handling, non-double-counted relocation/household metrics, 300/450/600 mm medal validation, retry failure preservation, challenge unlock, AI independence, and save/load parity.
- Screenshots captured and inspected in `artifacts/phase_4_6/` (`09` through `12`).
- Preserved numerical solver physics, CNN weights, datasets, intervention costs/effects, Navapur geography, isometric math, and legacy save schema.
