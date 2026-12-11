# FLOODLINE AI — 3-Minute Hackathon Demo Walkthrough

Target audience: Game for Good 2026 Judges (Track 1: Rebuild India – Intelligent Cities)  
Recommended launch command from project root:

```bash
.venv/bin/python game/main.py
```

Default presentation mode uses the Isometric 2.5D renderer, living city traffic, ambient canal motion, lazy sound effects, and Campaign progression (`Settings` or `FLOODLINE_MAP_RENDERER=orthographic` can switch renderer views anytime).

---

## Segment 1 — `0:00–0:30` Opening Hook & Campaign Selection
**Screens:** Main Menu (`MainMenuScreen`) -> Campaign Selection (`CampaignSelectionScreen`)

1. Point out the live isometric Navapur 15×15 hero showcase with animated road traffic and canal shimmer.
2. Click **Start New Mission** to open **Campaign Selection**, showing the progression ladder:
   - **Practice — Become Commissioner** (`145 mm`, Unscored)
   - **Mission 1 — Drainage Emergency** (`300 mm`, ₹120L, Unlocked)
   - **Mission 2 — The Extreme Monsoon** (`450 mm`, ₹120L, Locked until M1 Bronze+)
   - **Mission 3 — Catastrophic Basin** (`600 mm`, ₹120L, Locked until M2 Bronze+)
   - **Commissioner's Challenge** (`100–600 mm` custom freeplay after M1–M3 Bronze+)
3. Select **Mission 1 — Drainage Emergency** (pointing out the live `148 households` simulator baseline and Bronze/Silver/Gold targets) and click **Start Mission 1**.

---

## Segment 2 — `0:30–1:05` Mission Briefing, Inspection & Placement Mode
**Screen:** City Preparation (`CityPreparationScreen` + Phase 4.6A `InterventionsPanel`)

1. Briefly highlight the mission-specific **Commissioner Briefing** (`Mission 1 • 300 mm`, ₹120L budget, `148` baseline homes at risk, and districts ranked with `South District` as `MOST VULNERABLE`). Click **Start Preparing**.
2. Point out the top-right **Budget & Spending Ledger** (`INITIAL BUDGET: ₹120L • TOTAL SPENT: ₹0L • REMAINING BUDGET: ₹120L`).
3. Click card **`[1] Clean Drains (₹8L)`** — point out the glowing green highlighted eligible drainage tiles on the isometric map while ineligible tiles dim cleanly.
4. Click a highlighted drain tile -> review the **Deployment Confirmation Dialog** (condition, expected effect, `₹120L -> ₹112L`) -> click **Confirm & Deploy**.

---

## Segment 3 — `1:05–1:55` Strategic Budget Triage & AI Intelligence Contrast
**Screens:** City Preparation -> AI Intelligence Centre (`IntelligenceCentreScreen`)

1. Deploy strategic interventions using the same click-highlight-confirm workflow:
   - Build a Retention Pond (`₹18L`) or Raise a critical flooded Road (`₹12L`).
   - Select **`[4] Relocate Residents (₹15L)`** on high-occupancy flooded South/Central blocks so households move safely before cresting water hits.
2. Notice the live updating **Protection Plan Ledger** (`Deployed`, `Spent`, `Remaining`) and **What-If** comparison preview (`Original vs Prepared`).
3. Open **AI Intelligence** briefly to toggle between **Numerical Simulator**, **General CNN V2.1**, and **Navapur CNN V2.2** — explaining that CNN forecasts assist planning while official mission medals strictly use the authoritative numerical simulator.

---

## Segment 4 — `1:55–2:35` Locking the Protection Plan & Live Monsoon Storm
**Screens:** City Preparation -> Storm Simulation (`StormSimulationScreen`)

1. Return to **City Prep** and click **`LOCK PROTECTION PLAN & RUN STORM`**.
2. Confirm in the Plan Lock modal (verifies ledger spending & remaining budget before preventing post-lock edits and launching **Storm Sim**).
3. Click **Start Storm** (`Space`) and watch dynamic monsoon rain, progressive 12-step continuous floodwater spreading across streets and around building rooftops, and traffic halting on flooded streets (`>= 0.25 m`).

---

## Segment 5 — `2:35–3:00` Official Medal Results & Next Mission Unlock
**Screen:** Monsoon Impact Report (`ResultsScreen`)

1. Click **View Results** when the storm finishes.
2. Highlight the **Official Medal Badge** (`BRONZE` / `SILVER` / `GOLD`), **Households Protected** and **Protection Percentage** separated cleanly from physical flood counts (`Flooded Tiles`, `Flooded Roads & Homes`, and non-double-counted `Relocated Households`), **Remaining Risks**, and **Commissioner Feedback**.
3. Show that earning Bronze+ unlocks **`Next: Mission 2`** (`450 mm`) right from the bottom bar while preserving **Retry Mission** for higher medals and **Save** mission persistence.
