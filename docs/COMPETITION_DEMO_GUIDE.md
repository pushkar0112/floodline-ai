# FLOODLINE AI — 3–5 Minute Competition Demonstration Guide

**Game for Good 2026 • Track 1: Rebuild India – Intelligent Cities**

Launch the game:
```bash
source .venv/bin/activate
python -m game.main
```

---

## Judge-Facing Explanation (Talking Points)

1. **Problem Being Addressed**:
   Rapidly growing Indian cities face recurring monsoon urban flooding that overwhelms clogged storm drains, inundates low-lying residential wards, and cuts off emergency road corridors. Municipal commissioners must decide how to spend limited pre-monsoon budgets before the storm arrives.
2. **How the Player Prepares the City**:
   Playing as the Commissioner of **Navapur** (a 15×15 grid divided into **North**, **Central**, and **South** districts), the player inspects tile elevation, drainage capacity, and household exposure, then invests a `₹120 Lakhs` budget across four targeted flood-prevention actions (`Clean Drains`, `Build Retention Pond`, `Raise Road`, `Relocate Residents`).
3. **How AI Risk Predictions Are Used**:
   In the **AI Intelligence Centre**, the player reviews district risk levels, a tile-level flood-risk heatmap, top vulnerable hotspots, model recommendations, and plain-language explanations from the **Commissioner Advisor** (a deterministic rule-based assistant clearly separated from AI model outputs).
4. **How Interventions Affect Outcomes**:
   Every intervention updates the city's physical state (`drain_clogged`, `drainage_capacity`, `has_retention_pond`, `elevation_m`, `residents_relocated`). The **What-If Comparison** screen immediately recomputes predictions against the untouched baseline city so players can verify measurable reductions in flood depth, high-risk tiles, and exposed households.
5. **How the Storm Simulation Demonstrates Resilience**:
   The **Storm Simulation** animates intensifying monsoon rainfall and progressive water spread (`Dry`, `Slight`, `Moderate`, `Deep`), tracking live flooded roads, flooded homes, and district submerged cells before summarizing the city's **Resilience Score (`0–100`)** vs the unprepared baseline on the **Results** screen.
6. **What Is Currently Simulated vs Connected to a Real Model**:
   The game frontend, 10-channel OpenVINO/ONNX tensor pipeline, validation layer, and demo fallback are complete. Until the teammate drops in the trained OpenVINO model (`ai/models/flood_model.xml` / `.onnx`) and hydrodynamic solver (`simulation/flood_engine.py`), the game runs in clearly labelled **DEMO MODE** (`DEMO_PLACEHOLDER`) and never presents demo values as real-world flood forecasts.

---

## Step-by-Step Demo Script (~4 Minutes)

### 1. Introduce Navapur & Its Monsoon Challenge (30s)
- On the **Main Menu**, click **Start New Mission**.
- Read or dismiss the **Commissioner Briefing** (`Start Preparing` or `Skip Briefing`), highlighting **North** (headwaters), **Central** (transit hub), and **South** (low-lying coastal basin), plus the `₹120L` budget and `145 mm` storm forecast.

### 2. Show the Initial City Risk Map (30s)
- Click **AI Intelligence** in the top navigation bar.
- Point out the `SAMPLE / DEMO DATA MODE` banner, the red/amber flood-risk heatmap concentrated in **South District**, **Vulnerable Hotspots**, **AI Model Recommendations (Demo)**, and **Commissioner Advisor • Rule-Based Analysis**.

### 3. Apply 2–3 Strategic Interventions (60s)
- Return to **City Prep**.
- Select a clogged drain in South District (e.g., `(10, 7)` or `(12, 6)`) and press **`1`** (**Clean Drains**, `₹8L`).
- Select an empty plot in South District (e.g., `(10, 10)` or `(12, 11)`) and press **`2`** (**Build Retention Pond**, `₹18L`).
- Select an exposed road or residential tile in South District and press **`3`** (**Raise Road**, `₹12L`) or **`4`** (**Relocate Residents**, `₹15L`).

### 4. Compare Baseline vs Prepared Scenarios (45s)
- Open **What-If** to compare **Original City (Baseline)** vs **Prepared City (Current)** side-by-side:
  - Mean/peak flood depth, high-risk tiles, households affected, budget spent, and the **Intervention History** panel.

### 5. Run the Monsoon Simulation & Show Results (60s)
- Click **Proceed to Storm Simulation** and press **Start Storm** (`Space`).
- Observe animated rain, progressive flood spread, live **Flooded Tiles / Roads / Homes**, and **District-Level Flood Indicators** (optionally demonstrate **Pause** / **Resume**).
- Click **View Results** to present the **Resilience Score**, **Flooded Land Tiles**, **Flooded Roads & Homes**, **Households Affected**, **Population Protected**, **Remaining Budget**, and **vs Unprepared Baseline** delta.
