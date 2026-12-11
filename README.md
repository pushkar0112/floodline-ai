# FLOODLINE AI – Monsoon Survival Challenge

**Game for Good 2026 • Track 1: Rebuild India – Intelligent Cities**

FLOODLINE AI is a 2D top-down urban flood-prevention strategy game built with **Python 3.11**, **Pygame**, and **NumPy**. Playing as the City Commissioner of **Navapur**, you inspect three districts, deploy flood defences within a limited budget before the monsoon arrives, consult the AI Intelligence Centre and What-If Comparison, and survive the simulated storm.

---

## Key Features & Screens

1. **Main Menu (`game/menu.py`)** — Start New Mission, Continue Game (from saved JSON), How to Play modal, and Exit Game.
2. **City Preparation (`game/dashboard.py`, `game/city_map.py`)** — Interactive 15×15 grid across **North**, **Central**, and **South** districts with 6 tile types (Residential, Road, Park/Green, Drainage, Empty Plot, Water Channel), budget tracker, countdown timer, weather status, infrastructure readiness, and tile/district inspector.
3. **Intervention System (`game/interventions_ui.py`, `data/interventions.json`)** — Configurable interventions with budget & tile validation:
   - `[1]` **Clean Drains** (`₹8L`)
   - `[2]` **Build Retention Pond** (`₹18L`)
   - `[3]` **Raise Road** (`₹12L`)
   - `[4]` **Relocate Residents** (`₹15L`)
4. **AI Intelligence Centre (`game/intelligence_centre.py`)** — District risk levels, flood-risk heatmap, predicted depths, vulnerable hotspots, and mitigation recommendations *(currently runs clearly labelled sample/demo data awaiting teammate ONNX / Intel OpenVINO model integration)*.
5. **What-If Comparison (`game/what_if_screen.py`)** — Side-by-side comparison of Original City vs Prepared City flood risk before and after interventions.
6. **Storm Simulation (`game/storm_screen.py`)** — Animated rainfall, progressive tile water spread, flooded road/building telemetry, and district flood indicators *(consumes water-depth frames from `simulation/flood_engine.py`)*.
7. **Results (`game/results_screen.py`)** — Flooded tiles, households affected, population protected, infrastructure damage, remaining budget, and overall **City Resilience Score**.

---

## Project Structure

```text
floodline-ai/
├── game/
│   ├── main.py                  # Entry point & 60 FPS game loop
│   ├── settings.py              # Window size, color palette, fonts, constants
│   ├── game_state.py            # CityState, TileState, districts, JSON save/load
│   ├── ui_components.py         # Reusable Buttons, Panels, TopNavBar, Toasts
│   ├── menu.py                  # Screen 1: Main Menu & How to Play
│   ├── city_map.py              # 15x15 interactive grid & vector tile art
│   ├── dashboard.py             # Screen 2: City Preparation dashboard
│   ├── interventions_ui.py      # Screen 3: Intervention cards & validation
│   ├── intelligence_centre.py   # Screen 4: AI Intelligence Centre (Demo mode)
│   ├── what_if_screen.py        # Screen 5: What-If Comparison
│   ├── storm_screen.py          # Screen 6: Storm Simulation & rain FX
│   └── results_screen.py        # Screen 7: Impact summary & resilience score
├── simulation/
│   └── flood_engine.py          # Shared simulation contract (demo placeholder)
├── ai/
│   └── inference.py             # Shared AI prediction contract (demo placeholder)
├── data/
│   ├── city_config.json         # 15x15 map layout, districts & forecast
│   └── interventions.json       # Configurable costs, valid tiles & effects
├── docs/
│   └── INTEGRATION_CONTRACT.md  # Teammate integration guide & data schemas
├── tests/                       # Pytest unit & end-to-end headless UI tests
├── assets/                      # Images, fonts, sounds folders
└── requirements.txt
```

---

## Setup & Running the Game

```bash
# 1. Create and activate Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch FLOODLINE AI
python -m game.main
```

### Controls
- **Mouse Click**: Select tiles, switch tabs, deploy interventions, navigate menus.
- **Arrow Keys**: Move tile selection across the 15×15 grid.
- **Keys `1`–`4`**: Deploy intervention 1–4 on the selected tile.
- **Space**: Start / Pause Storm on the Storm Simulation screen.

---

## Running Tests

```bash
pip install pytest
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy pytest -v
```

---

## Teammate AI & Simulation Integration

See [docs/INTEGRATION_CONTRACT.md](docs/INTEGRATION_CONTRACT.md) for the exact schemas of:
- `predict_flood_depth(city_state, rainfall_mm)` in `ai/inference.py`
- `run_flood_simulation(city_state, rainfall_mm, steps)` in `simulation/flood_engine.py`
- `apply_intervention(city_state, district_id, intervention_type)` in `simulation/flood_engine.py`
