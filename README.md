# Intel Safe Bengaluru

A professional, AI-powered urban flood prevention simulation game built with Python and Pygame.

Developed for **Game for Good 2026**, Track 1 – PS01: Rebuild India – Intelligent Cities.

## Overview

The player acts as Bengaluru's emergency commissioner, managing a limited budget
to prepare the city for an upcoming monsoon. On Day 1 the foundation is complete:
an interactive 15 × 15 city map, four interventions, budget management and a
polished pixel-art strategy interface.

Future days will add dynamic rainfall, water spreading, real-time flood animation,
flood-depth prediction with a CNN, ONNX export and Intel OpenVINO inference.

## Technology stack

- Python 3.11+
- Pygame 2.5+
- Object-oriented, modular project structure
- No external APIs, no AI integration yet (Day 1)

## Installation

### macOS (Apple Silicon / Intel)

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Windows (Intel)

```powershell
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Running the game

From the project root:

```bash
python main.py
```

(or `python3 main.py` on macOS).

## Project structure

```
intel-safe-bengaluru/
├── main.py                 # Entry point and game loop
├── requirements.txt
├── README.md
├── .gitignore
├── game/
│   ├── __init__.py
│   ├── settings.py         # Constants, colours, sizes
│   ├── city_map.py         # 15x15 grid generation and management
│   ├── tile.py             # Tile dataclass (environmental + gameplay state)
│   ├── districts.py        # District definitions
│   ├── interventions.py    # Intervention metadata and placement validation
│   ├── budget.py           # Budget management
│   ├── renderer.py         # All Pygame drawing
│   └── ui.py               # Font loading and UI helpers
├── simulation/
│   └── __init__.py         # Placeholder for future flood simulation
├── ai/
│   └── __init__.py         # Placeholder for future OpenVINO inference
├── assets/                 # (empty) future sprites / sounds
├── data/                   # (empty) future datasets
└── tests/
    ├── test_budget.py
    └── test_interventions.py
```

## Game controls

| Key / Mouse | Action |
|---|---|
| Left Mouse Button | Select tile or apply intervention |
| Right Mouse Button | Cancel intervention selection |
| Keys 1–4 | Select intervention |
| Escape | Cancel current selection |
| R | Reset city (with confirmation) |
| H | Toggle help and controls |

## Interventions

| Intervention | Cost | Valid on |
|---|---:|---|
| Clean Stormwater Drains | ₹2,000 | Drainage tiles |
| Build Retention Pond | ₹6,000 | Empty construction land |
| Raise Road Elevation | ₹4,000 | Road tiles |
| Relocate Vulnerable Residents | ₹8,000 | Residential tiles |

## Modules

- **main.py** – Initialises Pygame, owns the game loop and event handling,
  manages selection / hover / preview state and coordinates rendering.
- **game/settings.py** – Single source of truth for window size, grid size,
  colours, tile types, district names, intervention ids / costs / valid tiles.
- **game/city_map.py** – Builds the deterministic 15 × 15 grid, assigns
  districts, places roads/buildings/parks/lakes/drains logically and exposes
  `export_grid()` for the future simulation engine.
- **game/tile.py** – `Tile` dataclass storing elevation, drainage capacity,
  blockage, permeability, population, water level and applied intervention.
- **game/districts.py** – District definitions with tints and descriptions.
- **game/interventions.py** – Intervention metadata and `is_valid_placement()`.
- **game/budget.py** – Budget state, deductions, expenditure and reset.
- **game/renderer.py** – All drawing: tiles, highlights, panels, overlays.
- **game/ui.py** – Font loading and money formatting.

## Game loop and event handling

1. Pygame is initialised and a 1280 × 800 window is created.
2. A `CityMap` (seeded, deterministic) and a `Budget` (₹50,000) are created.
3. Each frame:
   - Process events (quit, keys, mouse).
   - Update hover / preview state based on mouse position.
   - Render: top bar, grid, left panel, right panel, bottom panel.
   - Flip the display and tick the clock at ~60 FPS.

Left-click either selects a tile for inspection or applies the currently
selected intervention (with validation). Right-click / Escape cancels.

## Instructions for the teammate (future simulation engine)

The `Tile` dataclass and `CityMap.export_grid()` provide everything needed:

```python
from game.city_map import CityMap
city = CityMap(seed=42)
grid = city.export_grid()   # list of 15 rows, each 15 dicts
```

Each cell dict contains: `x, y, district, tile_type, elevation,
drainage_capacity, drainage_blockage, surface_permeability, population,
water_level, intervention`.

To integrate dynamic rainfall / water spreading / flood animation:

1. Add a `simulation/` module that consumes the exported grid.
2. Mutate `Tile.water_level` and propagate between neighbours.
3. Re-render using the existing renderer (water level is already drawn as a
   blue overlay).
4. For AI: export the grid as a NumPy array, run the OpenVINO model, and
   write predicted depths back into `water_level`.

Do **not** modify `game/` internals for simulation logic – keep rendering,
game logic and simulation separate.

## Day 1 testing checklist

- [ ] Game window opens at 1280 × 800 with correct title.
- [ ] 15 × 15 grid renders with three distinct districts.
- [ ] Roads connect naturally; buildings / parks / lakes / drains placed logically.
- [ ] Left panel shows all four interventions with costs.
- [ ] Keys 1–4 select interventions; selection highlighted.
- [ ] Hovering a tile shows green (valid) or red (invalid) highlight.
- [ ] Left-click applies a valid intervention; budget decreases.
- [ ] Invalid placement shows a notification and does not deduct money.
- [ ] Duplicate intervention on same tile is blocked.
- [ ] Insufficient budget blocks purchase with a warning.
- [ ] Right panel shows tile properties when a tile is selected.
- [ ] Reset (R) restores city and budget after confirmation.
- [ ] Help overlay (H) displays controls.
- [ ] Escape cancels selection.
- [ ] Game runs at ~60 FPS without errors.
- [ ] Unit tests pass: `pytest tests/`.

## Notes

- All environmental values are simulated game data.
- Costs are fictional gameplay-balancing values.
- No AI predictions or hardcoded performance metrics are included (Day 1).