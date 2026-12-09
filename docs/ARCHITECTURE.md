# FLOODLINE AI — architecture

Two clearly separated layers: a **playable, simulated city** (V1, what the demo
shows) and an **offline geographic experiment** at Bellandur (evidence, not a
forecast product). Nothing in the game consumes real-time or observed flood data.

## Runtime topology

```
                      ┌──────────────────────────────────────────┐
                      │  main.py  (Pygame loop, 1280x800)        │
                      │  events → state → render                 │
                      └───────┬───────────────┬──────────────────┘
                              │               │
        ┌─────────────────────▼──┐         ┌──▼───────────────────────┐
        │ game/                  │         │ display panels           │
        │ city_map.py  (15x15)   │         │ game/renderer.py         │
        │ tile.py  budget.py     │         │ (grid, tile art, help)   │
        │ interventions.py       │         └──────────────────────────┘
        │ districts.py settings  │
        └───────┬────────────────┘
                │ export_grid() → list[list[dict]]  (225 tile dicts)
                ▼
   ┌────────────────────────────┐          ┌───────────────────────────┐
   │ generate_dataset.encode_city│          │ simulation/flood_engine.py│
   │ 10-channel preprocessing    │          │ numerical simulator (V1)  │
   │ (shared train + inference)  │          │ 12 steps / 3 h storm      │
   └───────┬────────────────────┘          └──────────┬────────────────┘
           │ (1,10,15,15) float32                     │ labels / fallback
           ▼                                          │
   ┌────────────────────────────┐                     │
   │ ai/flood_predictor.py      │◄────────────────────┘
   │ FloodPredictor (OpenVINO)  │  SimulatorPredictor if the IR cannot load
   └───────┬────────────────────┘
           │ (1,1,15,15) metres, lake-masked metrics
           ▼
   ┌─────────────────────────────────────────────────────────────┐
   │ advisor.py   budget-aware search over legal actions         │
   │              OpenVINO shortlist → simulator verification    │
   │ scenario_tools.py  historical ERA5 peaks, JSON export       │
   └─────────────────────────────────────────────────────────────┘
```

## Request flow inside one frame

1. **Events** — keyboard (`1-4 F B D T A G R H Esc`) and mouse (slider, cards,
   map tiles). Modal states (help, reset confirmation, impact dashboard,
   geographic preview) capture input and cannot silently edit the city.
2. **Two cached predictions** — `baseline_city = CityMap(seed=42)` never changes;
   `city_map` holds the player's interventions. Both are predicted with the
   *same* rainfall, so any difference is attributable to interventions.
3. **Dirty flags** — `prediction_dirty` / `baseline_dirty` are set only on a
   rainfall or intervention change; otherwise the cached result and the cached
   RGBA flood surface are reused.
4. **Render** — tiles, flood overlay (skipped below 10 mm), panels, AI panel,
   optional overlays, then `pygame.display.flip()`.

## The 10 input channels (frozen V1 contract)

`encode_city(grid, rainfall_mm)` in `generate_dataset.py` is imported by both
the training pipeline and the live predictor, so train/serve preprocessing
cannot drift.

| # | Channel | Encoding |
|---|---|---|
| 0 | elevation | metres ÷ 10 |
| 1 | drainage capacity | ÷ 100 |
| 2 | drainage blockage | 0–1 unchanged |
| 3 | retention pond applied | 0/1 |
| 4 | raised road applied | 0/1 |
| 5 | residents relocated | 0/1 |
| 6 | lake / water channel | 0/1 |
| 7 | residential tile | 0/1 |
| 8 | impervious road | 0/1 |
| 9 | rainfall | mm ÷ 1000 (broadcast over the grid) |

`encode_city` raises instead of clipping if a value leaves `[0,1]`, and rejects
any city with a non-zero initial `water_level`: V1 was trained on dry initial
states only. Wet-state inputs are refused, not silently accepted.

Known consequences of this contract (documented, not hidden): absolute DEM
elevations cannot be fed in without a new data contract; surface permeability is
not an independent channel; rainfall is spatially uniform; there is no antecedent
moisture, storm history or tide/outfall term.

## Numerical simulator (`simulation/flood_engine.py`)

Deterministic, game-scale, not hydrologically calibrated.

- Grid 225 cells, orthogonal neighbourhood, lakes are outlets (sinks).
- Rainfall total is spread evenly over `steps=12` sub-steps of a fixed 3-hour storm.
- Per step: infiltration `rain × permeability × 0.35`, drainage
  `(capacity/100) × (1 − blockage) × rate`, then one downhill transfer per cell to
  the lowest of four neighbours, with transfer fractions scaled to the timestep.
- Outputs: `frames`, `final_depth_grid_m`, `summary`, `district_metrics`,
  `timestep_hours`. Land metrics exclude lake cells (210 of 225 cells).
- Guarantees tested: determinism, non-negative depth, mass conservation outside
  sinks, monotone response to rainfall, timestep convergence.

## Deployment path

`models/flood_cnn_best.pth` → ONNX (opset 17) → OpenVINO FP32 IR
(`flood_cnn.xml` + `flood_cnn.bin`, 318.2 KiB). The app loads only the IR.
`FloodPredictor` uses `PERFORMANCE_HINT=LATENCY`, `FP32`, and 4 CPU threads
(measured default, `FLOODLINE_OV_THREADS` overrides). If the IR is missing or the
runtime fails, `SimulatorPredictor` takes over with the same `predict()` return
contract and the UI labels the backend accordingly.

## Geographic layer (offline experiment)

`bellandur_pilot.py`, `pilot_rasters.py`, `compare_terrain.py`,
`bellandur_replay.py`, `simulation/storage_v2.py` build a 750 m × 750 m
EPSG:32643 grid at 50 m and 25 m from Mapzen/AWS Terrarium and Copernicus GLO-30
terrain plus OpenStreetMap vectors, then run a conservative, closed-boundary
surface-storage experiment. Outputs live in `results/bellandur_v1/`. The game only
displays `geography.png` (press `G`); no geographic depth is ever fed to the CNN.

## Repository map

| Path | Role |
|---|---|
| `main.py` | Entry point, game loop, AI panel, overlays |
| `game/` | City generation, tiles, budget, interventions, renderer, fonts |
| `simulation/flood_engine.py` | V1 numerical simulator (label source) |
| `simulation/storage_v2.py` | Independent conservative storage experiment |
| `generate_dataset.py` | Dataset generation + shared `encode_city` |
| `train_flood_cnn.py`, `export_flood_model.py`, `ai/flood_cnn.py` | Training and export |
| `ai/flood_predictor.py` | OpenVINO inference, input guards, simulator fallback |
| `advisor.py` | Two-round budget-aware search with simulator verification |
| `scenario_tools.py` | Historical ERA5 peak lookup, plan JSON export |
| `benchmark_openvino.py` | CPU configuration benchmark |
| `verify_demo_scenarios.py` | Reproduces every number quoted in the demo script |
| `tests/` | 48 regression tests (see `docs/FINAL_TEST_REPORT.md`) |
| `docs/` | Submission documentation set |

Superseded files are **kept in place** (provenance, not runtime): `main_backup.py`,
`flood_engine.py` (root copy), `simulation/flood_engine_backup.py`, and the root
`test_*.py` exploration scripts. They are excluded from the submission package; see
`docs/FINAL_SUBMISSION_CHECKLIST.md`.
