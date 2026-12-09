# FLOODLINE AI — Intel Safe Bengaluru

An interactive flood-resilience demonstrator for Intel hardware. A small CNN
reproduces a numerical flood simulator in ~0.14 ms on CPU through Intel OpenVINO,
so rainfall and budget-constrained interventions can be re-scored live inside a
playable 15 × 15 city.

> **What this is not.** The AI predicts the output of `simulation/flood_engine.py`
> for a **fictional** city under a **synthetic** three-hour storm. It is not a
> forecast of Bengaluru, and it has no observed-flood validation. The 98.85% F1 is
> agreement with held-out simulator labels. A separate Bellandur experiment
> (`G`) uses real terrain, roads and land cover, but it is an offline sensitivity
> study, not a live forecast.

## Launch (Windows, existing virtual environment)

```bat
run_demo.bat
```

or directly:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python -m pytest tests -q
```

Requirements: Windows, Python 3.11, the `.venv` in this folder with
`requirements.txt` installed, and `models/flood_cnn.xml` + `models/flood_cnn.bin`.
If the IR is missing or OpenVINO fails, the game starts anyway in **simulator
fallback** mode and says so in the AI panel.

## Controls

| Key / mouse | Action |
|---|---|
| `Up` / `Down` | Rainfall ±50 mm (0–1000 mm per 3 h synthetic storm) |
| Drag the blue slider | Set rainfall directly |
| `1`–`4` or click a card | Clean drains (Rs. 2,000) · Retention pond (Rs. 6,000) · Raise road (Rs. 4,000) · Relocate residents (Rs. 8,000) |
| Left click a tile | Apply the selected intervention, or inspect a tile |
| Right click / `Esc` | Cancel the current selection |
| `F` | Show/hide the flood depth overlay |
| `B` | Switch between the modified and original city at the same rainfall |
| `D` | Impact details (both cities side by side) |
| `A` | Recommend a budget plan and export a JSON report |
| `T` | Cycle historical ERA5 3-hour rainfall peaks |
| `G` | Bellandur terrain preview (experimental, offline) |
| `R` then `Y` | Reset city, budget and rainfall |
| `H` | Help overlay listing every control |

Green highlight = legal placement, red = illegal (nothing is charged when illegal).

## What is real, and what is simulated

| On screen | Source |
|---|---|
| Flood depth everywhere in the game | **Simulator-trained CNN estimate** |
| City layout, elevation, drainage, population, costs | **Fictional game parameters**, seed 42 |
| Rainfall presets from `T` | **ERA5 reanalysis** 3-hour windows (CC BY 4.0) via Open-Meteo |
| Station figures quoted in the docs | **NOAA observations**, quality-flagged (two entries are *suspect*) |
| Bellandur preview / storage study | **Real terrain, OSM, land cover**; depths are an **estimated sensitivity** |
| Observed real flood depth | **None acquired** |

Full classification: `docs/DATA_PROVENANCE.md`.

## Measured performance (this machine)

Intel Core i7-13650HX, OpenVINO 2026.5.0, FP32 IR, batch 1, 50 warm-ups + 500 calls:

| Configuration | Median | Mean | P95 | Inferences/s |
|---|---:|---:|---:|---:|
| **FP32, 4 threads (deployed)** | **0.140 ms** | 0.164 ms | 0.298 ms | 6,117 |
| FP32, 8 threads | 0.196 ms | 0.237 ms | 0.399 ms | 4,220 |
| FP16, 8 threads | 0.166 ms | 0.208 ms | 0.383 ms | 4,814 |

Model 318.2 KiB · 76,833 parameters · MAE 5.872 mm · RMSE 9.369 mm · F1 0.9885 ·
IoU 0.9773 against held-out simulator labels. ONNX Runtime was **faster** than
OpenVINO in the retained 8-thread benchmark; no contrary claim is made.
Details: `docs/BENCHMARK_RESULTS.md`, `results/benchmark_v2.json`.

## Reproduce everything

```powershell
.venv\Scripts\python -m pytest tests -q          # 48 tests
.venv\Scripts\python verify_demo_scenarios.py    # every number in the demo script
.venv\Scripts\python benchmark_openvino.py       # CPU configuration benchmark
.venv\Scripts\python audit_surrogate.py           # 750-sample held-out audit
.venv\Scripts\python station_events.py            # NOAA station evidence (network)
.venv\Scripts\python rainfall_phase2.py           # ERA5 windows + comparison (network)
.venv\Scripts\python bellandur_pilot.py           # OSM/terrain acquisition (network)
.venv\Scripts\python pilot_rasters.py             # metric grids
.venv\Scripts\python bellandur_replay.py          # storage ledger
.venv\Scripts\python compare_terrain.py           # terrain / loss sensitivity
```

Only the first run of the data scripts needs network access; raw inputs are cached
with SHA-256 manifests. Training and export (`generate_dataset.py`,
`train_flood_cnn.py`, `export_flood_model.py`) are **not** required to run the demo
and would overwrite V1 artefacts.

Submission packaging: `.venv\Scripts\python make_submission.py` builds
`dist/floodline_ai_submission.zip`.

## Documentation

| Document | Contents |
|---|---|
| `docs/DEMO_SCRIPT.md` | Five-minute demo with exact controls and expected numbers |
| `docs/FINAL_SUBMISSION_CHECKLIST.md` | Submission checklist and package contents |
| `docs/REQUIREMENTS_TRACEABILITY.md` | Requirement → implementation → evidence matrix |
| `docs/ARCHITECTURE.md` | Components, data contract, runtime flow |
| `docs/MODEL_CARD.md` | Model details, metrics, intended use, limitations |
| `docs/BENCHMARK_RESULTS.md` | Latency, throughput, thread, FP16 results |
| `docs/DATA_PROVENANCE.md` | Source, licence, transformation, redistribution |
| `docs/LIMITATIONS.md` | Scientific limitations and explicit non-claims |
| `docs/FINAL_TEST_REPORT.md` | Test inventory, commands, manual checks |
| `docs/JUDGE_QA.md` | 34 technical questions with grounded answers |
| `docs/PRESENTATION_OUTLINE.md` | 10 slides + 60-second/3-minute/5-minute pitches |
| `docs/RAINFALL_PHASE2.md` | Rainfall audit and simulator suitability |
| `docs/FINAL_ENGINEERING_REPORT.md` | Full engineering handover |
| `docs/PROJECT_STATUS.md` | Session checkpoint and next steps |

## Layout

```
main.py                 game loop, AI panel, overlays
game/                   city generation, tiles, budget, interventions, rendering
simulation/             flood_engine.py (labels) + storage_v2.py (geographic study)
generate_dataset.py     dataset generation + shared encode_city preprocessing
ai/                     CNN definition, OpenVINO predictor, simulator fallback
advisor.py              budget-aware search with simulator verification
scenario_tools.py       ERA5 presets, plan export
benchmark_openvino.py   CPU benchmark
verify_demo_scenarios.py  reproducible demo numbers
tests/                  48 regression tests
data/, models/, results/  datasets, artefacts, measured reports
```

Superseded files kept for provenance and excluded from the package:
`main_backup.py`, root `flood_engine.py`, `simulation/flood_engine_backup.py`, and
the root `test_*.py` exploration scripts. Run `pytest tests` (a `pytest.ini` also
restricts default collection to `tests/`).

## Licence and attribution

Project code: provided as-is for the hackathon submission. Third-party data
retains its own licence — ERA5/Open-Meteo (CC BY 4.0), NOAA ISD (public domain),
Mapzen/Tilezen and Copernicus DEM (attribution; © European Union, ESA, Airbus),
OpenStreetMap (ODbL 1.0, © OpenStreetMap contributors), ESA WorldCover (CC BY 4.0).
See `docs/DATA_PROVENANCE.md` before redistributing.

## Known limitations

Circular supervision (labels come from our own uncalibrated simulator); fixed city
template and uniform rainfall; no wet initial states; no uncertainty estimate; a
heuristic advisor that is not optimal; one geographic footprint, so V2 training was
deliberately deferred. Details: `docs/LIMITATIONS.md`.
