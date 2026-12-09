# Final test report — 8 December 2026

All results below were produced in this session on the demo machine. Nothing is
carried over from an earlier report unless it is labelled "retained".

## Environment

| Item | Value |
|---|---|
| OS | Windows (win32), Git Bash shell |
| Python | 3.11.9 (`D:\Hackathon\Intel\intel-safe-bengaluru\.venv\Scripts\python.exe`) |
| CPU | 13th Gen Intel Core i7-13650HX (14 cores / 20 threads) |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.4.6 |
| pygame | 2.6.1 (SDL 2.28.4) |
| OpenVINO | 2026.5.0 (23836-f36b4c17f38) |
| ONNX / ONNX Runtime | 1.23.2 / 1.32.0 |
| Shapely / pyproj / rasterio | 2.2.0 / 3.7.2 / 1.4.4 |

## Commands executed and actual results

| # | Command | Result |
|---|---|---|
| 1 | `.venv\Scripts\python -m pytest tests -q` | **48 passed** in 1.40 s (then 1.78 s, 2.99 s on repeats) |
| 2 | `.venv\Scripts\python -m pytest -q` (from repo root, `pytest.ini`) | **48 passed**, 2.99 s — root `test_*.py` are no longer collected |
| 3 | `.venv\Scripts\python -m pip check` | `No broken requirements found.` |
| 4 | Headless app run (`SDL_VIDEODRIVER=dummy`) driving `H H D F B R Y T G QUIT` | Clean `SystemExit(None)` after 10 frames; OpenVINO loaded; geographic preview opened and closed |
| 5 | Headless run driving `R Y T` and asserting captions | Reset caption `… | Game scenario | …`; then `… | ERA5 estimate ending 2022-09-06T14:00:00Z | …` |
| 6 | `.venv\Scripts\python benchmark_openvino.py` | 8 configurations measured, `results/benchmark_v2.json` written |
| 7 | 4-thread vs 8-thread element-wise comparison, all 750 samples | **max difference 0.0 m** (bit-identical) |
| 8 | `.venv\Scripts\python verify_demo_scenarios.py` | `results/demo_scenarios.json` written; all demo numbers reproduced |
| 9 | `export_plan(CityMap(42), 600, 50000, predictor)` | Report written; chosen plan = drain (1,0) + relocate (6,0), Rs 10,000, 436 exposure avoided, +5.449 mm worst local increase |
| 10 | `.venv\Scripts\python make_submission.py` | 120 files, `dist/floodline_ai_submission.zip`, ≈5.3 MB |
| 11 | Unzip package to temp dir, then `pytest tests -q` there | **48 passed** in a clean extraction |
| 12 | Import `main`, `advisor`, `scenario_tools`, `FloodPredictor` in the clean extraction | OK; backend `OpenVINO FP32 (4T)` |

The package test used the project's virtual environment but the *extracted* source
tree on `sys.path`, so it verifies that the archive is self-sufficient apart from
installed dependencies.

## Test inventory (48 tests)

| File | Tests | Coverage |
|---|---:|---|
| `tests/test_budget.py` | 8 | Budget start, affordability, deduction, negative guard, reset, serialisation |
| `tests/test_interventions.py` | 10 | Intervention count, legality per tile type, duplicate rejection, budget rejection, tile mutation, export shape |
| `tests/test_contract.py` | 9 | **New.** Encoder channel contract, shape/wet-state rejection, model-vs-simulator agreement, rainfall/wet-input guards, missing-model error, simulator fallback equality, advisor budget + tradeoff disclosure, zero-budget behaviour, 3-hour historical windows |
| `tests/test_ui_labels.py` | 3 | **New.** Intervention labels fit the left panel; AI panel labels fit 148 px; headless reset and historical-storm captions |
| `tests/test_storage_demo.py` | 7 | Storage mass balance (3 cases), closed-slope transfer + convergence, invalid forcing, zero-budget advisor, wet-input rejection, historical selection |
| `tests/test_rainfall.py` | 6 | Hour-label validation, missing/duplicate/unit handling, invalid values (−1, NaN, bool) |
| `tests/test_rainfall_phase2.py` | 1 | Only contiguous preceding hours may be summed |
| `tests/test_pilot_artifacts.py` | 3 | Metric grid CRS/shape/ranges; station manifest hashes; suspect duplicate reports retained |
| `tests/test_demo_startup.py` | 1 | Headless end-to-end frame with historical storm and geographic preview |

## Requirements from the mission, and the check used

| Requirement | How it was verified | Result |
|---|---|---|
| Clean application startup | Headless run + `test_demo_startup` | Pass |
| Data loading | `benchmark_openvino.py` loads dataset; station/grid tests | Pass |
| Model inference | `test_predictor_depth_tracks_simulator`; 750-sample audit | Pass (MAE 5.872 mm) |
| Rainfall controls | `set_rainfall` clamp + arrows exercised headless; slider drag not simulated | Partial → arrow/keys verified, mouse drag manual |
| Intervention recommendations | `test_advisor_plan_respects_budget_and_reports_tradeoffs`; `export_plan` run | Pass |
| Geographic preview | Headless `G` open/close; `test_metric_pilot` for the underlying rasters | Pass |
| Report generation | `export_plan` wrote `results/scenario_reports/*.json` | Pass |
| Reset functionality | Headless `R`→`Y` with caption assertion | Pass |
| Missing-file handling | Missing IR → `FileNotFoundError`; missing `geography.png`/`windows.csv` → notification, no crash | Pass |
| Invalid-input handling | Rainfall −1/1001, wet city, non-15×15 grid, NaN forcing, negative rainfall | Pass |
| Headless Pygame rendering | Dummy SDL driver rendered 10 frames with all overlays | Pass |

## Manual checks that remain (cannot be automated here)

1. **Visual pass on the presentation display** — help overlay legibility, AI panel
   density, impact dashboard, geographic overlay, notification length.
2. **Mouse interaction feel** — slider drag, card clicks, tile hover/click on a real
   pointer. Headless tests dispatch events but do not simulate dragging.
3. **Window/projector behaviour** — the layout is fixed at 1280 × 800; confirm the
   projector does not crop and that focus/alt-tab behave.
4. **`run_demo.bat` by double-click** — the script logic and exit-code handling were
   reviewed but not executed via Explorer.
5. **Advisor wall-clock in the demo** — `A` runs two searches; the reported 5–15 s
   range is from this session's runs and should be re-timed on the demo machine.
6. **GPU devices** — `GPU.0` / `GPU.1` are detected but deliberately unused; no GPU
   claim is made or tested.
7. **Network re-acquisition** — `station_events.py`, `rainfall_phase2.py`,
   `bellandur_pilot.py` were not re-run (cached inputs verified by hash instead).

## Failure modes exercised

| Injected condition | Observed behaviour |
|---|---|
| `models/flood_cnn.xml` absent | `FileNotFoundError`; app falls back to `SimulatorPredictor` and labels it |
| Model path missing in `FloodPredictor(path)` | Explicit `FileNotFoundError` (tested) |
| City with non-zero `water_level` | `ValueError("V1 requires a dry initial city")` |
| Rainfall < 0 or > 1000 | `ValueError` from both predictors |
| 14×15 grid | `ValueError` from `encode_city` |
| Zero budget | Advisor returns `[]` |
| Missing/unknown historical event | `ValueError`; UI shows "Historical rainfall unavailable" |
| Missing `geography.png` | Notification "Terrain preview unavailable. Run bellandur_pilot.py." |
| Corrupted cached raw file | Manifest SHA-256 mismatch raises (see `test_pilot_artifacts`) |

## Honest gaps

- No test asserts pixel appearance; only geometry (label widths) and event handling.
- `simulation/storage_v2.py` has unit-level mass-balance tests but the geographic
  pipeline's end-to-end rerun is not part of the suite (it needs network or cached
  raw files).
- No coverage of `visualize_predictions.py` or the training scripts; they are
  reproduction utilities, not runtime code.
- Two mismatches are known and disclosed rather than fixed: the CNN reports 168
  flooded cells where the simulator reports 167 at 600 mm/seed 42, and the retained
  PyTorch-vs-OpenVINO benchmark was not re-run in this session.
