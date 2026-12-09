# FLOODLINE AI checkpoint, 8 December 2026

Read both root handoffs. Actual branch feature/ai-flood-model differs from earlier cherry report. Preserve modified main.py and untracked work. No competition guide identified. No UI launch or hardware rebenchmark this session.

Existing Windows Python 3.11.9. V1 metadata lists 5000 synthetic scenarios across 500 cities. Encoder scales 10/100/1000, lake channel 6. Training report records 76833 parameters, 50 epochs and simulator MAE 0.005872 m. Benchmark report covers 750 samples. Weights, exports and prediction image present. Predictor has zero override but no general wet-state rejection. Pilot checks dry state. V1 unchanged.

Run from project root

    .venv\Scripts\python -m pytest tests -q
    .venv\Scripts\python rainfall_pilot.py

18 baseline tests passed, then 24 including synthetic ingestion checks. First run downloads one small response via Windows curl. Cached replay verified identical metrics. Keep raw and manifest together under data/real_world/bengaluru_era5_20220904_v1. Replay checks SHA256 and regenerates only matching hybrid development outputs.

Credit Open-Meteo and ECMWF Copernicus ERA5. See [hourly definitions](https://open-meteo.com/en/docs/historical-weather-api), [service terms](https://open-meteo.com/en/terms) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution and identify transformations. Check service eligibility before commercial use.

Requested Bengaluru 12.97N 77.59E. Returned coarse grid point 13N 77.5E. Hourly total precipitation used as rainfall proxy. September 4-6 2022 UTC hour labels yield coverage Sep 3 23:00 through Sep 6 23:00 UTC (IST adds 05:30). All 24 disjoint triples complete, 20 positive, range 0-6.4 mm, median 0.8 mm. Short reanalysis sample cannot characterize city extremes.

data/hybrid/bengaluru_era5_20220904_v1 contains report.json and development.npz. Each independent dry replay spreads the total uniformly over 12 steps and the fictional city. Seed 987654 absent from V1 dataset but used previously for smoke testing. Verified X (24,10,15,15), finite simulator y (24,15,15). OpenVINO land MAE 0.129 mm and RMSE 0.524 mm against simulation only. Low rainfall limits interpretation.

Next inspect [KSNDMC resources](https://data.opencity.in/organization/ksndmc?groups=bengaluru) for timestamped gauge increments, station coordinates, terms and quality flags. No verified subdaily gauge series yet. Compare aligned intervals with ERA5. Keep daily totals descriptive. Reserve independent storm periods and city seeds before expansion. Keep this entire pilot in development. Independent flood observations still missing.

## Phase 2 checkpoint

See [Phase 2 rainfall and simulator suitability](RAINFALL_PHASE2.md). Aligned September ERA5 24h rainfall 14.4 mm versus reported 131.6 mm. October aligned 13.9 mm versus reported 186.2 mm at GKVK. ERA5-Land returned nulls. Source manifests, complete 3h windows, distribution plot and sensitivity runs are versioned separately. Future event and city seeds reserved. Local gauges and IMERG time series still pending. No V1 or simulator changes. Ran .venv\Scripts\python rainfall_phase2.py and .venv\Scripts\python -m pytest tests -q, 25 passed.

## Autonomous engineering checkpoint

Read docs/FINAL_ENGINEERING_REPORT.md for the A-K completion matrix, audit, model card, calibrated-versus-simulated distinctions, source credits, paths, verification results and remaining work. The README now describes the actual demo.

Acquired NOAA station 43295099999 annual files for 2022 and 2024. The development extraction retained 37 reports and both flagged September 24-hour totals. Current OSM and Mapzen data cover a Bellandur pilot. Copernicus and ESA WorldCover native pixel windows supplement the metric grids. The WorldPop host rejected range requests. No measured geographic drain or flood-depth labels were acquired. Reserved June forcing and seeds were excluded from development.

Added simulation/storage_v2.py and independent terrain/loss sensitivity runs. The closed, loss-free September example stored 8,100 m3. Maximum depth depended materially on grid resolution and terrain. V2 training gate remains closed. Recomputed V1 holdout agreement across all three CPU backends. MAE 5.872 mm, IoU 0.9773, largest backend discrepancy 5.37e-7 m or less.

Game keys T, G and A select ERA5 peaks, preview terrain and export verified budget recommendations. Existing V1 files were preserved except for the explicit wet-input guard and additive game controls. Baseline 25 tests, final 36 passed. SDL dummy-driver smoke test passed. pip check passed. Installed Shapely, pyproj and rasterio in the existing venv. Ran station_events.py, bellandur_pilot.py, pilot_rasters.py, bellandur_replay.py, compare_terrain.py, audit_surrogate.py and test_live_prediction.py. Reproduction commands and limitations are in the engineering report. Next unfinished task is timestamped pilot-area forcing and outfall data for boundary validation, followed by an independent region. Check competition rules and presentation on the actual display before submission.

## Final submission readiness pass, 8 December 2026

No V1 artefact was retrained, overwritten or deleted. The numerical simulator, V1 dataset, weights, ONNX export and derived reports are byte-unchanged.

The official Intel Safe Bengaluru guide was searched for and is still not available, so `docs/REQUIREMENTS_TRACEABILITY.md` traces evidenced requirements only and marks the guide-dependent rows unverifiable rather than inventing criteria.

Engineering changes this pass, all additive or corrective: the app no longer crashes when the OpenVINO IR is missing and falls back to a clearly labelled `SimulatorPredictor`; the help overlay and panel hints now list every control and the scientific caveats; the clipped relocation label and hints were shortened and a proportional fit helper guards the fixed-width panels; the misleading always-zero tile "Water level" row was replaced by a pointer to the AI panel; reset now also restores the 600 mm default storm, clears notifications and resets the historical index.

Measured, not assumed: `benchmark_openvino.py` swept 1/2/4/8/14 threads and both performance hints. Four threads is the fastest batch-1 configuration (median 0.140 ms, 6,117 inferences/s) and is bit-identical to eight threads (max difference 0.0 m), so it is now the default with `FLOODLINE_OV_THREADS` as an override. FP16 was produced as a separate IR (174 KiB, MAE 0.005871 m, max deviation 1.3e-4 m) and rejected as slower. INT8 was not attempted because NNCF is absent. ONNX Runtime remained faster than OpenVINO in the retained 8-thread benchmark and that is still reported.

`verify_demo_scenarios.py` reproduces every number in `docs/DEMO_SCRIPT.md`: 600 mm gives 168/210 flooded cells, 72 roads, 3,161 residents and 0.510 m mean depth; `T` gives 6.4 mm and 9.7 mm reanalysis peaks with zero flooded cells; drain (1,0) plus relocate (6,0) costs Rs. 10,000 and removes 194 residents from exposure without changing depth; `A` returns drain (1,0) and relocate (6,0) with 436 exposure avoided and a 5.449 mm worst local increase, rejecting a road raise with the same headline benefit and a 106.648 mm local increase.

Testing: 48 passed, `pip check` clean, headless run exercised H/D/F/B/R+Y/T/G, the package was extracted to a temporary directory and passed the same 48 tests while loading the model. `pytest.ini` now restricts collection to `tests/` so the root exploration scripts cannot be collected by accident.

Submission package: `dist/floodline_ai_submission.zip`, 120 files, ≈5.3 MB, built by `make_submission.py`, with a per-file SHA-256 manifest. `run_demo.bat` launches through the existing `.venv`. No commit, push, deploy or upload was performed.

Remaining: human display pass on the venue monitor; obtain the official guide; decide on deleting the superseded root scripts; legal review of ODbL share-alike before public release.

## 3D command centre integration, 9 December 2026

Expanded 12-channel model integrated into the Panda3D app with dual-model selection (expanded -> V1 -> simulator fallback). New args: --model, --terrain, --city-family, --quality, --bellandur, --demo, --camera. HUD gained model/quality/camera/demo controls and model/device rows. Camera presets: overview, street, close. Bellandur real-data mode renders OSM/terrarium-derived tiles with estimated heights and runs no flood model. Cinematic 9-step demo drives real predictions. Regression: 56 tests passed. Screenshots: dry, flooded, expanded, V1, Bellandur, demo. Windowed launch verified. FPS >300 at 1600x900 offscreen.
