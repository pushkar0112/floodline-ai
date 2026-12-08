# FLOODLINE AI engineering handover | 8 December 2026

## Executive summary

The Windows demo runs the existing Intel OpenVINO surrogate, compares player interventions and exports simulator-checked recommendations. Historical rainfall can drive the fictional city. An independent 750 m Bellandur experiment now has two elevation products, mapped infrastructure and a reproducible water-volume ledger. Its depths depend strongly on the routing boundary, terrain and assumed losses. This is a demonstration and sensitivity study. Field deployment and emergency decision support would require independent calibration and validation.

## Completion and submission checklist

| Phase | Status | Evidence and remaining work |
|---|---|---|
| A Repository audit | Completed | Baseline 25 tests. Architecture and known gaps below. Final headless game test exercises rendering, OpenVINO and keyboard events. |
| B Acquisition | Partially completed | Two station-year files, ERA5 event series, OSM, two terrain products and WorldCover. Local infrastructure capacity, population subset and aligned flood depths pending. |
| C Geographic grid | Partially completed | EPSG:32643 grids at 50 m and 25 m. Centre samples, vector intersections and DEM mask. OSM relations and completeness assessment remain. |
| D Simulator | Partially completed | Time-varying rain, initial storage, losses, downhill routing, closed boundaries, volume ledger and analytical checks. Outfall stages, drains and lake storage remain unresolved. |
| E Training dataset | Blocked | Only one geographic footprint. Terrain and sink sensitivities below materially change labels. No defensible independent region split or agreed V2 label contract. |
| F AI training | Not applicable | V2 training gate unmet. Existing V1 evaluated against a simple baseline and by rainfall intensity. |
| G Intel deployment | Completed for V1 | Existing CPU benchmark and fresh three-backend equivalence check. V2 optimization conditional on training. |
| H Recommendations | Partially completed | Two-action greedy search, AI shortlist, numerical verification and audited tradeoffs. No global optimality or unseen-storm efficacy claim. |
| I Game integration | Partially completed | Existing gameplay, historical presets, geographic preview, budget recommendations and JSON export. Geographic routing remains an offline experiment. |
| J Quality assurance | Partially completed | 36 focused tests pass. Human display and interaction review pending. |
| K Submission | Partially completed | Reproduction, demo, model card, benchmark and Q&A available. Official submission requirements and original guide unverified. |

## Architecture and model card

CityMap and game/tile.py define fictional terrain, population and legal interventions. generate_dataset.encode_city produces float32 (10,15,15) with elevation/10, drain capacity/100, blockage, three intervention flags, lake, house, road and rainfall/1000. The four padded 3x3 convolutions and final 1x1 layer in ai/flood_cnn.py emit dry-state final depth. The export masks lakes. The live predictor now rejects wet initial states and the game retains separate prediction buffers. Raw physical elevations, spatially varying rain, storm histories and geographic exposure exceed this contract. The root and backup engine files coexist with the active simulation/flood_engine.py. Root training scripts can begin work on import. Use the named read-only audit and focused tests.

V1 has 76,833 parameters trained on numerical labels. Of 5,000 scenarios, 3,500/750/750 are grouped by city seed. Shared roads and terrain limit independence of spatial layouts. The June 1-5 2024 UTC holdout and reserved city seeds remain unused for evaluation. Annual station caching includes June bytes but event extraction selects only September 2022 and October 2024. Future splits must hold out overlapping windows, related forcing products, neighboring regions and intervention variants together.

audit_surrogate.py checked all 750 held-out cases. Land MAE 5.872 mm, RMSE 9.369 mm, maximum error 81.976 mm, MSE 0.00008778 square metres, precision 0.9901, recall 0.9870, F1 0.9885, IoU 0.9773. Uniform depth equal to rainfall gave MAE 58.259 mm and IoU 0.7687. CNN MAE by increasing V1 rainfall bin was 0.060, 4.161, 5.535, 8.174 and 11.431 mm. Raw export checks omit the application dry-zero override. Source results and bin edges are in results/v1_readonly_audit.json. Unknown geographic or real flood predictive accuracy.

## Intel deployment

On the i7-13650HX, the retained benchmark used batch one, eight CPU threads, FP32, 50 warmups and 500 calls per backend. Mean/median/P95 ms were 0.325/0.303/0.513 for PyTorch, 0.150/0.148/0.163 for ONNX Runtime, and 0.236/0.238/0.313 for OpenVINO. The OpenVINO median speedup over PyTorch was 1.27x. Setup and preprocessing are outside these latency figures. See models/benchmark_report.json for versions, throughput and full precision. This session loaded the original weights, ONNX and IR and measured maximum absolute differences of 5.37e-7 m or less against batched PyTorch. No new model training or latency benchmark. Existing results/flood_predictions.png illustrates simulator-label predictions.

## Data, geography and independent evidence

- NOAA NCEI Global Hourly station 43295099999 at 12.96667 N, 77.58333 E. Two cached annual public files yielded 37 reported, possibly overlapping accumulations in the two four-day development periods. The data contain two direct three-hour entries, a trace on October 20 and a coded 0.1 mm on October 21. September 5 at 03:00 UTC has 24-hour entries 132.0 and 131.6 mm, both condition 3, quality 2 (suspect). October 22 at 03:00 UTC has 17.0 and 17.1 mm with the same flags. Keep conflicting entries and trace qualifiers. In particular, the October ERA5 13.9 mm is much closer to these station values than to the 186.2 mm GKVK report. Neither station measures the entire grid footprint. Preserve accumulation periods and avoid summing overlapping fields. [NOAA ISD format](https://noaaisd.blob.core.windows.net/noaa-isd/pub/data/noaa/isd-format-document.pdf)
- ERA5, ERA5-Land, KSNDMC, IMD and IMERG acquisition history, terms, distributions and aligned totals are in [Phase 2](RAINFALL_PHASE2.md). September aligned ERA5 was 14.4 mm in 24 hours. Reanalysis estimates are reused only as example forcing. The ERA5-Land responses contained nulls.
- The Bellandur square is centred at 77.665 E, 12.927 N. Mapzen AWS Terrarium zoom 13 provides the terrain samples on a projected UTM 43N grid. Global sources include SRTM. Individual input provenance and local vertical bias are unresolved. OpenStreetMap contributors supplied 223 highway ways, 294 closed building ways, 2 water polygons, 7 waterway ways and 43 land-use ways in the buffered extract. Counted lengths and unioned area fractions use the clipped study grid. Highway length includes paths. OSM relation multipolygons are omitted. Empty vector cells mean no extracted feature. No surveyed drainage or population is inferred. [Mapzen attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) and [OSM copyright/ODbL](https://www.openstreetmap.org/copyright).
- Copernicus GLO-30 surface elevation subset is 26 by 27 native pixels. Compared at 900 cell centres, its median difference from Mapzen is -1.698 m and largest absolute difference is 14.064 m. These include surface and sampling effects. ESA WorldCover 2021 v200 returned 84 by 84 native pixels, with 411 of the 900 study-grid centres classified built-up. This categorical proxy cannot specify permeability. Native GeoTIFF subsets retain source pixels, transform and CRS. Source SHA-256 for complete raw downloads and subset SHA-256 for clipped rasters are in their manifests. Copernicus DEM accessed December 8, 2026. Credit European Union, ESA and Airbus under the GLO-30 licence, and ESA WorldCover 2021, CC BY 4.0. [Copernicus registry](https://registry.opendata.aws/copernicus-dem/) and [WorldCover](https://esa-worldcover.org/en/data-access).
- WorldPop 2020 India constrained population source rejected HTTP range reads. The country raster exceeds the small-download scope. Building footprint area remains a descriptive exposure proxy. No measured drainage capacity, administrative population assignment, or licensed storm-drain model was acquired.
- The Karnataka State Disaster Management Authority documents flood impacts and drain blockages around Bellandur. RMSI maps document locality-level flood evidence. Neither source supplies a verified time-aligned measured depth grid for this pilot. Other NRSC Karnataka products located covered different dates or areas. [State flood risk management plan](https://revenue.karnataka.gov.in/uploads/media_to_upload1712739726.pdf#page=84) and [RMSI August advisory](https://pieronline.rmsi.com/EventAdvisory/Advisories/RMSI_Bengaluru%20Flood_2022.pdf).

## Simulator and suitability decision

V2 is a square-cell surface storage experiment with uniform hourly forcing, explicit initial depth, optional capped infiltration and drainage losses, no flow across the exterior and conservative four-face transfers. A linear diffusivity of 1 square metre/second is an illustrative assumption. Donor limits enforce nonnegative depth. Infiltration is applied before drainage. There is no sewer dynamics, surveyed lake stage, vertical-datum reconciliation, or stage-discharge boundary. V1 continues to supply the game simulator. V2 treats water bodies as ordinary surface cells.

14.4 mm across 562,500 square metres supplies 8,100 cubic metres. Dry, closed, loss-free Mapzen runs at both resolutions and 120/60/30-second steps had absolute residuals below 6e-11 cubic metres. At 30 seconds, maximum final depth was 0.373 m at 50 m resolution and 0.628 m at 25 m. Replacing terrain by Copernicus at 25 m yielded 0.558 m. A hypothetical uniform 1 mm/h infiltration or drainage rate gave 0.168 m. Uniform initial 20 mm gave 1.697 m. These are sensitivity results, not estimates of the depths reached at Bellandur. The soil or pipe loss mechanisms cannot be identified from these aggregate experiments. Final-stage maxima are resolution dependent. Geographic label generation and surrogate selection are deferred pending a second catchment, justified boundaries and forcing.

## Intervention and application report

A ranks legal single actions using OpenVINO, verifies the best eight with V1, and repeats once within the remaining budget. A second greedy baseline evaluates all legal single actions at each step using the simulator. Both reject new threshold crossings and require reduced exposed residents or flooded cells. The final selection prioritizes exposure, then the sum of worst local increases, then flooded-cell reduction and cost. Intermediate depth increases below the threshold are recorded. This heuristic can miss interactions requiring a temporarily unfavorable action.

At 600 mm, seed 42 and Rs. 50,000, the shortlist proposed a road raise then relocation, with modeled exposure down 436 for Rs. 12,000. Its first action increased one local depth by 106.648 mm. The selected all-candidate greedy plan cleaned the drain at (1,0) and relocated residents at (6,0), achieving the same reduction for Rs. 10,000 with a largest local increase of 5.449 mm. The drain alone reduced modeled exposure by 242 and flooded cells by one. Relocation accounted for 194 exposed residents and zero fewer flooded cells. Each result uses the same storm in the no-action reference. This example tests decision support within the game.

## Verification, inventory and reproduction

Baseline command and final command were both .venv\Scripts\python -m pytest tests -q. Baseline 25 passed. Final 36 passed, zero failures. The SDL dummy driver ran the game, loaded the IR, rendered frames, selected historical rain, opened/closed the geographic preview and quit. The focused suite includes synthetic ingestion failures, interval completeness, flat/routed storage, loss accounting, nonnegative depths, slope convergence, geographic shapes, station source hashes, zero budget and rejection of wet V1 input. pip check found no broken requirements. The live inference script ran 0/100/300/600/1000 mm with simulator MAEs 0/3.112/4.917/7.219/11.986 mm. The backend check ran independently over all V1 test indices. Final keyboard/mouse ergonomics and projection/display legibility need human verification.

| Files | Purpose |
|---|---|
| station_events.py, data/real_world/noaa_isd_v1/ | Source manifests, annual station archives, event reports |
| bellandur_pilot.py, pilot_rasters.py, data/real_world/bellandur_v1/ | Bounded acquisition and native rasters |
| simulation/storage_v2.py, bellandur_replay.py, compare_terrain.py | Conservative experiment, terrain comparison and loss sensitivity |
| results/bellandur_v1/ | Metric grids, classified centres, geography.png, storage.png, physical ledgers |
| advisor.py, scenario_tools.py, main.py | Search, export, presets and geographic preview |
| ai/flood_predictor.py, audit_surrogate.py | V1 input guard and read-only backend audit |
| tests/test_storage_demo.py, tests/test_demo_startup.py, tests/test_pilot_artifacts.py | Regression and application checks |
| results/scenario_reports/, results/v1_readonly_audit.json | Individual recommendation reports and model evaluation |

Three geospatial dependencies were installed into the existing venv after inspection, Shapely 2.2.0, pyproj 3.7.2 and rasterio 1.4.4. Use the launch and reproduction commands in [README](../README.md). Run compare_terrain.py after pilot_rasters.py to reproduce the sensitivity table. Offline analysis uses cached data. For the historical record use the raw response or cached native window with its manifest. Live OSM changes over time.

## Judge questions and next handoff

**What does Intel accelerate?** The deployed FP32 CNN supplies live depth inference and ranks candidate interventions on CPU. The physical accounting and verification run separately.

**What is genuinely observed?** Station reports carry their own durations and quality flags. Terrain, land-cover maps and OSM geometries supply geographic context. Infrastructure capacities and population in the playable mode are fictional. All model target depths are simulated.

**What would support a forecast?** An event-aligned gauge hyetograph, surveyed outlets and drainage constraints, antecedent conditions, an independent measured flood footprint or depth series, and a second spatial holdout. Start by obtaining timestamped Bellandur-area gauge increments and an outfall inventory. Keep the June holdout sealed.

**Submission action.** Run the demo on the intended display and compare the package against the official guide when available. No competition-compliance determination, external submission or Git push was made.
