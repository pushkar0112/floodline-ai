# Data provenance, licences and redistribution

Every input used by the project is listed with its origin, transformation,
verification state and redistribution position. Nothing here is presented as
observed flood depth.

## Classification of every number shown in the application

| Shown value | Class | Origin |
|---|---|---|
| City tile types, elevations, drainage, blockage, permeability, population | **Fictional game parameters** | `game/city_map.py` (procedural, seed 42) |
| Flood depth in the AI panel, overlay, dashboard | **Simulator-generated** (CNN reproduction) | `simulation/flood_engine.py` → `models/flood_cnn.xml` |
| Intervention costs and budget | **Game rules** | `game/settings.py` |
| Rainfall slider | **Synthetic stress test**, 0–1000 mm per 3 h | user input / game default |
| Rainfall after pressing `T` | **Reanalysis estimate**, 3-hour window at a coarse grid point | ERA5 via Open-Meteo (`results/phase2_v1/windows.csv`) |
| Bellandur terrain, land cover, roads | **Real geographic inputs** | Mapzen/AWS Terrarium, Copernicus GLO-30, OSM, ESA WorldCover |
| Bellandur storage depth | **Estimated**, resolution- and loss-sensitive | `simulation/storage_v2.py` |
| Station rainfall reports | **Historical observations**, quality-flagged | NOAA ISD station 43295099999 |
| Real-world flood depth validation | **Absent** | no source acquired |

## Sources

### 1. ERA5 reanalysis rainfall (via Open-Meteo)
- Endpoint: `https://archive-api.open-meteo.com/v1/archive`, models `era5` (0.25°),
  requested at 12.97 N, 77.59 E; returned grid point 13 N, 77.5 E.
- Windows: 2022-09-03..06 and 2024-10-20..23 UTC. Hourly `precipitation` (mm per
  preceding hour), 96 hours per event, complete in both cases.
- Transformation: 24 disjoint 3-hour sums per event (`results/phase2_v1/windows.csv`).
  Hourly values are **not** multiplied, resampled or disaggregated. Daily totals are
  never divided into storm totals.
- Peaks used by the game: 6.4 mm / 3 h ending 2022-09-06T14:00Z; 9.7 mm / 3 h
  ending 2024-10-22T14:00Z.
- Licence: CC BY 4.0. Terms: <https://open-meteo.com/en/terms>. Credit Open-Meteo
  and ECMWF/Copernicus. Raw JSON is cached with SHA-256 and a manifest in
  `data/real_world/phase2_v1/`.
- Redistribution: permitted with attribution (CC BY 4.0). Retain the manifest.

### 2. NOAA ISD hourly station 43295099999 (Bengaluru HAL)
- Public annual files, ISD format; coordinates 12.96667 N, 77.58333 E.
- Retained: 37 reported accumulations across the two four-day development periods.
  Accumulation periods differ (3 h, 6 h, 24 h) and must not be summed together.
- **Quality flags preserved**: the 2022-09-05T03:00Z 24-hour entries (132.0 and
  131.6 mm) and the 2024-10-22T03:00Z entries (17.0, 17.1 mm) are condition 3,
  quality 2 — i.e. **suspect**. Trace reports keep their qualifiers. Conflicting
  duplicate entries are kept rather than resolved.
- These are station observations at one point, not area rainfall, and are used only
  as descriptive evidence and a quality-flag demonstration.
- Licence: US Government work, public domain. Format:
  <https://noaaisd.blob.core.windows.net/noaa-isd/pub/data/noaa/isd-format-document.pdf>.
- Redistribution: permitted. Keep `event_reports.csv` and per-file manifests.

### 3. Terrain — Mapzen/AWS Terrarium and Copernicus GLO-30
- Mapzen Terrarium zoom 13 tiles sampled onto EPSG:32643 grids (50 m and 25 m) over a
  750 m square centred at 77.665 E, 12.927 N.
- Copernicus GLO-30 native subset: 26 × 27 pixels, compared at 900 cell centres;
  median difference −1.698 m, max absolute difference 14.064 m vs Mapzen.
- These are surface-elevation products with different vertical characteristics; the
  difference includes real surface (DSM vs DTM) and sampling effects. Local vertical
  bias is unresolved.
- Licences: Mapzen/Tilezen attribution
  <https://github.com/tilezen/joerd/blob/master/docs/attribution.md>; Copernicus DEM
  free and open under the GLO-30 licence (credit European Union, ESA, Airbus),
  registry <https://registry.opendata.aws/copernicus-dem/>.
- Redistribution: permitted with attribution. Raw downloads and clipped native
  windows are kept with SHA-256 manifests in `data/real_world/bellandur_v1/`.

### 4. OpenStreetMap vectors
- Buffered extract around the study square: 223 highway ways, 294 closed building
  ways, 2 water polygons, 7 waterway ways, 43 land-use ways.
- Transformation: clipped to the study grid, rasterised to fractional area / length
  per cell. Multipolygon relations are omitted, so this is an incomplete inventory.
  Highway length includes footpaths. Empty vector cells mean "no extracted feature",
  not "no feature".
- Licence: ODbL 1.0, © OpenStreetMap contributors,
  <https://www.openstreetmap.org/copyright>. Derived databases must keep attribution
  and share-alike. Raw extracts are cached; if you republish a derived database,
  honour ODbL share-alike.
- Redistribution: permitted with attribution and share-alike for derived databases.

### 5. ESA WorldCover 2021 v200
- 84 × 84 native pixels over the same square; 411 of 900 study-grid centres built-up.
- Used only as a categorical proxy; it cannot specify permeability.
- Licence: CC BY 4.0, credit ESA WorldCover 2021,
  <https://esa-worldcover.org/en/data-access>.
- Redistribution: permitted with attribution.

### 6. Not acquired
- **WorldPop 2020 constrained population**: host rejected HTTP range reads; the
  country raster exceeds the agreed download scope. No population raster is used.
- **Measured drainage capacity, licensed storm-drain model, surveyed lake stage,
  time-aligned observed flood depth/extent for Bellandur**: none obtained.
- **KSNDMC/IMD subdaily gauge series**: no verified timestamped series acquired.
  `docs/RAINFALL_PHASE2.md` records the aligned ERA5-vs-report comparison
  (September: 14.4 mm ERA5 vs 131.6 mm reported 24 h at GKVK; October: 13.9 mm vs
  186.2 mm) and why the two cannot be treated as equivalent.

## Redistribution summary for the submission package

| Item | In package | Position |
|---|---|---|
| Source code, docs | Yes | Project's own |
| `models/*` (pth, onnx, xml, bin) | Yes | Trained here on synthetic labels |
| `data/flood_dataset.npz` (~1 MB) | Yes | Generated here |
| ERA5 JSON + manifests | Yes | CC BY 4.0, attribution retained |
| NOAA station CSVs + manifests | Yes | Public domain |
| Terrain/land-cover/OSM cached inputs | Yes (small) | Attribution retained; ODbL share-alike noted |
| WorldPop | No | Never downloaded |
| `.venv`, caches, `.git` | No | Excluded by the packaging script |

Before any public or commercial redistribution, re-read the current licence text
for each source; terms can change and this table records the position at
2026-12-08, not legal advice.
