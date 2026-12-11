# FLOODLINE AI — Phase 3.9: Continuous Floodwater Visualisation Report

## 1. Objective

Replace the discrete tile-by-tile rectangular floodwater overlay in `CityMapView` with a continuous, depth-driven top-down floodwater renderer that connects water smoothly across flooded roads, yards, and overflowing canal banks while keeping rooftops, park canopies, and bridge decks visible above the water—without altering any simulator equations, `CityState` values, scores, or household metrics.

---

## 2. Existing Rendering Inspection

- [game/storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py): `StormSimulationScreen.draw()` passes `water_matrix=self.current_depth_grid` (the live interpolated simulator `15×15` float32 depth array, settling to `final_depth_grid_m` on completion) to `self.map_view.draw(...)`.
- [game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py): Displays final numeric KPIs and district metrics from `city_state.storm_results` (does not invoke `CityMapView`).
- [simulation/flood_engine.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/flood_engine.py): Exports authoritative depth thresholds `DRY_DEPTH_THRESHOLD_M = 0.12`, `FLOOD_THRESHOLD_M = 0.45`, `MODERATE_FLOOD_THRESHOLD_M = 0.45`, and `DEEP_FLOOD_THRESHOLD_M = 0.90`.
- Previous limitation in [game/city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py): `_draw_water_overlay()` filled one flat translucent `SRCALPHA` rectangle per flooded tile, producing visible `34×34` rectangular tile seams, disconnected puddles, and flat blue tinting across building rooftops.

---

## 3. Continuous Water Surface Implementation

### Dedicated Vectorized Renderer ([game/water_renderer.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/water_renderer.py))
- `ContinuousWaterRenderer.get_water_render_data(...)` operates strictly on a non-mutated copy of the `15×15` depth array and caches `(WaterRenderData)` keyed by `(grid_px, tile_size, geometry_key, blake2b(water_matrix))`.
- **Dry short-circuit:** Returns `None` immediately when no cell reaches `DRY_DEPTH_THRESHOLD_M` (`0.12 m`), avoiding extra allocation or blitting.
- **Smooth Mitchell-Netravali bicubic upsampling:** Separable clamped 4-tap `Mitchell-Netravali (B=1/3, C=1/3)` interpolation maps `15×15` cell centers smoothly to the `(grid_px, grid_px)` viewport with zero bilinear diamond facets and exact non-negativity. Interpolation is used exclusively for pixel shading.
- **Depth-dependent RGBA palette (`_DEPTH_STOPS`):**
  - `< 0.12 m` (Dry land): fully transparent (`alpha = 0`).
  - `0.12 m – < 0.45 m` (Shallow): translucent turquoise/sky blue (`alpha 58 -> 142`), preserving road markings, yards, and sidewalks underneath.
  - `0.45 m – < 0.90 m` (Moderate): deeper cerulean/royal blue (`alpha 142 -> 206`), obscuring ground boundaries.
  - `>= 0.90 m` (Deep): dark storm navy (`alpha 206 -> 232`).
- **Shoreline foam, subsurface reflections, & building-wall foaming:**
  - Crisp seafoam edge contouring (`d >= 0.12 m` outer perimeter and `0.12–0.165 m` shallow rim).
  - Deterministic subsurface wave/reflection intensity modulation (`_refl_wave`) for natural open-water texture.
  - Morphological 2px foundation foam ring (`_wall_foam_ring`) derived from the cached rooftop/bridge mask so floodwater visibly laps around building footprints.
- **Localized canal overflow:** `prepare_visual_depth_grid()` couples canal tile visual nodes strictly to cardinal land neighbors that already satisfy `depth >= 0.12 m` (leaving dry canal banks untouched at `0.0 m`).

### Layered Top-Down Compositing ([game/city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py))
- Extended `_ensure_cached_city_surface()` to also pre-render `_cached_protrusion_surface` (elevated residential pitched roofs, Central commercial building rooftops, park tree canopies, and canal bridges—excluding yards/parking lots so grounds flood around buildings) plus `[y, x]` boolean masks (`_protrusion_mask`, `_wall_foam_ring`, `_bridge_mask`, `_canal_mask`, `_raised_road_mask`) rebuilt only when city geometry or interventions change.
- `CityMapView.draw()` renders cleanly in back-to-front depth order:
  1. Cached orthographic city base (`_cached_base_surface`) + canal drift shimmer.
  2. Cached continuous floodwater surface (`wdata.surface`).
  3. Subtle curved animated wavelets (`_draw_water_ripples`) strictly on flooded open ground/streets.
  4. Cached building rooftops, tree canopies, and bridges (`_cached_protrusion_surface`) standing proud above floodwater (with an optional translucent surge glaze `wdata.deep_mask_surface` over residential roofs where catastrophic depth reaches `>= 0.90 m`).
  5. Optional grid overlay, district borders, hover, and selection brackets.

---

## 4. Performance & Multi-Rainfall Validation

Measured in headless Pygame (`510×510` map viewport, `1280×760` window) across all six rainfall scenarios after final storm completion:

| Rainfall | Flooded Tiles | Flooded Roads | Flooded Homes | Households Affected | Peak Surge | Build + Draw (Cold Matrix) | Cached Steady Draw |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 mm | 0 | 0 | 0 | 0 | 0.240 m | 31.85 ms | 1.14 ms |
| 145 mm | 0 | 0 | 0 | 0 | 0.350 m | 11.63 ms | 1.08 ms |
| 195 mm | 0 | 0 | 0 | 0 | 0.430 m | 11.99 ms | 1.08 ms |
| 300 mm | 13 | 6 | 6 | 148 | 0.590 m | 11.14 ms | 1.13 ms |
| 450 mm | 56 | 23 | 20 | 480 | 0.810 m | 10.80 ms | 1.22 ms |
| 600 mm | 98 | 36 | 33 | 791 | 1.000 m | 14.25 ms | 1.36 ms |

*(Note: 100 mm first frame includes initial static city + protrusion surface generation.)*

Visual inspection of headless screenshots across `100, 145, 195, 300, 450, 600 mm` confirmed:
- Organic rounded pools at `100–195 mm`, continuous submerged street networks at `300–600 mm`, dry bridge decks over canal overflow, preserved rooftops and trees above water, and unchanged numerical metrics (`450 mm`: `56` flooded tiles, `23` flooded roads, `20` flooded homes, `0.81 m` peak depth).

---

## 5. Files Modified / Added

- Added: [game/water_renderer.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/water_renderer.py)
- Modified: [game/city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py)
- Added: [tests/test_continuous_water_rendering.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_continuous_water_rendering.py)
- Added: [docs/PHASE_3_9_CONTINUOUS_FLOOD_RENDERING_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/PHASE_3_9_CONTINUOUS_FLOOD_RENDERING_REPORT.md)

Unmodified per preservation constraints: `simulation/numerical_solver_v1.py`, `simulation/flood_engine.py`, `game/game_state.py`, `game/results_screen.py`, `game/intelligence_centre.py`, `ai/*`, `data/*`.

---

## 6. Test Suite Verification

Command:
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q
```
- Verified **123 passed, 2 skipped** (all 3 new continuous water rendering regression tests pass alongside all existing gameplay, simulator, and AI integration tests; the 2 skipped tests are pre-existing environment-conditional OpenVINO IR checks).
