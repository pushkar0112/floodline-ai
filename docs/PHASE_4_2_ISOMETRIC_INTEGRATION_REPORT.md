# FLOODLINE AI — Phase 4.2: Controlled Isometric Renderer Integration Report

## 1. Summary

Integrated the approved Phase 4.0 2.5D Isometric Renderer (`game/isometric_city_map.py`, `game/isometric_sprites.py`) across FLOODLINE AI's live map viewports while keeping `game/city_map.py` intact as a reversible fallback selected via `FLOODLINE_MAP_RENDERER`.

---

## 2. Controlled Switch & Screen Integration

### Shared Map Renderer Factory ([game/map_renderer.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/map_renderer.py))
- Added `validate_map_renderer_mode`, `get_configured_map_renderer`, and `create_map_view`.
- Supported modes via `FLOODLINE_MAP_RENDERER`:
  - `isometric` *(default)*: instantiates `IsometricCityMapView` cleanly bounded within each screen's existing map viewport.
  - `orthographic` *(fallback)*: instantiates `CityMapView` seamlessly (`FLOODLINE_MAP_RENDERER=orthographic .venv/bin/python main.py`).

### Integrated Screens & Cross-Screen Bug Fix
- [game/dashboard.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/dashboard.py) (`CityPreparationScreen`): Uses `create_map_view(origin_x=24, origin_y=78, tile_size=36, show_grid=True)`. Fixed `[G]` keyboard event order so toggling the grid does not double-toggle when isometric view handles `K_g`.
- [game/intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py) (`IntelligenceCentreScreen`): Uses `create_map_view(origin_x=24, origin_y=114, tile_size=34, show_grid=True)` with cached filled isometric risk heatmap overlays and intact 3-way model selector (`simulator`, `v2_1_general`, `v2_2_navapur`) + 6 rainfall presets & custom entry.
- [game/what_if_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/what_if_screen.py) (`WhatIfComparisonScreen`): Uses two `create_map_view(..., tile_size=17)` viewports (`255×255`). Added `_get_baseline_display_city()` so `before_map` renders the true baseline city geometry side-by-side against `after_map` (deployed ponds, raised roads, relocated buildings) without altering comparison math.
- [game/storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py) (`StormSimulationScreen`): Uses `create_map_view(origin_x=24, origin_y=114, tile_size=34, show_grid=False)` driving `ContinuousIsoWaterRenderer` directly from the authoritative simulator `water_matrix`.
- [game/isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py): Updated `base_tile_w` / `target_tw` minimum (`12 px`) so `255×255` What-If mini-maps fit cleanly, suppressed crowded HUD pills when `bounds.width < 320`, and added `_ensure_cached_risk_surface()` for crisp translucent ground-plane AI heatmaps beneath 3D towers.
- [game/main.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/main.py): Tracks `self.map_renderer_mode` and clears transient `StormSimulationScreen` playback `water_depth_m` via `reset_water_depths()` when navigating out of `SCREEN_STORM` back to Preparation, Intelligence, or What-If—eliminating a pre-existing bug where re-running What-If predictions right after a completed storm double-accumulated on post-storm puddles (`0.35m -> 0.65m`).
- [game/results_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/results_screen.py): Verified untouched; continues consuming authoritative `city_state.storm_results`.

---

## 3. Authoritative Storm & What-If Verification (Isometric vs Orthographic)

Verified identical simulator outcomes across `100–600 mm` under both `FLOODLINE_MAP_RENDERER=isometric` and `FLOODLINE_MAP_RENDERER=orthographic`:
- `450 mm` baseline Navapur: `56` flooded tiles, `23` flooded roads, `20` flooded homes, `480` households affected, `0.35 m` mean / `0.81 m` peak land depth, resilience score `50`.
- `600 mm` baseline Navapur: `98` flooded tiles, `36` flooded roads, `33` flooded homes, peak `1.00 m`.
- `450 mm` prepared Navapur (4 drains cleaned, 2 retention ponds at `(5, 14)` and `(12, 11)`, road raised at `(11, 13)`, relocated `(5, 11)`): flooded roads reduced `23 -> 22`, affected households reduced `480 -> 456`, What-If reported `Households protected +24`.

---

## 4. Saved Phase 4.2 Screenshots

Saved permanently in `artifacts/phase_4_2/screenshots/` and visually verified:
- [01_normal_integrated_city.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/01_normal_integrated_city.png)
- [02_central_skyline.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/02_central_skyline.png)
- [03_selected_building.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/03_selected_building.png)
- [04_450mm_storm.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/04_450mm_storm.png)
- [05_600mm_storm.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/05_600mm_storm.png)
- [06_city_after_interventions.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/06_city_after_interventions.png)
- [07_what_if_comparison.png](file:///Users/pushkarbhuyar/Documents/floodline-ai/artifacts/phase_4_2/screenshots/07_what_if_comparison.png)

---

## 5. Measured Performance & Native Display Status

### Headless Offscreen (`SDL_VIDEODRIVER=dummy`)
- Cold `FloodlineGame` initialization: `210.75 ms`
- Normal frame (cold / cached steady): `38.48 ms` / `5.40 ms`
- Flooded `450 mm` frame (cold / cached steady): `69.37 ms` / `7.41 ms`
- Zoom (`1.95x`) / Pan (`+35, -20 px`) frame: `22.04 ms` / `5.97 ms`
- Python memory (`tracemalloc` current / peak): `11.86 MB` / `26.92 MB`

### Native Cocoa Display Check (Sandboxed CLI Limitation)
Running `.venv/bin/python` without `SDL_VIDEODRIVER=dummy` initialized `driver=cocoa` with macOS sandbox XPC warnings (`Warning: no fast renderer available`, `com.apple.hiservices-xpcservice` / `com.apple.view-bridge: Connection invalid` on `display.flip()`), resulting in `mean_ms=96.51 ms` (`p95_ms=257.28 ms`) over 15 frames due to sandboxed software window-server fallback. Because headless and sandbox-throttled XPC runs do not establish interactive GPU/Metal Cocoa frame pacing, interactive native ~60 FPS verification must be confirmed directly in an interactive desktop terminal:
```bash
FLOODLINE_MAP_RENDERER=isometric .venv/bin/python main.py
```
And fallback mode remains immediately accessible via:
```bash
FLOODLINE_MAP_RENDERER=orthographic .venv/bin/python main.py
```

---

## 6. Files Added / Modified & Regression Suite

- Added: [game/map_renderer.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/map_renderer.py)
- Modified: [game/isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py), [game/dashboard.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/dashboard.py), [game/intelligence_centre.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/intelligence_centre.py), [game/what_if_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/what_if_screen.py), [game/storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py), [game/main.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/main.py)
- Added: [tests/test_phase42_isometric_integration.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase42_isometric_integration.py)
- Added: [docs/PHASE_4_2_ISOMETRIC_INTEGRATION_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/PHASE_4_2_ISOMETRIC_INTEGRATION_REPORT.md) + `artifacts/phase_4_2/screenshots/*.png`

### Regression Suite Verification
Run after final edits:
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q
```
- Verified **129 passed, 2 skipped** (all 3 Phase 4.2 integration tests pass alongside the full suite; the 2 skipped tests are pre-existing environment-conditional OpenVINO IR checks).
