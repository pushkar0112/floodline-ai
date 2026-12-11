# FLOODLINE AI — Phase 4.9: Full-Screen City Map & UI Readability Report

## 1. Executive Summary

Phase 4.9 resolves blurry/small UI text across macOS desktop displays and introduces **Full Map Mode**, allowing the player to expand the interactive Navapur isometric (or orthographic fallback) city map across nearly the entire application window beneath the top navigation bar while preserving all camera navigation, tile picking, intervention deployment, and simulation telemetry.

---

## 2. Root Causes Identified for Blurry & Small UI Text

1. **Bilinear Framebuffer Upscaling (`pygame.SCALED`)**
   - `game/main.py` previously initialized the display with `pygame.RESIZABLE | pygame.SCALED` over a fixed `(1280, 760)` logical buffer.
   - On a native macOS Retina display (`1470 × 956` reported by `pygame.display.Info()`) or resized windows, SDL upscaled the `1280 × 760` offscreen texture to fill the larger window, blurring every font glyph and panel border.
   - **Fix:** Removed `pygame.SCALED` in `game/main.py` and replaced it with native-resolution `pygame.RESIZABLE` rendering plus `pygame.VIDEORESIZE` / `set_window_size(w, h)` / screen-level `on_resize(w, h)` layout propagation so every surface renders crisp 1:1 native pixels.

2. **Microscopic Font Sizes (`10 px` and `11 px`)**
   - 49 occurrences of `get_font(10)` and `get_font(11)` were scattered across `dashboard.py`, `interventions_ui.py`, `intelligence_centre.py`, `what_if_screen.py`, `storm_screen.py`, `results_screen.py`, `campaign_screen.py`, `isometric_city_map.py`, and `city_map.py`.
   - **Fix:** Eliminated sub-12 px UI fonts across primary game screens and enforced a clear readable hierarchy:
     - Screen & Section Headers: `14–22 px` bold (`19 px` nav title, `14 px` panel headers, `22 px` report header)
     - KPI Values: `16–30 px` bold
     - Body, Inspectors, Advice & Status Badges: `12–14 px`

3. **Low-Contrast Dark-Navy Secondary Typography**
   - `Colors.TEXT_SECONDARY` `(148, 163, 184)` and `Colors.TEXT_MUTED` `(100, 116, 139)` in `game/settings.py` appeared dim over dark navy panels `(20, 31, 56)`.
   - **Fix:** Boosted contrast to `TEXT_SECONDARY = (182, 196, 214)` and `TEXT_MUTED = (146, 162, 184)`.

4. **Asymmetric / Non-Rectangular Isometric Fitting**
   - `IsometricCityMapView.base_tile_w` previously used `(vw - 12) / 15.0` without clamping vertically against viewport height `vh`. On wide full-screen map viewports (`vw > vh`), vertical diamond height (`15 * tile_h = 7.5 * tile_w`) overflowed vertically.
   - **Fix:** Updated `_compute_base_tile_w(vw, vh)` to `max(12.0, min((vw - 16) / 15.0, (vh - 44) / 7.5))`, fitting the full 15×15 isometric city inside both square docked panels and wide full-screen viewports.

---

## 3. Full Map Mode Implementation

- **New Module:** [`game/full_map_mode.py`](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/full_map_mode.py) (`FullMapController`).
- **Entry Points (`Full Map` clickable button on map viewports):**
  - City Preparation (`CityPreparationScreen.map_view.btn_expand`)
  - AI Intelligence Centre (`IntelligenceCentreScreen.map_view.btn_expand`)
  - What-If Comparison — both `Original City` (`before_map.btn_expand`) and `Prepared City` (`after_map.btn_expand`) independently
  - Storm Simulation (`StormSimulationScreen.map_view.btn_expand`)
- **Floating Toolbar Controls (`y = 66..104`):**
  - Zoom Out (`-`), Zoom Percentage badge (`100%`–`320%`), Zoom In (`+`), `Fit City`, `Labels`, `Grid`, `Traffic`, `Ambient`, `Weather`, and `Exit Full Map [Esc]`.
  - Compact status strip displaying active view label, rainfall (`mm`), active prediction engine label, and remaining budget (`₹L`).
- **Preserved Interaction & Clean Exit:**
  - Keeps `TopNavBar` reachable at top (`y = 0..62`), auto-exits Full Map if user switches screens via nav tabs.
  - Preserves mouse-wheel/trackpad cursor-centered zoom, drag-to-pan, keyboard `+`/`-`/`0`/arrow navigation, accurate inverse isometric coordinate tile clicking, compact floating Tile Inspector overlay when a tile is selected, and City Preparation intervention placement highlights & confirmation modal.
  - Exiting via `Esc` or `Exit Full Map` restores the source screen's exact docked `bounds`, `zoom`, `pan_x`, `pan_y`, and overlay toggles while preserving `selected_tile` and never mutating `CityState` or simulation results.

---

## 4. Docked Layout Rebalancing & Living Side-Map Polish

- Enlarged docked map viewports across `CityPreparationScreen`, `IntelligenceCentreScreen`, `WhatIfComparisonScreen`, and `StormSimulationScreen`, scaling responsively when resized (`1280×760` -> `1440×900` -> `1470×956`).
- Hid living-city overlay pills (`Traffic`, `Ambient`, `Weather`) on narrow/side-by-side comparison maps (`vw < 400` and What-If `before_map` / `after_map`) to prevent overlap with the district legend strip.
- Preserved full compatibility with `FLOODLINE_MAP_RENDERER=orthographic` via matching `set_bounds`, `btn_expand`, `toggle_district_labels`, and `set_controls_visible` APIs on `CityMapView`.

---

## 5. Visual Verification Artifacts

Captured 7 native `1440 × 900` screenshots in `artifacts/phase_4_9/`:
1. `01_improved_city_prep.png` — Enlarged docked City Prep view with crisp cards and ledger
2. `02_improved_ai_intelligence.png` — Enlarged docked AI Intelligence view with legible risk metrics & advisor
3. `03_full_map_normal.png` — Full-screen 100% Fit Navapur isometric city
4. `04_full_map_200_zoom.png` — Full-screen 200% zoom over Central District canal & buildings
5. `05_full_map_selected_inspector.png` — Selected building with compact floating Tile Inspector overlay
6. `06_full_map_450mm_flooded.png` — Full-screen 450 mm flooded city during storm simulation (`0.81 m` peak depth)
7. `07_what_if_comparison.png` — Original vs Prepared side-by-side comparison in What-If

---

## 6. Automated Verification Results

Run after all final code & layout edits (`pytest` & `FLOODLINE_MAP_RENDERER=orthographic` results logged verbatim in session summary).
