# FLOODLINE AI — City Map Visual Transformation Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` untouched).  
**Preservation Status:** `15×15` Navapur geography, district boundaries (`NORTH`, `CENTRAL`, `SOUTH`), tile classifications, population/households, elevation, intervention mechanics, `simulation/flood_engine.py`, CNN V2.1/V2.2 checkpoints, `ai/predictor_router.py`, and save/load schema remain 100% untouched.

---

## 1. Visual Transformation Architecture (`game/city_map.py`)

Replaced abstract flat rectangles/icons with a cohesive **90-degree overhead orthographic city renderer** rendered via a `2×` supersampled (`72 px/tile`, smoothscaled cleanly to `tile_size = 36, 34, 17`) cached base surface (`_ensure_cached_city_surface`):

- **Continuous Terrain & District Identity:** District ground biomes vary naturally across `NORTH` (warm upland stone/turf), `CENTRAL` (dense civic concrete-slate), and `SOUTH` (coastal basin turf) without checkerboard edges.
- **Road Network, Crosswalks, Bridges & Raised Viaducts:**
  - Connected `N/S/E/W` road corridors render continuous dark charcoal asphalt carriageways bordered by raised concrete sidewalks, curbs, white crosswalk stripes at `3+`-way junctions, and dashed centerlines.
  - Water-channel road crossings (`(3, 6)`, `(6, 7)`, `(11, 8)`, `(10, 9)`) render overhead concrete bridges with shadows, abutments, and guardrails spanning the canal.
  - Raised roads (`road_raised=True`) display an elevated causeway shadow, concrete deck, and cyan flood-resilient parapet edges.
- **Urban Residential & Commercial Blocks (`residential` tile type preserved):**
  - **`NORTH` & `SOUTH`:** Compound walls, gardens, courtyard walks, drop shadows, and clustered pitched/ridged roofs (terracotta, sandstone ochre, slate blue, brick clay, coastal teal).
  - **`CENTRAL` Civic & Transit Spine:** Larger multi-wing commercial/civic flat rooftops with mechanical penthouses, HVAC units, skylights, and adjacent parking bays aligned to the urban road grid.
  - **Evacuated / Relocated Buildings (`residents_relocated=True`):** Muted desaturated slate roofs with a subtle emerald evacuation badge in the upper-right compound corner.
- **Parks, Retention Ponds, Empty Parcels & Subtle Drainage:**
  - **Parks (`park`):** Landscaped lawns, gravel curved walking paths, plazas, and multi-layered drop-shadowed tree canopies.
  - **Retention Ponds (`has_retention_pond=True`):** Riprap stone rims, vegetated bio-swale rings, excavated stepped retention pools, and spillway notches integrated into `park` or `empty` parcels.
  - **Empty Plots (`empty`):** Graded compacted earthen parcels with property fence borders, survey corner stakes, gravel/material accents, and scrub tufts.
  - **Drainage (`drainage`):** Integrated inline curb steel storm grates along through-streets (`(0, 2)`, `(9, 1)`, `(9, 5)`) and compact paved catch-basin vaults with amber silt indicators (`drain_clogged=True`) vs clean cyan-steel grates.
- **Central Water Channel & Physical Flood Visualization:**
  - Continuous riparian riverbanks, concrete revetment walls, shallow turquoise shoals, deep central canal, and animated downstream shimmer glints (`water_matrix` never mutates `tile_type`).
  - During storm playback (`StormSimulationScreen`), simulator depths (`0.12m+` slight, `0.45m+` moderate, `0.90m+` deep) pool realistically over roads, intersections, parks, and around building rooflines (with shallow foam shorelines and canal-bank spillover highlights where canal cells border flooded basin tiles).
- **Subtle Optional Grid Toggle (`[G]` / `Grid: On/Off` button):** Added `toggle_grid()` in `CityMapView` and a compact `Grid: On [G]` toggle pill + `[G]` keybinding in `game/dashboard.py`, defaulting `show_grid = False` on `StormSimulationScreen` for uninterrupted flood visualization while preserving pixel-exact `tile_at_pos` / `tile_rect` hitboxes everywhere.

---

## 2. Caching & Performance Behaviour

- Static urban geometry renders to a cached surface keyed strictly by `(tile_size, grid_size, tuple_of_tile_visual_flags)`, so steady frames perform a single `surface.blit(...)` for the entire city base plus lightweight animated water/selection overlays.
- Verified in [test_city_map_visual.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_city_map_visual.py) that consecutive steady frames reuse the identical cached `pygame.Surface` instance while interventions immediately rebuild only on tile change.

---

## 3. Visual Inspection Findings & Fixes

Captured and visually inspected `7` PNG screenshots across `CityPreparationScreen`, zoomed canal/parks/bridges, `After Interventions`, `StormSimulationScreen` (`450 mm`), and `WhatIfComparisonScreen` (`v2_2_navapur`):

1. **False Drain-to-Drain Bridges Caught & Fixed (`game/city_map.py`):** Initial zoomed inspection of the Central canal (`04b_canal_bridges_parks_zoom.png`) revealed `(7, 7)` (between `(7, 6)` and `(7, 8)` drainage tiles) and `(5, 8)` (bordering `(4, 8)` drainage) rendering unintended bridge decks over canal water because `_is_bridge_tile` and `_is_road_connectable(..., water)` accepted `("road", "drainage")`. Narrowed bridge neighbor checks strictly to `== "road"`, cleanly restoring continuous canal water while keeping true road bridges intact.
2. **Pre- vs Post-Storm Ordering in QA Capture:** Running `WhatIfComparisonScreen` after `StormSimulationScreen` retains storm `water_depth_m > 0` on `CityState` until a mission resets or storm view clears (`ai/predictor_router.py` untouched per Phase 3.9 boundaries). Re-capturing `WhatIfComparisonScreen` prior to `StormSimulationScreen` confirmed live `Navapur CNN V2.2 (ONNX_V2_2)` + `Sim Ref` rendering side-by-side cleanly on the redesigned dual `17px` miniature city maps.

---

## 4. Modified Files & Regression Results

- **Modified:**
  - [city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py) (90° orthographic top-down city renderer, 2× cached base, canal banks, road network/bridges, district blocks, parks/ponds/drains, physical flood overlay + canal spillover rim, `[G]` grid overlay)
  - [dashboard.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/dashboard.py) (`Grid: On [G]` toggle button and `K_g` shortcut)
  - [storm_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/storm_screen.py) (`map_view.show_grid = False` during storm playback)
- **Created:**
  - [test_city_map_visual.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_city_map_visual.py)
  - [CITY_MAP_VISUAL_REDESIGN_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/CITY_MAP_VISUAL_REDESIGN_REPORT.md)
- **Post-Edit Test Results:**
  - `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest tests/test_city_map_visual.py -v`: **`3 passed`**
  - Full regression suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`): **`116 passed, 2 skipped`** (executed after final edit; 2 existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible).
