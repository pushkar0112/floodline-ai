# FLOODLINE AI — Phase 4.0: Isometric 2.5D City-Builder Prototype Report

## 1. Overview & Status

Created a standalone **2.5D elevated isometric city-builder renderer** prototype for Navapur (`15×15`) inside [game/isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py) and [game/isometric_sprites.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_sprites.py), preserving the existing top-down orthographic renderer ([game/city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/city_map.py)), simulation physics, CNN weights, interventions, and save schema untouched pending visual approval.

---

## 2. Implemented Architecture

### Projection, Inverse Selection & Camera (`game/isometric_city_map.py`)
- Exact 2:1 diamond isometric projection:
  ```python
  screen_x = origin_x + (col - row) * (tile_w * 0.5)
  screen_y = origin_y + (row + col) * (tile_h * 0.5)
  ```
- Exact closed-form inverse mapping (`unproject` + `tile_at_pos`) guaranteeing every point inside the `15×15` ground diamond selects its single exact underlying `(row, col)` `TileState`, unaffected by tall tower heights.
- Smooth cursor-anchored zoom (`0.70×`–`3.20×`), click-drag / keyboard pan (`+/-`/`0`/`G`), `focus_on_tile()`, and strict viewport clipping (`surface.set_clip(self.bounds)`) so enlarged maps never obstruct surrounding UI panels (`540×540` dashboard box or full showcase viewports).

### Original Procedural 2.5D Sprite Atlas (`game/isometric_sprites.py`)
- Consistent directional lighting across all tiles: warm sunlit left (`SW`) facades, cool slate-blue shaded right (`SE`) facades, and `SE` ground drop shadows, supersampled (`156×280 px` canonical sprites) and scaled cleanly on zoom changes:
  - **North & South Residential (4 variants):** Twin pitched bungalows, 2-storey townhome villas with verandas, 3-storey neighborhood apartments with balconies & rooftop water tanks, and 3-house clusters, plus compound gateposts and trees.
  - **Central Commercial & Civic Skyline (5 variants):** 7-storey glass curtain-wall setback office towers with spires/HVACs, 5-storey civic sandstone towers, 5-storey coral balcony high-rises, podium commercial/retail plazas with parked cars, and L-shaped civic arcades.
  - **Infrastructure, Parks & Water Canal:** Continuous sidewalk + asphalt roads with crosswalks and lane lines, raised viaduct piers with cyan parapets, recessed concrete canal embankments with seamless water surface & pier-supported concrete bridges, 3D landscaped parks with lamps/fountains/trees, sunken retention ponds, drainage catch basins, and graded empty plots.

### Continuous Isometric Floodwater Projection (`ContinuousIsoWaterRenderer`)
- Projects the exact simulator `15×15` `water_matrix` via separable clamped 4-tap `Mitchell-Netravali` bicubic interpolation directly into isometric diamond ground space.
- Yards, compound plots, parking plazas, parks, and roads live on the ground plane beneath floodwater, while 3D buildings, trees, and canal bridges render in strict Painter's order (`row + col`) above floodwater with base-wall shoreline foam (`_draw_building_water_lap`), keeping roofs and upper facades proud above rising floodwaters and overflowing canal banks cleanly.
- Interpolation is strictly visual; numerical simulation outputs (`450 mm`: `56` flooded tiles, `23` flooded roads, `20` flooded homes, `~0.81 m` peak depth) are completely unchanged.

---

## 3. Showcase Screenshots & Measured Performance

Measured on headless Pygame after completing terrain/water cold rebuilds (`scale_ds=2` fast water rasterization above `560 px`):

| Showcase View | Cold Build + Draw | Cached Frame Draw | Est. Steady FPS |
|---|---:|---:|---:|
| `01_normal_navapur` (`1000×676` @ `1.0x`) | 16.92 ms | 1.17 ms | ~853 |
| `04_canal_and_bridges` (`2.1x`) | 12.28 ms | 2.25 ms | ~444 |
| `06_selected_tile` (`2.0x` + grid) | 11.40 ms | 2.35 ms | ~426 |
| `07_flooded_450mm` (`1.0x`) | 37.40 ms | 1.62 ms | ~619 |
| `08_catastrophic_600mm` (`1.0x`) | 33.34 ms | 1.60 ms | ~625 |
| `09_flooded_after_interventions` (`1.0x`) | 33.45 ms | 1.58 ms | ~633 |
| `10_embedded_viewport_540` (`540×540` @ `1.0x`) | 31.82 ms | 0.92 ms | ~1,089 |

*(Nine showcase views plus embedded `540×540` verification rendered to temporary evaluation directory and visually inspected: seamless canal water without tile seams, ground-plane district lines beneath towers, 3D building variety, floodwater surrounding buildings/ponds/viaducts cleanly. Native hardware 60 FPS check remains pending interactive desktop run once visually approved for live game wiring.)*

---

## 4. Files Created

- [game/isometric_sprites.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_sprites.py)
- [game/isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py)
- [tests/test_isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_isometric_city_map.py)
- [docs/PHASE_4_0_ISOMETRIC_CITY_RENDERER_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/PHASE_4_0_ISOMETRIC_CITY_RENDERER_REPORT.md)

Preserved untouched: `game/city_map.py`, `game/main.py`, all existing screens, `simulation/*`, `ai/*`, and `data/*`.

---

## 5. Regression Test Suite

Command:
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q
```
- **Total:** `126 passed, 2 skipped` (`tests/test_isometric_city_map.py` contributes 3 test suites verifying isometric bijection across zoom/pan, cursor drag/click/keyboard behavior, cache reuse/invalidation, continuous floodwater surface projection, strict viewport clipping, and `CityState` non-mutation).
