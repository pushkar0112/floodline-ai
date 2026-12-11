# FLOODLINE AI — Phase 1: CityState Schema Adapter Report

## 1. Scope & Strict Rules Compliance

This phase introduces a deterministic, read-only schema adapter module ([simulation/schema_adapter.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/schema_adapter.py)) inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`MAIN`) to translate Main's `15×15` `CityState` / `TileState` structures into the grid dictionary representation expected by `/Users/pushkarbhuyar/Documents/floodline-friend-review` (`REFERENCE`).

- **No files modified** in the Reference project.
- **No modifications** to `game/main.py`, existing UI screens, `CityState` behavior, intervention costs (`data/interventions.json`), save/load format, `ai/inference.py`, or `simulation/flood_engine.py`.
- **No dependencies installed** (`openvino` remains uninstalled in this phase).
- Numerical flood solver and CNN V2.1 remain **unintegrated** until subsequent phases.

---

## 2. Inspected Data Models

### 2.1 Original Schema (Main Project — `game/game_state.py`)

#### `CityState`
| Field | Type | Range / Values | Notes |
|---|---|---|---|
| `city_name` | `str` | `"Navapur"` | City label |
| `grid_size` | `int` | `15` | Fixed `15×15` grid |
| `districts` | `list[DistrictInfo]` | `NORTH`, `CENTRAL`, `SOUTH` | Horizontal 5-row bands (`0–4`, `5–9`, `10–14`) |
| `grid` | `list[list[TileState]]` | `[row][col]`, `15×15` | Indexed by `(row, col)` |
| `initial_budget_lakhs` / `budget_lakhs` | `int` | `>= 0` (default `120`) | Units: `₹ Lakhs` |
| `rainfall_mm` | `float` | Default `145.0` | Storm forecast rainfall |

#### `TileState`
| Field | Type | Units / Valid Range | Notes |
|---|---|---|---|
| `row`, `col` | `int` | `0..14` | Grid coordinates |
| `district_id` | `str` | `"NORTH"`, `"CENTRAL"`, `"SOUTH"` | District assignment |
| `tile_type` | `str` | `"residential"`, `"road"`, `"park"`, `"drainage"`, `"empty"`, `"water"` | Six Main land/water classes |
| `elevation_m` | `float` | Metres (`[0.0, 10.0]` contract bound; baseline ~`0.2..7.0` m, `+0.9` m when road raised) | Ground elevation |
| `drainage_capacity` | `float` | Normalized `[0.0, 1.0]` | Clean drains `0.78–0.92`, pond `0.96`, clogged `0.32` |
| `drain_clogged` | `bool` | `True` / `False` | Boolean blockage indicator |
| `households` | `int` | `>= 0` | Active on `"residential"` |
| `population` | `int` | `>= 0` (`households * 4`) | Preserved even after relocation |
| `road_raised` | `bool` | `True` / `False` | `raise_road` flag |
| `has_retention_pond` | `bool` | `True` / `False` | `build_retention_pond` flag |
| `residents_relocated` | `bool` | `True` / `False` | `relocate_residents` flag |
| `interventions_applied` | `list[str]` | Intervention display names | Applied actions |
| `water_depth_m` | `float` | `>= 0.0` (dry `0.0` pre-storm) | Floodwater depth |

---

### 2.2 Reference Schema (`CityMap`, `Tile`, `encode_city_v2_1`, `run_flood_simulation`)

Inspected from `/Users/pushkarbhuyar/Documents/floodline-friend-review` (`game/city_map.py`, `game/tile.py`, `ai/encoding_v2.py`, `ai/encoding_v2_1.py`, `simulation/flood_engine.py`):

#### `CityMap` / `Tile.to_dict()` (`[y][x]`, `15×15`)
| Field | Type | Units / Valid Range | Notes |
|---|---|---|---|
| `x`, `y` | `int` | `0..14` | `x = col`, `y = row` |
| `district` | `str` | Non-empty district string | Used by simulator `district_metrics` |
| `tile_type` | `str` | `"house"`, `"commercial"`, `"road"`, `"lake"`, `"park"`, `"empty"`, `"drain"` | `"lake"` acts as zero-depth outlet sink |
| `elevation` | `float` | Metres (`[0.0, 10.0]` for `encode_city_v2_1` where divisor is `10.0`) | Must stay in `[0, 10]` to normalize into `[0, 1]` |
| `drainage_capacity` | `float` | `[0.0, 100.0]` | Divided by `100.0` in simulator and encoder |
| `drainage_blockage` | `float` | `[0.0, 1.0]` | Fraction blocked (`0.0` clear, `1.0` fully blocked) |
| `surface_permeability` | `float` | `[0.0, 1.0]` | Infiltration absorption factor (`* 0.35` in solver, ch 10 in V2.1) |
| `population` | `int` | `>= 0` | Resident count |
| `water_level` | `float` | `>= 0.0` (must be `0.0` for `encode_city_v2_1`) | Initial surface water depth |
| `intervention` | `Optional[str]` | `"clean_drain"`, `"retention_pond"`, `"raise_road"`, `"relocate_residents"`, or `None` | Encoded on V2/V2.1 channels 3–5 |

#### Reference `encode_city_v2_1` Contract
- Output shape `(11, 15, 15)`, `float32`, finite, strictly `[0.0, 1.0]` (no silent clipping).
- Channel order: `[0] elevation/10`, `[1] drainage_capacity/100`, `[2] drainage_blockage`, `[3] intervention=='retention_pond'`, `[4] intervention=='raise_road'`, `[5] reserved_zero_relocation (always 0.0)`, `[6] tile_type=='lake'`, `[7] tile_type=='house'`, `[8] tile_type=='road'`, `[9] rainfall_mm/1000`, `[10] surface_permeability`.
- Rejects `water_level != 0.0` and `rainfall_mm` outside `[0.0, 1000.0]`.

#### Reference `run_flood_simulation` Contract
- Accepts `CityMap`, raw 15×15 `grid`, or `{"grid": grid}`.
- Reads `"tile_type"`, `"elevation"`, `"drainage_capacity"` (`0..100`), `"drainage_blockage"`, `"surface_permeability"`, `"water_level"`, `"district"`, and `"population"`.
- Ignores extra metadata keys cleanly.

---

## 3. Field-by-Field Mapping & Unit Conversions

Implemented by `city_state_to_reference_grid(city_state)` in [simulation/schema_adapter.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/simulation/schema_adapter.py):

| Main Field (`TileState`) | Adapted Reference Field | Transformation / Unit Conversion | Preserved Extras |
|---|---|---|---|
| `row`, `col` | `y`, `x` | `x = col`, `y = row` (int `0..14`) | `row`, `col` |
| `district_id` | `district` | Preserved directly (`"NORTH"`, `"CENTRAL"`, `"SOUTH"`) | `district_id` |
| `tile_type` | `tile_type` | `residential -> house`, `drainage -> drain`, `water -> lake`, `road -> road`, `park -> park`, `empty -> empty` | `original_tile_type` |
| `elevation_m` | `elevation` | Direct copy in metres (`[0.0, 10.0]`, no double road-raise addition) | — |
| `drainage_capacity` | `drainage_capacity` | Unit conversion: `drainage_capacity * 100.0` (`[0.0, 1.0]` -> `[0.0, 100.0]`) | — |
| `drain_clogged` | `drainage_blockage` | `0.45` if `drain_clogged` else `0.0` (unless explicit valid `drainage_blockage` given) | `drain_clogged` |
| *(absent in Main)* | `surface_permeability` | Base value from `tile_type` + `0.4` pond boost capped at `1.0` (unless explicit valid `surface_permeability` given) | — |
| `water_depth_m` | `water_level` | Direct copy (`>= 0.0` m; dry city maps to `0.0`) | — |
| `population` | `population` | Preserved intact (no `// 4` mutation on relocation) | — |
| `households` | — | Preserved alongside Reference fields | `households` |
| Intervention flags & `interventions_applied` | `intervention` | Priority: `retention_pond` > `raise_road` > `relocate_residents` > `clean_drain` > `None` | `has_retention_pond`, `road_raised`, `residents_relocated`, `interventions_applied` |

---

## 4. Physical Property & Intervention Assumptions

1. **Surface Permeability Mapping (Non-Arbitrary Reference Values):**
   Derived verbatim from Reference `game/city_map.py` (lines 105–116) and `game/tile.py` (line 81):
   - `"water"` (`"lake"`): `0.90`
   - `"park"` (`"park"`): `0.90`
   - `"empty"` (`"empty"`): `0.50`
   - `"drainage"` (`"drain"`): `0.40`
   - `"residential"` (`"house"`): `0.35`
   - `"road"` (`"road"`): `0.05`
   - With `has_retention_pond=True`: `min(1.0, base + 0.40)` (`0.90` on empty plots, `1.0` on parks).
   - If an explicit `surface_permeability` already exists on an input tile dict, it is validated in `[0.0, 1.0]` and used directly so the `+0.4` boost is never applied twice.

2. **Drainage Blockage Mapping:**
   - Main encodes blockage as boolean `drain_clogged`.
   - Reference `game/city_map.py` samples clogged drains uniformly in `[0.2, 0.7]` (midpoint `0.45`) and `game/topology_v2.py` in `[0.15, 0.75]` (midpoint `0.45`).
   - Therefore: `drain_clogged=True -> 0.45`, and `drain_clogged=False -> 0.0` (matching Reference `Tile.apply_intervention("clean_drain")`, which sets `drainage_blockage = 0.0`).
   - Explicit `drainage_blockage` values (when provided in dicts) are validated in `[0.0, 1.0]` without overriding.

3. **No Double-Application of Interventions:**
   - Main's `apply_tile_intervention()` already mutates `elevation_m` (`+0.9 m` on `raise_road`), `drainage_capacity` (`0.92` / `0.96` / `+0.15`), and `drain_clogged` (`False` on `clean_drains`).
   - The adapter strictly translates these post-intervention attributes to Reference units without re-adding `+20`, `+15`, `+10` capacity or `+0.5 m` elevation.

4. **Relocation & Road Raising Semantics:**
   - Main represents relocation via `residents_relocated: bool` while leaving `population` and `households` intact; hydrological attributes (`elevation`, `drainage_capacity`, `drainage_blockage`, `surface_permeability`, `water_level`) remain strictly identical before and after `relocate_residents`.
   - Verified with Reference `encode_city_v2_1`: channel 5 (`reserved_zero_relocation`) evaluates to `0.0`, producing bit-for-bit identical input tensors before and after `relocate_residents`.
   - Main's `+0.9 m` road raise is preserved verbatim in `elevation`.

5. **Strict Validation (Zero Silent Clipping & Zero Source Mutation):**
   - Rejects with `SchemaValidationError` (`ValueError` subclass): non-15×15 dimensions, invalid `grid_size`, missing mandatory fields (`row`, `col`, `district_id`, `tile_type`, `elevation_m`, `drainage_capacity`), out-of-range/non-int/mismatched/duplicate coordinates, `bool` masquerading as numbers, `NaN`/`Inf`, `elevation_m` outside `[0.0, 10.0]`, `drainage_capacity` outside `[0.0, 1.0]`, `surface_permeability`/`drainage_blockage` outside `[0.0, 1.0]`, negative `population`/`households`/`water_depth_m`, invalid `tile_type`, and missing or unknown `district_id`.
   - Source `CityState` and `TileState` objects remain completely unmutated.

---

## 5. Remaining Incompatibilities (Deferred to Subsequent Phases)

1. **Simulator & Summary Metrics:** Main's `simulation/flood_engine.py` still runs `DEMO_PLACEHOLDER`; Reference `run_flood_simulation` returns `flooded_land_tiles`, `population_affected`, `resilience` (`0..1`), and top-level `district_metrics`, without Main's `is_demo`, `source`, `households_affected`, `infrastructure_damage_lakhs`, or `0–100` `resilience_score`. Also `ResultsScreen._refresh_baseline_summary` still uses `steps=2` vs Storm `steps=12`.
2. **Population Exposure Divergence:** Reference `Tile` mutates `population // 4` and its `FloodPredictorV2_1` summarizes `affected_population` regardless of Main's `residents_relocated` boolean flag. Phase 2/3 integration must compute exposure metrics using Main's `residents_relocated` check.
3. **Terrain / Topology Domain Shift for CNN V2.1:** Navapur has higher North base elevation (`6.2 m`) than Reference training layouts (`~1.6–4.55 m`), `+0.9 m` road raising vs `+0.5 m`, retention ponds allowed on `"park"` tiles, and a north-to-south central `"water"` channel (`cols 6–9`) rather than corner lakes. Navapur MAE/F1 against the numerical solver must be benchmarked before selecting V2.1 as default inference mode.
4. **Rainfall Normalization Range:** Main's 10ch `ai/inference.py` clips rainfall at `/ 300.0`; Reference V2.1 uses `/ 1000.0` over `[0, 1000] mm`.
5. **Runtime Package:** `openvino` is not installed in Main's `.venv` yet.

---

## 6. Verification Tests & Results

### New Test Suite — [tests/test_schema_adapter.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_schema_adapter.py)
Covers 26 test cases verifying:
- All 6 Main-to-Reference tile types (`residential->house`, `drainage->drain`, `water->lake`, `road`, `park`, `empty`).
- Full 15×15 coordinate mapping (`x=col`, `y=row`, unique coordinates) and district preservation (`NORTH`, `CENTRAL`, `SOUTH`).
- Drainage conversion (`0..1 -> 0..100`) and permeability/blockage mapping.
- All 4 interventions (`clean_drains`, `build_retention_pond` on both `empty` and `park`, `raise_road` preserving `+0.9 m`, `relocate_residents` preserving population/households and zero hydrological change).
- Deterministic conversion and source immutability.
- 21 parameterized strict validation failure modes (no silent clipping).
- Direct compatibility with Reference `encode_city_v2_1` producing finite `(11, 15, 15)` `float32` tensors in `[0, 1]` with channel `5 == 0.0` and exact relocation invariance.

### Executed Test Runs
1. **Schema adapter suite (including Reference V2.1 encoder verification):**
   `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest tests/test_schema_adapter.py -v` -> **`26 passed in 0.09s`**
2. **Full Main regression test suite:**
   `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q` -> **`72 passed, 8 warnings in 4.62s`** (46 existing regression tests + 26 new schema adapter tests, 0 failures, 0 skipped).
