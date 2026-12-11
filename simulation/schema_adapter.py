"""Deterministic schema adapter translating Main CityState to Reference grid format.

This module bridges `/Users/pushkarbhuyar/Documents/floodline-ai` (`CityState` / `TileState`)
with the Reference project's grid contract (`run_flood_simulation` and `encode_city_v2_1`),
without mutating the source `CityState` or changing simulator/AI behavior in this phase.
"""

from __future__ import annotations

import math
from typing import Any, Optional

GRID_SIZE = 15
MIN_ELEVATION_M = 0.0
MAX_ELEVATION_M = 10.0

# Mapping from Main tile_type identifiers to Reference tile_type identifiers.
MAIN_TO_REFERENCE_TILE_TYPE: dict[str, str] = {
    "residential": "house",
    "drainage": "drain",
    "water": "lake",
    "road": "road",
    "park": "park",
    "empty": "empty",
}

# Surface permeability baseline per Main tile_type, matching Reference game/city_map.py.
SURFACE_PERMEABILITY_BY_TILE_TYPE: dict[str, float] = {
    "water": 0.90,
    "park": 0.90,
    "empty": 0.50,
    "drainage": 0.40,
    "residential": 0.35,
    "road": 0.05,
}

# Retention pond permeability increase, matching Reference game/tile.py (+0.4, max 1.0).
RETENTION_POND_PERMEABILITY_BOOST = 0.40

# Midpoint of Reference clogged drain blockage distribution ([0.2, 0.7] / [0.15, 0.75]).
CLOGGED_DRAIN_BLOCKAGE = 0.45
CLEAN_TILE_BLOCKAGE = 0.0

DEFAULT_DISTRICT_IDS = frozenset({"NORTH", "CENTRAL", "SOUTH"})
MANDATORY_TILE_FIELDS = (
    "row",
    "col",
    "district_id",
    "tile_type",
    "elevation_m",
    "drainage_capacity",
)


class SchemaValidationError(ValueError):
    """Raised when a CityState or tile violates strict schema or physical bounds."""


def _read_field(tile: Any, name: str, default: Any = None) -> Any:
    if isinstance(tile, dict):
        return tile.get(name, default)
    return getattr(tile, name, default)


def _has_field(tile: Any, name: str) -> bool:
    if isinstance(tile, dict):
        return name in tile
    return hasattr(tile, name)


def _require_int_in_range(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"Field '{name}' must be an int, got {type(value).__name__}")
    if value < low or value > high:
        raise SchemaValidationError(f"Field '{name}' ({value}) out of range [{low}, {high}]")
    return value


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"Field '{name}' must be an int, got {type(value).__name__}")
    if value < 0:
        raise SchemaValidationError(f"Field '{name}' cannot be negative (got {value})")
    return value


def _require_finite_float_in_range(
    value: Any,
    name: str,
    low: float,
    high: float,
) -> float:
    if isinstance(value, bool):
        raise SchemaValidationError(f"Field '{name}' must be numeric, got bool")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise SchemaValidationError(f"Field '{name}' must be numeric, got {value!r}") from None
    if not math.isfinite(num):
        raise SchemaValidationError(f"Field '{name}' must be finite, got {value!r}")
    if num < low or num > high:
        raise SchemaValidationError(
            f"Field '{name}' ({num}) out of valid range [{low}, {high}]; do not silently clip"
        )
    return num


def _extract_grid_and_districts(city_state: Any) -> tuple[Any, set[str]]:
    """Extract raw grid rows and valid district IDs without mutating `city_state`."""
    if isinstance(city_state, dict):
        if "grid_size" in city_state:
            grid_size = city_state["grid_size"]
            _require_int_in_range(grid_size, "grid_size", GRID_SIZE, GRID_SIZE)
        if "grid" not in city_state:
            raise SchemaValidationError("city_state dictionary missing required 'grid' key")
        raw_grid = city_state["grid"]
        raw_districts = city_state.get("districts")
    elif hasattr(city_state, "grid"):
        grid_size = getattr(city_state, "grid_size", None)
        _require_int_in_range(grid_size, "grid_size", GRID_SIZE, GRID_SIZE)
        raw_grid = getattr(city_state, "grid")
        raw_districts = getattr(city_state, "districts", None)
    else:
        raise SchemaValidationError(
            f"Expected CityState or city_state dict, got {type(city_state).__name__}"
        )

    valid_districts: set[str] = set(DEFAULT_DISTRICT_IDS)
    if isinstance(raw_districts, (list, tuple)) and raw_districts:
        parsed: set[str] = set()
        for entry in raw_districts:
            did = entry.get("id") if isinstance(entry, dict) else getattr(entry, "id", None)
            if isinstance(did, str) and did.strip():
                parsed.add(did.strip())
        if parsed:
            valid_districts = parsed

    if not isinstance(raw_grid, (list, tuple)) or len(raw_grid) != GRID_SIZE:
        actual = len(raw_grid) if isinstance(raw_grid, (list, tuple)) else type(raw_grid).__name__
        raise SchemaValidationError(
            f"Grid must contain {GRID_SIZE} rows, got {actual}"
        )
    for r_idx, row in enumerate(raw_grid):
        if not isinstance(row, (list, tuple)) or len(row) != GRID_SIZE:
            actual_c = len(row) if isinstance(row, (list, tuple)) else type(row).__name__
            raise SchemaValidationError(
                f"Grid row {r_idx} must contain {GRID_SIZE} tiles, got {actual_c}"
            )

    return raw_grid, valid_districts


def _infer_reference_intervention(
    *,
    tile_type: str,
    drain_clogged: bool,
    has_retention_pond: bool,
    road_raised: bool,
    residents_relocated: bool,
    interventions_applied: list[str],
) -> Optional[str]:
    """Map Main tile flags cleanly to a Reference intervention identifier without double-effects."""
    if has_retention_pond:
        return "retention_pond"
    if road_raised:
        return "raise_road"
    if residents_relocated:
        return "relocate_residents"
    if tile_type == "drainage" and not drain_clogged:
        if any("clean" in str(item).lower() for item in interventions_applied):
            return "clean_drain"
    return None


def _adapt_tile(
    tile: Any,
    expected_row: int,
    expected_col: int,
    valid_districts: set[str],
    seen_coords: set[tuple[int, int]],
) -> dict[str, Any]:
    """Validate and translate one Main TileState/dict into a Reference tile dictionary."""
    if not isinstance(tile, dict) and not hasattr(tile, "tile_type"):
        raise SchemaValidationError(
            f"Tile at ({expected_row}, {expected_col}) must be a TileState or dict"
        )

    missing = [field for field in MANDATORY_TILE_FIELDS if not _has_field(tile, field)]
    if missing:
        raise SchemaValidationError(
            f"Tile at ({expected_row}, {expected_col}) missing mandatory fields: {missing}"
        )

    row = _require_int_in_range(_read_field(tile, "row"), "row", 0, GRID_SIZE - 1)
    col = _require_int_in_range(_read_field(tile, "col"), "col", 0, GRID_SIZE - 1)
    coord = (row, col)
    if coord in seen_coords:
        raise SchemaValidationError(f"Duplicate tile coordinate detected: ({row}, {col})")
    seen_coords.add(coord)
    if coord != (expected_row, expected_col):
        raise SchemaValidationError(
            f"Tile coordinate mismatch at grid[{expected_row}][{expected_col}]: got ({row}, {col})"
        )

    district_raw = _read_field(tile, "district_id")
    if not isinstance(district_raw, str) or not district_raw.strip():
        raise SchemaValidationError(
            f"Tile ({row}, {col}) missing valid district_id: {district_raw!r}"
        )
    district_id = district_raw.strip()
    if district_id not in valid_districts:
        raise SchemaValidationError(
            f"Tile ({row}, {col}) has unknown district_id '{district_id}'; expected one of {sorted(valid_districts)}"
        )

    tile_type_raw = _read_field(tile, "tile_type")
    if not isinstance(tile_type_raw, str) or tile_type_raw not in MAIN_TO_REFERENCE_TILE_TYPE:
        raise SchemaValidationError(
            f"Tile ({row}, {col}) has invalid tile_type {tile_type_raw!r}; "
            f"expected one of {sorted(MAIN_TO_REFERENCE_TILE_TYPE)}"
        )
    ref_tile_type = MAIN_TO_REFERENCE_TILE_TYPE[tile_type_raw]

    elevation_m = _require_finite_float_in_range(
        _read_field(tile, "elevation_m"),
        "elevation_m",
        MIN_ELEVATION_M,
        MAX_ELEVATION_M,
    )
    drainage_cap_norm = _require_finite_float_in_range(
        _read_field(tile, "drainage_capacity"),
        "drainage_capacity",
        0.0,
        1.0,
    )
    drainage_capacity_pct = round(drainage_cap_norm * 100.0, 4)

    drain_clogged = bool(_read_field(tile, "drain_clogged", False))
    road_raised = bool(_read_field(tile, "road_raised", False))
    has_retention_pond = bool(_read_field(tile, "has_retention_pond", False))
    residents_relocated = bool(_read_field(tile, "residents_relocated", False))

    raw_applied = _read_field(tile, "interventions_applied", ())
    interventions_applied = list(raw_applied) if isinstance(raw_applied, (list, tuple)) else []

    population = _require_non_negative_int(_read_field(tile, "population", 0), "population")
    households = _require_non_negative_int(_read_field(tile, "households", 0), "households")

    water_depth_m = _require_finite_float_in_range(
        _read_field(tile, "water_depth_m", 0.0),
        "water_depth_m",
        0.0,
        10.0,
    )

    if _has_field(tile, "drainage_blockage") and _read_field(tile, "drainage_blockage") is not None:
        drainage_blockage = _require_finite_float_in_range(
            _read_field(tile, "drainage_blockage"),
            "drainage_blockage",
            0.0,
            1.0,
        )
    else:
        drainage_blockage = CLOGGED_DRAIN_BLOCKAGE if drain_clogged else CLEAN_TILE_BLOCKAGE

    if _has_field(tile, "surface_permeability") and _read_field(tile, "surface_permeability") is not None:
        surface_permeability = _require_finite_float_in_range(
            _read_field(tile, "surface_permeability"),
            "surface_permeability",
            0.0,
            1.0,
        )
    else:
        base_perm = SURFACE_PERMEABILITY_BY_TILE_TYPE[tile_type_raw]
        surface_permeability = (
            min(1.0, round(base_perm + RETENTION_POND_PERMEABILITY_BOOST, 4))
            if has_retention_pond
            else base_perm
        )

    ref_intervention = _infer_reference_intervention(
        tile_type=tile_type_raw,
        drain_clogged=drain_clogged,
        has_retention_pond=has_retention_pond,
        road_raised=road_raised,
        residents_relocated=residents_relocated,
        interventions_applied=interventions_applied,
    )

    return {
        # Exact Reference Tile.to_dict() contract fields
        "x": col,
        "y": row,
        "district": district_id,
        "tile_type": ref_tile_type,
        "elevation": round(elevation_m, 4),
        "drainage_capacity": drainage_capacity_pct,
        "drainage_blockage": round(drainage_blockage, 4),
        "surface_permeability": round(surface_permeability, 4),
        "population": population,
        "water_level": round(water_depth_m, 4),
        "intervention": ref_intervention,
        # Preserved Main semantics for lossless downstream exposure & telemetry
        "row": row,
        "col": col,
        "district_id": district_id,
        "original_tile_type": tile_type_raw,
        "households": households,
        "drain_clogged": drain_clogged,
        "has_retention_pond": has_retention_pond,
        "road_raised": road_raised,
        "residents_relocated": residents_relocated,
        "interventions_applied": interventions_applied,
    }


def city_state_to_reference_grid(city_state: Any) -> list[list[dict[str, Any]]]:
    """Validate and convert Main 15x15 CityState/dict to Reference 15x15 grid format.

    - Performs strict validation without silent clipping or source mutation.
    - Converts Main 0..1 drainage capacity to Reference 0..100 scale.
    - Maps Main tile types (`residential`->`house`, `drainage`->`drain`, `water`->`lake`).
    - Derives deterministic `surface_permeability` and `drainage_blockage` values
      aligned with Reference simulator/encoder assumptions.
    - Preserves `households`, `population`, `residents_relocated`, `road_raised`,
      `has_retention_pond`, elevation, and district identity without modifying
      relocation hydrology or applying intervention bonuses twice.
    """
    raw_grid, valid_districts = _extract_grid_and_districts(city_state)
    seen_coords: set[tuple[int, int]] = set()
    ref_grid: list[list[dict[str, Any]]] = []

    for r_idx, row in enumerate(raw_grid):
        ref_row: list[dict[str, Any]] = []
        for c_idx, tile in enumerate(row):
            ref_row.append(
                _adapt_tile(
                    tile=tile,
                    expected_row=r_idx,
                    expected_col=c_idx,
                    valid_districts=valid_districts,
                    seen_coords=seen_coords,
                )
            )
        ref_grid.append(ref_row)

    return ref_grid
