
"""
Deterministic, game-scale flood simulation for Intel Safe Bengaluru.

IMPORTANT:
This is a transparent prototype simulator, not a calibrated hydrological
model or a real-world Bengaluru flood forecast.

Assumptions:
- rainfall_mm is the total rainfall over the complete simulated event.
- Rainfall is distributed evenly across the requested number of steps.
- elevation is in metres.
- drainage_capacity is a game parameter in the range 0..100, not a
  measured physical discharge rate.
- surface_permeability is a game parameter in the range 0..1.
- Lake cells are treated as permanent-water sinks and excluded from
  land-flood statistics.
- Water movement is a simplified local redistribution between adjacent
  cells based on water-surface elevation.

No Pygame dependency is used.
"""

from __future__ import annotations

from typing import Any

GRID_SIZE = 15
FLOOD_THRESHOLD_M = 0.45
HOUSEHOLD_SIZE_ESTIMATE = 4


def _extract_grid(city_state: Any) -> list[list[dict]]:
    """Accept a CityMap, exported grid, or {'grid': exported_grid}."""
    if hasattr(city_state, "export_grid"):
        grid = city_state.export_grid()
    elif isinstance(city_state, dict) and "grid" in city_state:
        grid = city_state["grid"]
    else:
        grid = city_state

    if not isinstance(grid, (list, tuple)) or len(grid) != GRID_SIZE:
        raise ValueError(f"city_state must contain {GRID_SIZE} rows")

    normalized = []
    for row in grid:
        if not isinstance(row, (list, tuple)) or len(row) != GRID_SIZE:
            raise ValueError(f"each city row must contain {GRID_SIZE} tiles")

        normalized_row = []
        for tile in row:
            if not isinstance(tile, dict):
                raise TypeError("each exported tile must be a dictionary")

            required = ("tile_type", "elevation", "drainage_capacity")
            missing = [key for key in required if key not in tile]
            if missing:
                raise ValueError(f"tile is missing required fields: {missing}")

            normalized_row.append(tile)

        normalized.append(normalized_row)

    return normalized


def _number(tile: dict, key: str, default: float = 0.0) -> float:
    """Read and validate a numeric tile property."""
    value = tile.get(key, default)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"tile field {key!r} must be numeric") from None

    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"tile field {key!r} must be finite")

    return result


def _is_lake(tile: dict) -> bool:
    return tile.get("tile_type") == "lake"


def _neighbours(y: int, x: int):
    """Yield valid orthogonal neighbours (up, down, left, right)."""
    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
        if 0 <= ny < GRID_SIZE and 0 <= nx < GRID_SIZE:
            yield ny, nx


def _move_water(
    depth: list[list[float]],
    elevation: list[list[float]],
    lakes: list[list[bool]],
) -> list[list[float]]:
    """
    Move a limited amount of water from higher to lower water surfaces.

    Transfers are accumulated separately so the result does not depend
    on the order in which cells are visited.
    """
    delta = [[0.0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if lakes[y][x] or depth[y][x] <= 0.0:
                continue

            source_surface = elevation[y][x] + depth[y][x]

            candidates = []
            for ny, nx in _neighbours(y, x):
                target_surface = elevation[ny][nx] + depth[ny][nx]
                if lakes[ny][nx] or target_surface < source_surface:
                    candidates.append((target_surface, ny, nx))

            if not candidates:
                continue

            # Select the lowest adjacent water surface.
            target_surface, ny, nx = min(candidates)

            # Transfer is limited by available water and surface difference.
            surface_difference = source_surface - target_surface
            transfer = min(
                depth[y][x] * 0.15,
                surface_difference * 0.10,
            )

            if transfer <= 0.0:
                continue

            delta[y][x] -= transfer

            # Lake cells act as outlets: incoming water leaves the land grid.
            if not lakes[ny][nx]:
                delta[ny][nx] += transfer

    updated = []
    for y in range(GRID_SIZE):
        row = []
        for x in range(GRID_SIZE):
            if lakes[y][x]:
                row.append(0.0)
            else:
                row.append(max(0.0, depth[y][x] + delta[y][x]))
        updated.append(row)

    return updated


def _calculate_metrics(
    grid: list[list[dict]],
    depth: list[list[float]],
) -> tuple[dict, dict]:
    """Calculate final-grid summary and district metrics."""
    land_cells = []
    flooded_land = 0
    flooded_roads = 0
    flooded_buildings = 0
    total_population = 0
    affected_population = 0
    district_cells: dict[str, list[float]] = {}

    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            tile = grid[y][x]
            tile_type = tile["tile_type"]
            district = str(tile.get("district", "Unassigned"))
            water_depth = depth[y][x]

            if _is_lake(tile):
                continue

            land_cells.append(water_depth)
            district_cells.setdefault(district, []).append(water_depth)

            flooded = water_depth >= FLOOD_THRESHOLD_M
            if flooded:
                flooded_land += 1

                if tile_type == "road":
                    flooded_roads += 1

                if tile_type in ("house", "commercial"):
                    flooded_buildings += 1

            population = max(0, int(_number(tile, "population", 0)))
            total_population += population

            if flooded and tile_type == "house":
                affected_population += population

    land_count = len(land_cells)
    dry_land = sum(d < FLOOD_THRESHOLD_M for d in land_cells)

    district_metrics = {}
    for district, values in district_cells.items():
        district_metrics[district] = {
            "flooded_land_tiles": sum(
                value >= FLOOD_THRESHOLD_M for value in values
            ),
            "mean_depth_m": (
                sum(values) / len(values) if values else 0.0
            ),
            "maximum_depth_m": max(values, default=0.0),
        }

    households_affected = (
        affected_population + HOUSEHOLD_SIZE_ESTIMATE - 1
    ) // HOUSEHOLD_SIZE_ESTIMATE

    summary = {
        "flooded_land_tiles": flooded_land,
        "flooded_roads": flooded_roads,
        "flooded_buildings": flooded_buildings,
        "households_affected": households_affected,
        "population_affected": affected_population,
        # Proxy: residents not located on flooded residential tiles.
        # This is NOT a measured intervention-protection effect.
        "population_protected": max(
            0, total_population - affected_population
        ),
        "total_population": total_population,
        "land_tiles": land_count,
        "dry_land_tiles": dry_land,
        "resilience": (
            dry_land / land_count if land_count else 1.0
        ),
        "mean_land_depth_m": (
            sum(land_cells) / land_count if land_count else 0.0
        ),
        "maximum_land_depth_m": max(land_cells, default=0.0),
    }

    return summary, district_metrics


def run_flood_simulation(
    city_state: Any,
    rainfall_mm: float,
    steps: int = 12,
) -> dict:
    """
    Run a deterministic storm simulation.

    Args:
        city_state: CityMap, exported 15x15 grid, or {'grid': grid}.
        rainfall_mm: Total rainfall over the simulated event, in mm.
        steps: Number of simulation frames.

    Returns:
        Dictionary containing:
          frames: ordered 15x15 depth grids, in metres.
          final_depth_grid_m: final 15x15 depth grid, in metres.
          flood_threshold_m: land-flood threshold.
          summary: final-grid outcome metrics.
          district_metrics: per-district flood metrics.
    """
    try:
        rainfall = float(rainfall_mm)
    except (TypeError, ValueError):
        raise ValueError("rainfall_mm must be a number") from None

    if rainfall != rainfall or rainfall in (
        float("inf"), float("-inf")
    ):
        raise ValueError("rainfall_mm must be finite")

    if rainfall < 0:
        raise ValueError("rainfall_mm cannot be negative")

    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")

    grid = _extract_grid(city_state)

    elevation = []
    depth = []
    permeability = []
    drainage = []
    blockage = []
    lakes = []

    for y in range(GRID_SIZE):
        elev_row = []
        depth_row = []
        perm_row = []
        drain_row = []
        block_row = []
        lake_row = []

        for x in range(GRID_SIZE):
            tile = grid[y][x]
            is_water = _is_lake(tile)

            elev_row.append(_number(tile, "elevation"))
            depth_row.append(0.0 if is_water else max(
                0.0, _number(tile, "water_level", 0.0)
            ))
            perm_row.append(min(
                1.0, max(0.0, _number(tile, "surface_permeability", 0.5))
            ))
            drain_row.append(min(
                100.0, max(0.0, _number(tile, "drainage_capacity"))
            ))
            block_row.append(min(
                1.0, max(0.0, _number(tile, "drainage_blockage", 0.0))
            ))
            lake_row.append(is_water)

        elevation.append(elev_row)
        depth.append(depth_row)
        permeability.append(perm_row)
        drainage.append(drain_row)
        blockage.append(block_row)
        lakes.append(lake_row)

    rainfall_per_step_m = (rainfall / 1000.0) / steps
    frames = []

    for _ in range(steps):
        # Rainfall input, infiltration and drainage.
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if lakes[y][x]:
                    depth[y][x] = 0.0
                    continue

                rain_added = rainfall_per_step_m

                # Simplified infiltration: a fraction of this step's rain.
                infiltrated = rain_added * permeability[y][x] * 0.35

                # Game-scale drainage parameter converted to a small
                # per-step depth removal; blockage reduces its effectiveness.
                effective_drainage = (
                    drainage[y][x] / 100.0
                ) * (1.0 - blockage[y][x])
                drained = min(
                    depth[y][x] + rain_added - infiltrated,
                    effective_drainage * 0.0015,
                )

                depth[y][x] = max(
                    0.0,
                    depth[y][x] + rain_added - infiltrated - drained,
                )

        # Redistribute surface water after rainfall and drainage.
        depth = _move_water(depth, elevation, lakes)

        # Store an independent frame snapshot.
        frames.append([
            [round(value, 6) for value in row]
            for row in depth
        ])

    final_depth_grid = [
        [round(value, 6) for value in row]
        for row in depth
    ]

    summary, district_metrics = _calculate_metrics(
        grid, final_depth_grid
    )

    return {
        "frames": frames,
        "final_depth_grid_m": final_depth_grid,
        "flood_threshold_m": FLOOD_THRESHOLD_M,
        "summary": summary,
        "district_metrics": district_metrics,
    }
