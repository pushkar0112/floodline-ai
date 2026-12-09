"""Diversified game-scale city and terrain generation for the expanded surrogate.

This module creates *new* synthetic cities and terrain. It does not modify the
validated V1 city generator (`game/city_map.py`), the V1 simulator
(`simulation/flood_engine.py`) or any deployed artefact.

Intervention semantics are reused directly from `game.tile.Tile.apply_intervention`,
so a "raise road" in the expanded dataset mutates elevation/capacity exactly as it
does in the shipped game.

The result is a **diversified game-simulator surrogate**: labels are still produced
by the unchanged V1 numerical simulator, but the inputs now vary over terrain
families, city layouts, drainage properties, water bodies, rainfall, antecedent
depth and multi-action intervention sets.

Scale note: elevations are game-scale metres (0.4-9.4 m), not a real vertical
datum. They are chosen so the documented `elevation / 10` normalisation stays in
[0, 1] after the maximum `raise_road` increment (+0.5 m).
"""
from __future__ import annotations

import random

import numpy as np

from game import settings
from game.tile import Tile

GRID = 15
ELEV_MIN = 0.4
ELEV_MAX = 9.4

# ---------------------------------------------------------------------------
# Terrain families: elevation mean, gradients, ridges, bowls, depressions
# ---------------------------------------------------------------------------
TERRAIN_FAMILIES: list[dict] = [
    dict(name="flat_lowland", base=1.9, gx=0.02, gy=-0.02, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.08, depressions=2, depth=0.35, terrace=0.0),
    dict(name="gentle_south_slope", base=4.2, gx=0.0, gy=0.22, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.10, depressions=1, depth=0.30, terrace=0.0),
    dict(name="steep_west_slope", base=4.8, gx=0.30, gy=0.04, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.09, depressions=1, depth=0.25, terrace=0.0),
    dict(name="central_bowl", base=4.0, gx=0.0, gy=0.0, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.55, noise=0.07, depressions=3, depth=0.45, terrace=0.0),
    dict(name="central_ridge", base=3.2, gx=0.0, gy=0.0, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=-0.55, noise=0.08, depressions=0, depth=0.0, terrace=0.0),
    dict(name="ridged_north", base=3.6, gx=0.05, gy=0.0, ridge=0.75, period=0.42,
         ridge_dir=1.5708, bowl=0.0, noise=0.12, depressions=1, depth=0.30, terrace=0.0),
    dict(name="ridged_east", base=3.4, gx=0.0, gy=0.06, ridge=0.65, period=0.38,
         ridge_dir=0.0, bowl=0.0, noise=0.11, depressions=2, depth=0.35, terrace=0.0),
    dict(name="basin_many_hollows", base=2.4, gx=0.03, gy=0.03, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.30, noise=0.10, depressions=6, depth=0.55, terrace=0.0),
    dict(name="high_plateau", base=6.4, gx=-0.05, gy=0.05, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.06, depressions=1, depth=0.30, terrace=0.0),
    dict(name="terraced_hillside", base=4.4, gx=0.16, gy=0.10, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.05, depressions=1, depth=0.25, terrace=0.5),
    dict(name="two_slope_valley", base=4.6, gx=0.0, gy=0.0, ridge=0.0, period=0.0,
         ridge_dir=0.0, bowl=0.0, noise=0.08, depressions=2, depth=0.40, terrace=0.0),
    dict(name="rough_mixed", base=3.8, gx=0.12, gy=-0.09, ridge=0.45, period=0.55,
         ridge_dir=0.7854, bowl=0.15, noise=0.22, depressions=4, depth=0.50, terrace=0.0),
]

# Family 10 is special-cased into a symmetric valley in elevation_field().
TWO_SLOPE_VALLEY = 10


def _build_city_families(count: int = 60, seed: int = 90210) -> list[dict]:
    """Deterministic catalogue of 60 city-layout families."""
    rng = random.Random(seed)
    families = []
    for index in range(count):
        residential = rng.uniform(0.22, 0.52)
        commercial = rng.uniform(0.10, 0.34)
        if residential + commercial > 0.82:
            commercial = 0.82 - residential
        families.append(
            dict(
                id=index,
                road_x=rng.choice([3, 4, 5, 6]),
                road_y=rng.choice([3, 4, 5, 6]),
                offset_x=rng.randint(0, 2),
                offset_y=rng.randint(0, 2),
                secondary=bool(rng.random() < 0.7),
                ring=bool(rng.random() < 0.25),
                orientation=rng.choice(["x", "y"]),
                residential_frac=residential,
                commercial_frac=commercial,
                lake_count=rng.randint(1, 3),
                lake_size=rng.randint(3, 11),
                park_frac=rng.uniform(0.03, 0.16),
                empty_frac=rng.uniform(0.03, 0.16),
                drain_frac=rng.uniform(0.01, 0.07),
                pop_scale=rng.uniform(0.6, 1.6),
                cap_scale=rng.uniform(0.5, 1.5),
                block_scale=rng.uniform(0.6, 1.4),
                perm_scale=rng.uniform(0.6, 1.4),
                low_lake_bias=bool(rng.random() < 0.6),
            )
        )
    return families


CITY_FAMILIES: list[dict] = _build_city_families()


def elevation_field(terrain_id: int, rng: np.random.Generator) -> np.ndarray:
    """Build a 15x15 elevation field (metres) for one scenario."""
    params = TERRAIN_FAMILIES[terrain_id]
    yy, xx = np.mgrid[0:GRID, 0:GRID]

    z = params["base"] + params["gx"] * xx + params["gy"] * yy

    if params["ridge"]:
        axis = xx * np.cos(params["ridge_dir"]) + yy * np.sin(params["ridge_dir"])
        z = z + params["ridge"] * np.sin(axis * params["period"])

    if params["bowl"]:
        radius = np.hypot(xx - 7.0, yy - 7.0) / 7.0
        z = z + params["bowl"] * (radius ** 2)

    if terrain_id == TWO_SLOPE_VALLEY:
        z = z + 0.22 * np.abs(xx - 7.0)

    if params["noise"]:
        z = z + rng.normal(0.0, params["noise"], z.shape)

    for _ in range(params["depressions"]):
        cy = int(rng.integers(1, GRID - 1))
        cx = int(rng.integers(1, GRID - 1))
        radius = float(rng.integers(1, 3))
        distance = np.hypot(xx - cx, yy - cy)
        z = z - params["depth"] * np.exp(-(distance ** 2) / (2.0 * radius ** 2))

    if params["terrace"]:
        z = np.round(z / params["terrace"]) * params["terrace"]

    return np.clip(z, ELEV_MIN, ELEV_MAX)


def _district_grid(city: dict) -> np.ndarray:
    """Assign a district index (0 residential, 1 commercial, 2 lake-green)."""
    districts = np.full((GRID, GRID), 2, dtype=np.int8)
    res = city["residential_frac"]
    com = city["commercial_frac"]
    for row in range(GRID):
        for col in range(GRID):
            fraction = (col if city["orientation"] == "x" else row) / (GRID - 1)
            if fraction < res:
                districts[row, col] = 0
            elif fraction < res + com:
                districts[row, col] = 1
    return districts


def _road_mask(city: dict) -> np.ndarray:
    roads = np.zeros((GRID, GRID), dtype=bool)
    for row in range(GRID):
        for col in range(GRID):
            if (col - city["offset_x"]) % city["road_x"] == 0:
                roads[row, col] = True
            if (row - city["offset_y"]) % city["road_y"] == 0:
                roads[row, col] = True
    if city["secondary"]:
        half_x = max(1, city["road_x"] // 2)
        half_y = max(1, city["road_y"] // 2)
        for row in range(GRID):
            for col in range(GRID):
                if (col - city["offset_x"] - half_x) % (city["road_x"] * 2) == 0:
                    roads[row, col] = True
                if (row - city["offset_y"] - half_y) % (city["road_y"] * 2) == 0:
                    roads[row, col] = True
    if city["ring"]:
        low, high = 3, GRID - 4
        roads[low, low:high + 1] = True
        roads[high, low:high + 1] = True
        roads[low:high + 1, low] = True
        roads[low:high + 1, high] = True
    return roads


def _place_water(roads: np.ndarray, districts: np.ndarray, city: dict,
                 elevation: np.ndarray, rng: random.Random) -> np.ndarray:
    """Grow contiguous water bodies, biased towards low lake-green cells."""
    water = np.zeros((GRID, GRID), dtype=bool)
    candidates = []
    for row in range(GRID):
        for col in range(GRID):
            if roads[row, col]:
                continue
            score = elevation[row, col]
            if city["low_lake_bias"] and districts[row, col] != 2:
                score += 1.5
            candidates.append((score + rng.uniform(0.0, 0.6), row, col))
    candidates.sort()

    for _ in range(city["lake_count"]):
        if not candidates:
            break
        _, seed_row, seed_col = candidates.pop(0)
        if water[seed_row, seed_col] or roads[seed_row, seed_col]:
            continue
        target = city["lake_size"]
        water[seed_row, seed_col] = True
        frontier = [(seed_row, seed_col)]
        placed = 1
        while frontier and placed < target:
            row, col = frontier.pop(0)
            neighbours = [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)]
            rng.shuffle(neighbours)
            for nrow, ncol in neighbours:
                if placed >= target:
                    break
                if not (0 <= nrow < GRID and 0 <= ncol < GRID):
                    continue
                if water[nrow, ncol] or roads[nrow, ncol]:
                    continue
                water[nrow, ncol] = True
                frontier.append((nrow, ncol))
                placed += 1
    return water


def _tile_type(districts, roads, water, city, row, col, rng):
    if water[row, col]:
        return settings.TILE_LAKE
    if roads[row, col]:
        return settings.TILE_ROAD
    if rng.random() < city["drain_frac"]:
        return settings.TILE_DRAIN
    district = districts[row, col]
    roll = rng.random()
    if district == 0:  # residential
        if roll < 0.70:
            return settings.TILE_HOUSE
        if roll < 0.70 + city["park_frac"]:
            return settings.TILE_PARK
        return settings.TILE_EMPTY
    if district == 1:  # commercial
        if roll < 0.58:
            return settings.TILE_COMMERCIAL
        if roll < 0.58 + city["park_frac"]:
            return settings.TILE_PARK
        return settings.TILE_EMPTY
    # lake and green
    if roll < 0.42:
        return settings.TILE_PARK
    if roll < 0.42 + city["empty_frac"]:
        return settings.TILE_EMPTY
    return settings.TILE_PARK


def _permeability(tile_type, city, rng):
    base = {
        settings.TILE_PARK: rng.uniform(0.65, 1.0),
        settings.TILE_LAKE: 1.0,
        settings.TILE_EMPTY: rng.uniform(0.30, 0.90),
        settings.TILE_HOUSE: rng.uniform(0.15, 0.55),
        settings.TILE_COMMERCIAL: rng.uniform(0.05, 0.35),
        settings.TILE_ROAD: rng.uniform(0.02, 0.15),
        settings.TILE_DRAIN: rng.uniform(0.05, 0.30),
    }[tile_type]
    return float(np.clip(base * city["perm_scale"], 0.01, 1.0))


def _capacity(tile_type, city, rng):
    base = {
        settings.TILE_DRAIN: rng.uniform(40.0, 90.0),
        settings.TILE_ROAD: rng.uniform(8.0, 30.0),
        settings.TILE_LAKE: rng.uniform(60.0, 100.0),
    }.get(tile_type, rng.uniform(15.0, 60.0))
    return float(np.clip(base * city["cap_scale"], 1.0, 100.0))


def _blockage(tile_type, city, rng):
    if tile_type == settings.TILE_DRAIN:
        base = rng.uniform(0.05, 0.90)
    else:
        base = rng.uniform(0.0, 0.30)
    return float(np.clip(base * city["block_scale"], 0.0, 1.0))


def _population(tile_type, city, rng):
    if tile_type == settings.TILE_HOUSE:
        return int(np.clip(rng.randint(40, 320) * city["pop_scale"], 10, 500))
    if tile_type == settings.TILE_COMMERCIAL:
        return int(np.clip(rng.randint(10, 120) * city["pop_scale"], 5, 200))
    return 0


def build_city(terrain_id: int, city_id: int, seed: int) -> list[list[Tile]]:
    """Create one complete 15x15 city for a (terrain, city) family pair."""
    city = CITY_FAMILIES[city_id]
    numpy_rng = np.random.default_rng((terrain_id * 100003 + city_id) * 7919 + seed)
    rng = random.Random((terrain_id * 100003 + city_id) * 104729 + seed)

    elevation = elevation_field(terrain_id, numpy_rng)
    districts = _district_grid(city)
    roads = _road_mask(city)
    water = _place_water(roads, districts, city, elevation, rng)

    district_names = [
        settings.DISTRICT_RESIDENTIAL_NAME,
        settings.DISTRICT_COMMERCIAL_NAME,
        settings.DISTRICT_LAKE_GREEN_NAME,
    ]

    tiles: list[list[Tile]] = []
    for row in range(GRID):
        line = []
        for col in range(GRID):
            tile_type = _tile_type(districts, roads, water, city, row, col, rng)
            line.append(
                Tile(
                    x=col,
                    y=row,
                    district=district_names[int(districts[row, col])],
                    tile_type=tile_type,
                    elevation=round(float(elevation[row, col]), 3),
                    drainage_capacity=round(_capacity(tile_type, city, rng), 2),
                    drainage_blockage=round(_blockage(tile_type, city, rng), 3),
                    surface_permeability=round(_permeability(tile_type, city, rng), 3),
                    population=_population(tile_type, city, rng),
                    water_level=0.0,
                )
            )
        tiles.append(line)
    return tiles


def eligible_tiles(tiles: list[list[Tile]], intervention: str) -> list[Tile]:
    """Tiles where an intervention is legal, matching the game's placement rules."""
    allowed = settings.INTERVENTION_VALID_TILES[intervention]
    return [tile for row in tiles for tile in row
            if tile.tile_type in allowed and not tile.has_intervention]


def apply_interventions(tiles, plan: list[tuple[int, int, str]]) -> None:
    """Apply (x, y, intervention_id) triples using the game's own semantics."""
    for x, y, intervention in plan:
        tiles[y][x].apply_intervention(intervention)


def export_grid(tiles: list[list[Tile]]) -> list[list[dict]]:
    return [[tile.to_dict() for tile in row] for row in tiles]


def apply_antecedent_depth(tiles, depth_mm: float, terrain_id: int, seed: int) -> float:
    """Add a smooth non-uniform antecedent water depth (mm) to land cells."""
    if depth_mm <= 0:
        return 0.0
    numpy_rng = np.random.default_rng(seed * 7717 + terrain_id)
    pattern = numpy_rng.normal(0.0, 0.35, (GRID, GRID))
    pattern = np.clip(pattern, -1.0, 1.0) * 0.5 + 1.0  # 0.5..1.5 multiplier
    total = 0.0
    for row in range(GRID):
        for col in range(GRID):
            tile = tiles[row][col]
            if tile.tile_type == settings.TILE_LAKE:
                continue
            value = round(depth_mm * float(pattern[row, col]) / 1000.0, 6)
            tile.water_level = value
            total += value
    return total
