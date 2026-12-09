"""Build one labelled scenario from a plan row.

Pipeline (all components unchanged from the validated project):

    plan row -> terrain + city families -> game.tile.Tile objects
             -> game intervention semantics (Tile.apply_intervention)
             -> simulation.flood_engine.run_flood_simulation
             -> 12-channel input tensor + final-depth target

The 12-channel contract is a **superset** of the deployed V1 contract: channels 0-9
keep the exact V1 order and normalisation, so the V1 model can still be evaluated on
these tensors by slicing ``[:10]``. Channels 10-11 add the two dependencies the V1
contract omitted (surface permeability and antecedent water depth).

Deliberately excluded, with reasons:
  * storm duration - fixed at 3.0 h inside the V1 simulator; not a free variable
  * rainfall intensity - redundant while duration is fixed (total/duration)
  * impervious fraction - the simulator's only infiltration control is permeability,
    so a separate channel would be a restatement of 1 - permeability
  * terrain gradient - a 3x3 convolution on the elevation channel derives it locally
"""
from __future__ import annotations

import random

import numpy as np

from game import settings
from simulation.flood_engine import run_flood_simulation

from .terrain import (
    GRID,
    apply_antecedent_depth,
    apply_interventions,
    build_city,
    eligible_tiles,
    export_grid,
)

CHANNEL_NAMES = [
    "elevation_div10",
    "drainage_capacity_div100",
    "drainage_blockage",
    "retention_pond",
    "raised_road",
    "relocated_residents",
    "water_body",
    "residential",
    "road",
    "rainfall_div1000",
    "surface_permeability",
    "antecedent_depth_div100mm",
]

CHANNELS = len(CHANNEL_NAMES)
ELEVATION_SCALE = 10.0
CAPACITY_SCALE = 100.0
RAINFALL_SCALE = 1000.0
ANTECEDENT_SCALE = 0.1  # metres (100 mm) -> [0, 1]
STEPS = 12
FLOOD_THRESHOLD_M = 0.45


def encode(grid: list[list[dict]], rainfall_mm: float) -> np.ndarray:
    """Encode a city grid into the 12-channel contract, rejecting bad ranges."""
    if len(grid) != GRID or any(len(row) != GRID for row in grid):
        raise ValueError("Expected a 15x15 grid")

    x = np.zeros((CHANNELS, GRID, GRID), dtype=np.float32)
    rainfall_norm = rainfall_mm / RAINFALL_SCALE

    for row_id, row in enumerate(grid):
        for col_id, tile in enumerate(row):
            tile_type = tile["tile_type"]
            intervention = tile.get("intervention")
            antecedent = float(tile.get("water_level", 0.0))
            if antecedent < 0.0:
                raise ValueError("Negative antecedent depth")
            x[:, row_id, col_id] = [
                tile["elevation"] / ELEVATION_SCALE,
                tile["drainage_capacity"] / CAPACITY_SCALE,
                tile["drainage_blockage"],
                intervention == settings.INTERVENTION_RETENTION_POND,
                intervention == settings.INTERVENTION_RAISE_ROAD,
                intervention == settings.INTERVENTION_RELOCATE,
                tile_type == settings.TILE_LAKE,
                tile_type == settings.TILE_HOUSE,
                tile_type == settings.TILE_ROAD,
                rainfall_norm,
                tile["surface_permeability"],
                min(1.0, antecedent / ANTECEDENT_SCALE),
            ]

    if not np.isfinite(x).all():
        raise ValueError("Non-finite input value")
    if x.min() < 0.0 or x.max() > 1.0 + 1e-6:
        raise ValueError(f"Input outside documented [0,1] range: "
                         f"{x.min():.4f}..{x.max():.4f}")
    return x


def _place_interventions(tiles, count: int, seed: int) -> list[dict]:
    """Place up to ``count`` legal, budget-feasible interventions."""
    rng = random.Random(seed ^ 0x5F3759DF)
    budget = settings.STARTING_BUDGET
    placed: list[dict] = []
    attempts = 0
    while len(placed) < count and attempts < count * 12:
        attempts += 1
        intervention = rng.choice(list(settings.INTERVENTION_COSTS))
        cost = settings.INTERVENTION_COSTS[intervention]
        if cost > budget:
            continue
        candidates = eligible_tiles(tiles, intervention)
        if not candidates:
            continue
        tile = rng.choice(candidates)
        tile.apply_intervention(intervention)
        budget -= cost
        placed.append({"x": tile.x, "y": tile.y, "intervention": intervention,
                       "cost": cost})
    return placed


def build_scenario(row: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (input tensor, depth target, metadata) for one plan row."""
    tiles = build_city(row["terrain_id"], row["city_id"], row["scenario_seed"])

    placed = _place_interventions(tiles, row["n_interventions"], row["scenario_seed"])
    antecedent_applied = apply_antecedent_depth(
        tiles, row["antecedent_mm"], row["terrain_id"], row["scenario_seed"]
    )

    grid = export_grid(tiles)
    result = run_flood_simulation(grid, row["rainfall_mm"], steps=STEPS)
    depth = np.asarray(result["final_depth_grid_m"], dtype=np.float32)

    if depth.shape != (GRID, GRID):
        raise ValueError(f"Unexpected label shape {depth.shape}")
    if not np.isfinite(depth).all():
        raise ValueError("Non-finite label")
    if (depth < 0).any():
        raise ValueError("Negative depth label")

    x = encode(grid, row["rainfall_mm"])

    water_body = x[6] > 0.5
    if np.any(depth[water_body] != 0.0):
        raise ValueError("Non-zero depth on a water-body cell")

    land = ~water_body
    land_cells = int(land.sum())
    flooded_cells = int(((depth >= FLOOD_THRESHOLD_M) & land).sum())

    code = 0
    for item in placed:
        code = code * 8 + (settings.INTERVENTION_COSTS[item["intervention"]] // 2000)

    meta = {
        "terrain_id": int(row["terrain_id"]),
        "city_id": int(row["city_id"]),
        "rainfall_mm": float(row["rainfall_mm"]),
        "rainfall_band": row["rainfall_band"],
        "rainfall_source": row["rainfall_source"],
        "n_interventions": len(placed),
        "intervention_code": int(code),
        "antecedent_mm": float(row["antecedent_mm"]),
        "antecedent_applied_m": float(antecedent_applied),
        "scenario_seed": int(row["scenario_seed"]),
        "land_cells": land_cells,
        "flooded_cells": flooded_cells,
        "flooded_fraction": flooded_cells / max(land_cells, 1),
        "mean_depth_m": float(depth[land].mean()),
        "max_depth_m": float(depth[land].max()),
        "water_cells": int(water_body.sum()),
        "placement": placed,
    }
    return x, depth, meta
