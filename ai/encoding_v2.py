"""V2 11-channel input encoder for FLOODLINE AI.

Preserves all 10 V1 channels and appends channel 10: surface_permeability.
Both dataset generation and V2/V2.1 inference use this exact encoder.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION_V2 = "v2"
GRID_SIZE = 15

CHANNELS_V2 = [
    "elevation",
    "drainage_capacity",
    "drainage_blockage",
    "retention_pond",
    "raise_road",
    "relocated_residents",
    "water_channel",
    "residential",
    "impervious_road",
    "rainfall",
    "surface_permeability",
]

ELEVATION_SCALE = 10.0
DRAINAGE_SCALE = 100.0
RAINFALL_SCALE = 1000.0


def _extract_grid(city_state: Any):
    if hasattr(city_state, "export_grid"):
        return city_state.export_grid()
    if isinstance(city_state, dict) and "grid" in city_state:
        return city_state["grid"]
    return city_state


def _require_finite_float(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def encode_city_v2(city_state: Any, rainfall_mm: float) -> np.ndarray:
    """Encode a 15x15 dry city grid and storm rainfall into (11, 15, 15) float32."""
    rain = _require_finite_float(rainfall_mm, "rainfall_mm")
    if not 0.0 <= rain <= RAINFALL_SCALE:
        raise ValueError(f"rainfall_mm must be in [0, {RAINFALL_SCALE}], got {rain}")

    grid = _extract_grid(city_state)
    if len(grid) != GRID_SIZE or any(len(row) != GRID_SIZE for row in grid):
        raise ValueError(f"Expected a {GRID_SIZE}x{GRID_SIZE} grid")

    x = np.zeros((len(CHANNELS_V2), GRID_SIZE, GRID_SIZE), dtype=np.float32)
    rain_norm = rain / RAINFALL_SCALE

    for row_id, row in enumerate(grid):
        for col_id, tile in enumerate(row):
            water_level = _require_finite_float(
                tile.get("water_level", 0.0), "water_level"
            )
            if water_level != 0.0:
                raise ValueError("V2 encoder requires a dry initial city (water_level == 0)")

            elev = _require_finite_float(tile["elevation"], "elevation")
            drain_cap = _require_finite_float(tile["drainage_capacity"], "drainage_capacity")
            blockage = _require_finite_float(tile["drainage_blockage"], "drainage_blockage")
            permeability = _require_finite_float(
                tile["surface_permeability"], "surface_permeability"
            )

            typ = tile["tile_type"]
            iv = tile.get("intervention")

            x[:, row_id, col_id] = [
                elev / ELEVATION_SCALE,
                drain_cap / DRAINAGE_SCALE,
                blockage,
                1.0 if iv == "retention_pond" else 0.0,
                1.0 if iv == "raise_road" else 0.0,
                1.0 if iv == "relocate_residents" else 0.0,
                1.0 if typ == "lake" else 0.0,
                1.0 if typ == "house" else 0.0,
                1.0 if typ == "road" else 0.0,
                rain_norm,
                permeability,
            ]

    if not np.isfinite(x).all():
        raise ValueError("Encoded V2 tensor contains non-finite values")
    if np.any(x < 0.0) or np.any(x > 1.0):
        raise ValueError("Encoded V2 input outside documented [0, 1] range; do not silently clip")
    return x


def encode_batch_v2(
    city_states: Sequence[Any],
    rainfalls_mm: Sequence[float],
) -> np.ndarray:
    """Encode a batch of city states and rainfalls into (N, 11, 15, 15) float32."""
    if len(city_states) != len(rainfalls_mm):
        raise ValueError("city_states and rainfalls_mm must have the same length")
    batch = np.empty((len(city_states), len(CHANNELS_V2), GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for idx, (city_state, rain) in enumerate(zip(city_states, rainfalls_mm)):
        batch[idx] = encode_city_v2(city_state, rain)
    return batch
