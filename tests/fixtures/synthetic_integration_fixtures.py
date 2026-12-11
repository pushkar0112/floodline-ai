"""Synthetic Integration Fixtures for FLOODLINE AI (Phase 14A).

IMPORTANT:
All arrays, predictions, and simulation results in this module are
SYNTHETIC TEST DATA constructed solely to verify contract compatibility,
schema validation, and error/fallback handling. They are NOT outputs from
a trained AI model or real hydrological simulation.
"""

from __future__ import annotations

from typing import Any
import numpy as np


def make_synthetic_depth_grid(
    grid_size: int = 15,
    north_m: float = 0.08,
    central_m: float = 0.35,
    south_m: float = 0.72,
) -> np.ndarray:
    """SYNTHETIC TEST DATA: Return a valid (15, 15) float32 depth grid in meters."""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    grid[0:5, :] = north_m
    grid[5:10, :] = central_m
    grid[10:15, :] = south_m
    return grid


def make_synthetic_risk_grid(
    grid_size: int = 15,
    north_r: float = 0.12,
    central_r: float = 0.38,
    south_r: float = 0.68,
) -> np.ndarray:
    """SYNTHETIC TEST DATA: Return a valid (15, 15) float32 risk grid in [0.0, 1.0]."""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    grid[0:5, :] = north_r
    grid[5:10, :] = central_r
    grid[10:15, :] = south_r
    return grid


def make_synthetic_ai_prediction(
    rainfall_mm: float = 145.0,
    is_demo: bool = False,
) -> dict[str, Any]:
    """SYNTHETIC TEST DATA: Valid teammate AI prediction matching INTEGRATION_CONTRACT."""
    depth_grid = make_synthetic_depth_grid()
    risk_grid = make_synthetic_risk_grid()
    return {
        "source": "DEMO_PLACEHOLDER" if is_demo else "OPENVINO_MODEL",
        "is_demo": is_demo,
        "model_name": "SYNTHETIC_TEST_FIXTURE (Mock OpenVINO)",
        "fallback_reason": None,
        "rainfall_mm": float(rainfall_mm),
        "depth_grid_m": depth_grid,
        "risk_grid": risk_grid,
        "district_risks": {
            "NORTH": {"risk_score": 0.12, "level": "LOW", "mean_depth_m": 0.08, "max_depth_m": 0.08},
            "CENTRAL": {"risk_score": 0.38, "level": "MODERATE", "mean_depth_m": 0.35, "max_depth_m": 0.35},
            "SOUTH": {"risk_score": 0.68, "level": "CRITICAL", "mean_depth_m": 0.72, "max_depth_m": 0.72},
        },
        "vulnerable_locations": [
            {
                "row": 12,
                "col": 6,
                "district_id": "SOUTH",
                "tile_type": "drainage",
                "predicted_depth_m": 0.72,
                "risk_score": 0.68,
                "population_at_risk": 0,
            }
        ],
        "recommendations": [
            "[SYNTHETIC FIXTURE] Prioritize South District drainage clearance."
        ],
    }


def make_synthetic_simulation_frames(steps: int = 6, grid_size: int = 15) -> list[np.ndarray]:
    """SYNTHETIC TEST DATA: Progressive water-depth frames ending at synthetic final grid."""
    final_grid = make_synthetic_depth_grid(grid_size=grid_size)
    return [
        (final_grid * (idx / float(steps))).astype(np.float32)
        for idx in range(1, steps + 1)
    ]


def make_synthetic_district_metrics() -> dict[str, dict[str, Any]]:
    """SYNTHETIC TEST DATA: District-level summary metrics consistent with synthetic grid."""
    return {
        "NORTH": {
            "flooded_tiles": 0,
            "land_tiles": 68,
            "households_affected": 0,
            "max_depth_m": 0.08,
            "mean_depth_m": 0.08,
        },
        "CENTRAL": {
            "flooded_tiles": 0,
            "land_tiles": 68,
            "households_affected": 0,
            "max_depth_m": 0.35,
            "mean_depth_m": 0.35,
        },
        "SOUTH": {
            "flooded_tiles": 66,
            "land_tiles": 66,
            "households_affected": 573,
            "max_depth_m": 0.72,
            "mean_depth_m": 0.72,
        },
    }


def make_synthetic_simulation_summary() -> dict[str, Any]:
    """SYNTHETIC TEST DATA: Complete simulation summary matching INTEGRATION_CONTRACT."""
    return {
        "flood_threshold_m": 0.45,
        "land_tiles": 202,
        "flooded_tiles": 66,
        "flooded_roads": 17,
        "flooded_buildings": 26,
        "households_affected": 573,
        "total_households": 1431,
        "population_protected": 3432,
        "total_population": 5724,
        "infrastructure_damage_lakhs": 68.5,
        "budget_remaining_lakhs": 120,
        "resilience_score": 44,
        "district_metrics": make_synthetic_district_metrics(),
        "is_demo": False,
        "source": "FLOOD_ENGINE_V1",
    }


def make_synthetic_simulation_result(steps: int = 6) -> dict[str, Any]:
    """SYNTHETIC TEST DATA: Full valid simulation output dictionary."""
    frames = make_synthetic_simulation_frames(steps=steps)
    return {
        "source": "FLOOD_ENGINE_V1",
        "is_demo": False,
        "rainfall_mm": 145.0,
        "steps": steps,
        "flood_threshold_m": 0.45,
        "frames": frames,
        "final_depth_grid_m": frames[-1],
        "summary": make_synthetic_simulation_summary(),
    }


# ---------------------------------------------------------------------------
# Invalid / Edge-Case Synthetic Fixtures
# ---------------------------------------------------------------------------
def make_missing_fields_ai_prediction() -> dict[str, Any]:
    """SYNTHETIC TEST DATA: Incomplete AI output missing risk_grid and district_risks."""
    return {
        "source": "OPENVINO_MODEL",
        "is_demo": False,
        "depth_grid_m": make_synthetic_depth_grid(),
    }


def make_missing_fields_simulation_result() -> dict[str, Any]:
    """SYNTHETIC TEST DATA: Incomplete simulation output missing frames and summary."""
    return {
        "source": "FLOOD_ENGINE_V1",
        "is_demo": False,
        "final_depth_grid_m": make_synthetic_depth_grid(),
    }


def make_invalid_dimension_grid() -> np.ndarray:
    """SYNTHETIC TEST DATA: Wrong spatial dimensions (8x8 instead of 15x15)."""
    return np.full((8, 8), 0.5, dtype=np.float32)


def make_nan_grid(grid_size: int = 15) -> np.ndarray:
    """SYNTHETIC TEST DATA: Grid containing NaN values."""
    arr = make_synthetic_depth_grid(grid_size=grid_size)
    arr[4, 4] = np.nan
    return arr


def make_inf_grid(grid_size: int = 15) -> np.ndarray:
    """SYNTHETIC TEST DATA: Grid containing +Inf values."""
    arr = make_synthetic_depth_grid(grid_size=grid_size)
    arr[7, 7] = np.inf
    return arr


def make_negative_depth_grid(grid_size: int = 15) -> np.ndarray:
    """SYNTHETIC TEST DATA: Grid containing invalid negative flood depths."""
    arr = make_synthetic_depth_grid(grid_size=grid_size)
    arr[10, 2] = -0.35
    return arr
