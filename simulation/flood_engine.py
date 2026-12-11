"""Flood Simulation Engine Interface (UI-Independent, backed by Numerical Solver V1).

This module provides the shared integration contract between FLOODLINE AI's
`CityState` gameplay model and the deterministic 3-hour hydrological numerical
solver (`simulation/numerical_solver_v1.py`) via `simulation/schema_adapter.py`.
It has zero dependency on Pygame or AI inference.

- `run_flood_simulation` executes `NUMERICAL_SIMULATOR_V1` (`is_demo=False`)
  and computes authoritative UI/gameplay metrics with `compute_storm_summary`.
- `normalize_simulation_output` protects the game UI against missing or
  partial fields from an external simulation provider.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from simulation.numerical_solver_v1 import (
    DEFAULT_SIMULATION_STEPS,
    run_flood_simulation as _run_numerical_solver,
)
from simulation.schema_adapter import city_state_to_reference_grid

# Authoritative water-depth thresholds (in meters) used across simulation, UI, and results
DRY_DEPTH_THRESHOLD_M = 0.12
FLOOD_THRESHOLD_M = 0.45
MODERATE_FLOOD_THRESHOLD_M = 0.45
DEEP_FLOOD_THRESHOLD_M = 0.90


def _city_to_dict(city_state: Any) -> dict[str, Any]:
    if hasattr(city_state, "to_dict"):
        return city_state.to_dict()
    if isinstance(city_state, dict):
        return city_state
    raise TypeError(f"Expected CityState or dict, got {type(city_state).__name__}")


def apply_intervention(
    city_state: Any,
    district_id: str,
    intervention_type: str,
) -> dict[str, Any]:
    """Shared contract for district-level intervention application."""
    from game.interventions_ui import apply_tile_intervention, load_interventions_config

    specs = {s.id: s for s in load_interventions_config()}
    spec = specs.get(intervention_type)
    if spec is None:
        return {"ok": False, "message": f"Unknown intervention_type: {intervention_type}"}

    for tile in city_state.get_district_tiles(district_id):
        ok, msg = apply_tile_intervention(city_state, tile.row, tile.col, spec)
        if ok:
            return {
                "ok": True,
                "district_id": district_id,
                "intervention_type": intervention_type,
                "tile": (tile.row, tile.col),
                "message": msg,
                "budget_remaining": city_state.budget_lakhs,
            }

    return {
        "ok": False,
        "district_id": district_id,
        "intervention_type": intervention_type,
        "message": f"No eligible tile or insufficient budget in {district_id}.",
        "budget_remaining": city_state.budget_lakhs,
    }


def run_flood_simulation(
    city_state: Any,
    rainfall_mm: float,
    steps: int = DEFAULT_SIMULATION_STEPS,
) -> dict[str, Any]:
    """Run the deterministic 3-hour numerical flood simulation on CityState."""
    data = _city_to_dict(city_state)
    ref_grid = city_state_to_reference_grid(data)
    solver_result = _run_numerical_solver(ref_grid, rainfall_mm=rainfall_mm, steps=steps)

    frames = [
        np.asarray(frame, dtype=np.float32)
        for frame in solver_result["frames"]
    ]
    final_depth = np.asarray(solver_result["final_depth_grid_m"], dtype=np.float32)

    summary = compute_storm_summary(data, final_depth)
    summary["is_demo"] = False
    summary["source"] = "NUMERICAL_SIMULATOR_V1"
    summary["fallback_reason"] = None

    return {
        "source": "NUMERICAL_SIMULATOR_V1",
        "is_demo": False,
        "fallback_reason": None,
        "rainfall_mm": float(rainfall_mm),
        "steps": len(frames),
        "flood_threshold_m": float(solver_result.get("flood_threshold_m", FLOOD_THRESHOLD_M)),
        "simulation_duration_hours": float(solver_result["simulation_duration_hours"]),
        "timestep_hours": float(solver_result["timestep_hours"]),
        "frames": frames,
        "final_depth_grid_m": final_depth,
        "summary": summary,
        "district_metrics": summary["district_metrics"],
    }


def validate_simulation_output(sim_data: Any, grid_size: int = 15) -> tuple[bool, str]:
    """Validate an external flood simulation result before UI consumption."""
    if not isinstance(sim_data, dict):
        return False, "Simulation output must be a dictionary"

    has_frames = "frames" in sim_data and sim_data["frames"] is not None
    has_final = "final_depth_grid_m" in sim_data and sim_data["final_depth_grid_m"] is not None
    if not has_frames and not has_final:
        return False, "Missing simulation frames and final_depth_grid_m"

    if has_frames:
        raw_frames = sim_data["frames"]
        if not isinstance(raw_frames, list) or len(raw_frames) == 0:
            return False, "Simulation 'frames' must be a non-empty list"
        for idx, frame in enumerate(raw_frames):
            try:
                arr = np.asarray(frame, dtype=np.float32)
            except (TypeError, ValueError):
                return False, f"Frame {idx} is not convertible to float32 array"
            if arr.shape != (grid_size, grid_size):
                return False, f"Invalid frame {idx} shape {arr.shape}; expected ({grid_size}, {grid_size})"
            if not np.all(np.isfinite(arr)):
                return False, f"Frame {idx} contains NaN or Inf"
            if float(arr.min()) < 0.0:
                return False, f"Frame {idx} contains negative flood depth ({float(arr.min()):.3f} m)"

    if has_final:
        try:
            final_arr = np.asarray(sim_data["final_depth_grid_m"], dtype=np.float32)
        except (TypeError, ValueError):
            return False, "final_depth_grid_m is not convertible to float32 array"
        if final_arr.shape != (grid_size, grid_size):
            return False, f"Invalid final_depth_grid_m shape {final_arr.shape}; expected ({grid_size}, {grid_size})"
        if not np.all(np.isfinite(final_arr)):
            return False, "final_depth_grid_m contains NaN or Inf"
        if float(final_arr.min()) < 0.0:
            return False, f"final_depth_grid_m contains negative flood depth ({float(final_arr.min()):.3f} m)"

    if "summary" in sim_data and sim_data["summary"] is not None:
        summary = sim_data["summary"]
        if not isinstance(summary, dict):
            return False, "Simulation 'summary' must be a dict"
        non_neg_fields = (
            "flooded_tiles",
            "flooded_roads",
            "flooded_buildings",
            "households_affected",
            "population_protected",
            "infrastructure_damage_lakhs",
            "budget_remaining_lakhs",
            "resilience_score",
        )
        for key in non_neg_fields:
            if key in summary and summary[key] is not None:
                try:
                    val = float(summary[key])
                except (TypeError, ValueError):
                    return False, f"Summary field '{key}' must be numeric"
                if not np.isfinite(val) or val < 0.0:
                    return False, f"Summary field '{key}' must be finite and non-negative"
                if key == "resilience_score" and val > 100.0:
                    return False, "Summary field 'resilience_score' must be in [0, 100]"
        if "district_metrics" in summary and summary["district_metrics"] is not None:
            dm = summary["district_metrics"]
            if not isinstance(dm, dict):
                return False, "Summary 'district_metrics' must be a dict"
            for did, d_info in dm.items():
                if not isinstance(d_info, dict):
                    return False, f"District metric '{did}' must be a dict"
                for d_key in ("flooded_tiles", "households_affected", "max_depth_m", "mean_depth_m"):
                    if d_key in d_info and d_info[d_key] is not None:
                        try:
                            dval = float(d_info[d_key])
                        except (TypeError, ValueError):
                            return False, f"District '{did}' field '{d_key}' must be numeric"
                        if not np.isfinite(dval) or dval < 0.0:
                            return False, f"District '{did}' field '{d_key}' must be finite and non-negative"

    return True, "OK"


def normalize_simulation_output(
    sim_data: Any,
    city_state: Any,
    rainfall_mm: float = 0.0,
    steps: int = 12,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize simulation fields, falling back visibly to demo on invalid output."""
    data = _city_to_dict(city_state)
    n = int(data.get("grid_size", 15))

    valid, validation_reason = validate_simulation_output(sim_data, grid_size=n)
    if not valid:
        reason = fallback_reason or validation_reason
        demo_res = run_flood_simulation(data, rainfall_mm=rainfall_mm, steps=steps)
        demo_res["source"] = "DEMO_FALLBACK"
        demo_res["is_demo"] = True
        demo_res["fallback_reason"] = reason
        demo_res["summary"]["is_demo"] = True
        demo_res["summary"]["source"] = "DEMO_FALLBACK"
        demo_res["summary"]["fallback_reason"] = reason
        return demo_res

    raw = sim_data
    is_demo = bool(raw.get("is_demo", True))
    source = str(raw.get("source", "DEMO_PLACEHOLDER" if is_demo else "FLOOD_ENGINE_V1"))
    safe_rain = float(raw.get("rainfall_mm", rainfall_mm))

    raw_frames = raw.get("frames")
    valid_frames: list[np.ndarray] = []
    if isinstance(raw_frames, list):
        valid_frames = [
            np.clip(np.asarray(f, dtype=np.float32), 0.0, 5.0)
            for f in raw_frames
        ]

    final_raw = raw.get("final_depth_grid_m")
    final_depth: np.ndarray | None = (
        np.clip(np.asarray(final_raw, dtype=np.float32), 0.0, 5.0)
        if final_raw is not None
        else None
    )

    if not valid_frames:
        assert final_depth is not None
        step_count = max(2, int(raw.get("steps", steps)))
        valid_frames = [
            (final_depth * (i / float(step_count))).astype(np.float32)
            for i in range(1, step_count + 1)
        ]
    elif final_depth is None:
        final_depth = valid_frames[-1]

    computed_summary = compute_storm_summary(data, final_depth)
    raw_summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}

    # Merge any missing summary fields from computed_summary
    merged_summary = dict(computed_summary)
    for key, val in raw_summary.items():
        if key == "district_metrics" and isinstance(val, dict):
            dm_merged = dict(computed_summary["district_metrics"])
            for did, d_info in val.items():
                if did in dm_merged and isinstance(d_info, dict):
                    base_dm = dict(dm_merged[did])
                    base_dm.update(d_info)
                    dm_merged[did] = base_dm
            merged_summary["district_metrics"] = dm_merged
        elif val is not None:
            merged_summary[key] = val

    merged_summary.setdefault("is_demo", is_demo)
    merged_summary.setdefault("source", source)
    merged_summary["fallback_reason"] = fallback_reason

    result = {
        "source": source,
        "is_demo": is_demo,
        "fallback_reason": fallback_reason,
        "rainfall_mm": safe_rain,
        "steps": len(valid_frames),
        "flood_threshold_m": float(raw.get("flood_threshold_m", FLOOD_THRESHOLD_M)),
        "frames": valid_frames,
        "final_depth_grid_m": final_depth,
        "summary": merged_summary,
        "district_metrics": merged_summary["district_metrics"],
    }
    if "simulation_duration_hours" in raw:
        result["simulation_duration_hours"] = float(raw["simulation_duration_hours"])
    if "timestep_hours" in raw:
        result["timestep_hours"] = float(raw["timestep_hours"])
    return result


def compute_storm_summary(city_state: Any, depth_grid: np.ndarray) -> dict[str, Any]:
    """Compute authoritative flood telemetry & impact metrics from a depth grid.

    Works on either a `CityState` instance or serialized `city_state` dict.
    """
    data = _city_to_dict(city_state)
    n = int(data.get("grid_size", 15))
    grid = data["grid"]
    districts = data.get("districts", [])

    flooded_tiles = 0
    flooded_roads = 0
    flooded_buildings = 0
    households_affected = 0
    total_households = 0
    total_population = 0
    population_affected = 0
    damage_lakhs = 0.0
    land_tile_count = 0

    district_metrics: dict[str, dict[str, Any]] = {}
    district_land_counts: dict[str, int] = {}
    for d in districts:
        did = d["id"]
        district_metrics[did] = {
            "flooded_tiles": 0,
            "land_tiles": 0,
            "households_affected": 0,
            "max_depth_m": 0.0,
            "mean_depth_m": 0.0,
        }
        district_land_counts[did] = 0

    for r in range(n):
        for c in range(n):
            tile = grid[r][c]
            did = tile["district_id"]
            ttype = tile.get("tile_type", "empty")
            households = int(tile.get("households", 0))
            population = int(tile.get("population", 0))
            road_raised = bool(tile.get("road_raised", False))
            relocated = bool(tile.get("residents_relocated", False))
            clogged = bool(tile.get("drain_clogged", False))

            depth = float(depth_grid[r, c])
            dm = district_metrics[did]

            if ttype == "residential":
                total_households += households
                total_population += population

            if ttype == "water":
                continue

            land_tile_count += 1
            district_land_counts[did] += 1
            dm["land_tiles"] += 1
            dm["max_depth_m"] = max(dm["max_depth_m"], round(depth, 2))
            dm["mean_depth_m"] += depth

            if depth < FLOOD_THRESHOLD_M:
                continue

            if ttype == "road" and road_raised and depth < DEEP_FLOOD_THRESHOLD_M:
                continue

            flooded_tiles += 1
            dm["flooded_tiles"] += 1

            if ttype == "road":
                flooded_roads += 1
                damage_lakhs += 1.8 * depth
            elif ttype == "residential":
                flooded_buildings += 1
                if not relocated:
                    households_affected += households
                    population_affected += population
                    dm["households_affected"] += households
                damage_lakhs += (2.4 if not relocated else 1.1) * depth
            elif ttype == "drainage":
                damage_lakhs += (1.5 if clogged else 0.5) * depth
            else:
                damage_lakhs += 0.4 * depth

    for d in districts:
        did = d["id"]
        cnt = district_land_counts[did]
        district_metrics[did]["mean_depth_m"] = round(
            district_metrics[did]["mean_depth_m"] / max(1, cnt),
            2,
        )

    population_protected = max(0, total_population - population_affected)
    pop_affected_ratio = population_affected / float(max(1, total_population))
    flooded_tile_ratio = flooded_tiles / float(max(1, land_tile_count))

    pop_score = max(0.0, 1.0 - 1.25 * pop_affected_ratio) * 45.0
    tile_score = max(0.0, 1.0 - 1.45 * flooded_tile_ratio) * 35.0
    infra_score = max(0.0, 20.0 - flooded_roads * 0.55 - flooded_buildings * 0.20)

    resilience_score = int(
        max(
            0,
            min(
                100,
                round(pop_score + tile_score + infra_score),
            ),
        )
    )

    return {
        "flood_threshold_m": FLOOD_THRESHOLD_M,
        "land_tiles": land_tile_count,
        "flooded_tiles": flooded_tiles,
        "flooded_roads": flooded_roads,
        "flooded_buildings": flooded_buildings,
        "households_affected": households_affected,
        "total_households": total_households,
        "population_protected": population_protected,
        "total_population": total_population,
        "infrastructure_damage_lakhs": round(damage_lakhs, 1),
        "budget_remaining_lakhs": int(data.get("budget_lakhs", 0)),
        "resilience_score": resilience_score,
        "district_metrics": district_metrics,
    }
