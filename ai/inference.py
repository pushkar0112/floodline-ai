"""AI Flood Prediction Interface (Intel OpenVINO / ONNX Ready + Demo Fallback).

This module defines the shared contract between the FLOODLINE AI game UI
and the teammate's Intel OpenVINO / ONNX flood prediction model.

Behavior:
- Resolves a local OpenVINO IR (.xml) or ONNX (.onnx) model if present.
- Validates model input/output shapes, data types, and finite ranges.
- Falls back cleanly to deterministic DEMO_PLACEHOLDER predictions if the
  model file is missing, OpenVINO is not installed, inference raises an error,
  or the output fails schema validation.
- Clearly indicates DEMO vs REAL AI mode via `is_demo`, `source`, and
  `fallback_reason`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
import numpy as np

DEFAULT_MODEL_PATHS = (
    Path(__file__).resolve().parent / "models" / "flood_model.xml",
    Path(__file__).resolve().parent / "models" / "flood_model.onnx",
)
MODEL_FEATURE_NAMES = (
    "elevation_norm",
    "drainage_capacity",
    "drain_clogged",
    "has_retention_pond",
    "road_raised",
    "residents_relocated",
    "is_water_channel",
    "is_residential",
    "is_impervious_road",
    "rainfall_norm",
)
MODEL_FEATURE_CHANNELS = len(MODEL_FEATURE_NAMES)

_COMPILED_MODEL_CACHE: dict[str, Any] = {}


def _normalize_city_dict(city_state: Any) -> dict[str, Any]:
    """Accept either a CityState instance or a serialized city_state dict."""
    if hasattr(city_state, "to_dict"):
        return city_state.to_dict()
    if isinstance(city_state, dict):
        return city_state
    raise TypeError(f"Expected CityState or dict, got {type(city_state).__name__}")


def classify_risk_level(risk_score: float) -> str:
    """Map normalized risk score in [0, 1] to discrete risk tier."""
    if risk_score >= 0.65:
        return "CRITICAL"
    if risk_score >= 0.45:
        return "HIGH"
    if risk_score >= 0.25:
        return "MODERATE"
    return "LOW"


def build_model_input_tensor(city_state: Any, rainfall_mm: float) -> np.ndarray:
    """Build normalized (1, 10, N, N) float32 tensor for OpenVINO/ONNX inference."""
    data = _normalize_city_dict(city_state)
    n = int(data.get("grid_size", 15))
    grid = data["grid"]
    tensor = np.zeros((1, MODEL_FEATURE_CHANNELS, n, n), dtype=np.float32)

    rain_norm = float(np.clip(float(rainfall_mm) / 300.0, 0.0, 1.0))
    for r in range(n):
        for c in range(n):
            t = grid[r][c]
            ttype = t.get("tile_type", "empty")
            tensor[0, 0, r, c] = np.clip(float(t.get("elevation_m", 3.5)) / 10.0, 0.0, 1.0)
            tensor[0, 1, r, c] = np.clip(float(t.get("drainage_capacity", 0.4)), 0.0, 1.0)
            tensor[0, 2, r, c] = 1.0 if t.get("drain_clogged", False) else 0.0
            tensor[0, 3, r, c] = 1.0 if t.get("has_retention_pond", False) else 0.0
            tensor[0, 4, r, c] = 1.0 if t.get("road_raised", False) else 0.0
            tensor[0, 5, r, c] = 1.0 if t.get("residents_relocated", False) else 0.0
            tensor[0, 6, r, c] = 1.0 if ttype == "water" else 0.0
            tensor[0, 7, r, c] = 1.0 if ttype == "residential" else 0.0
            tensor[0, 8, r, c] = 1.0 if ttype == "road" else 0.0
            tensor[0, 9, r, c] = rain_norm

    return tensor


def resolve_model_path(model_path: Optional[str | Path] = None) -> tuple[Optional[Path], Optional[str]]:
    """Resolve explicit, env-configured, or default OpenVINO/ONNX model path."""
    if model_path is not None:
        candidate = Path(model_path)
        if candidate.exists():
            return candidate, None
        return None, f"Model file not found: {candidate}"

    env_path = os.environ.get("FLOODLINE_AI_MODEL_PATH")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate, None
        return None, f"Configured FLOODLINE_AI_MODEL_PATH not found: {candidate}"

    for candidate in DEFAULT_MODEL_PATHS:
        if candidate.exists():
            return candidate, None

    return None, "No OpenVINO/ONNX model file present in ai/models/"


def _coerce_spatial_grid(raw: Any, grid_size: int, name: str) -> np.ndarray:
    """Validate and squeeze model spatial output into (grid_size, grid_size) float32."""
    arr = np.asarray(raw, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (grid_size, grid_size):
        raise ValueError(f"Invalid {name} shape {arr.shape}; expected ({grid_size}, {grid_size})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in model {name}")
    return arr


def validate_prediction_output(output: Any, grid_size: int = 15) -> tuple[bool, str]:
    """Verify that a prediction result dictionary conforms to the AI contract."""
    if not isinstance(output, dict):
        return False, "Prediction output must be a dictionary"

    required_keys = (
        "source",
        "is_demo",
        "model_name",
        "rainfall_mm",
        "depth_grid_m",
        "risk_grid",
        "district_risks",
        "vulnerable_locations",
        "recommendations",
    )
    for key in required_keys:
        if key not in output:
            return False, f"Missing required key: {key}"

    if not isinstance(output["is_demo"], bool):
        return False, "Field 'is_demo' must be a bool"

    try:
        depth = np.asarray(output["depth_grid_m"], dtype=np.float32)
        risk = np.asarray(output["risk_grid"], dtype=np.float32)
    except (TypeError, ValueError):
        return False, "Grid outputs must be convertible to float32 arrays"

    if depth.shape != (grid_size, grid_size) or risk.shape != (grid_size, grid_size):
        return False, f"Invalid grid shape; expected ({grid_size}, {grid_size})"
    if not np.all(np.isfinite(depth)) or not np.all(np.isfinite(risk)):
        return False, "Grid outputs contain NaN or Inf"
    if float(depth.min()) < 0.0:
        return False, "Depth grid cannot contain negative values"
    if float(risk.min()) < 0.0 or float(risk.max()) > 1.0:
        return False, "Risk grid values must lie in [0.0, 1.0]"

    if not isinstance(output["district_risks"], dict):
        return False, "district_risks must be a dict"
    for did in ("NORTH", "CENTRAL", "SOUTH"):
        if did not in output["district_risks"] or not isinstance(output["district_risks"][did], dict):
            return False, f"district_risks missing valid entry for '{did}'"
        d_entry = output["district_risks"][did]
        try:
            r_score = float(d_entry["risk_score"])
            mean_d = float(d_entry["mean_depth_m"])
            max_d = float(d_entry["max_depth_m"])
        except (KeyError, TypeError, ValueError):
            return False, f"district_risks['{did}'] missing numeric risk/depth fields"
        if not (np.isfinite(r_score) and 0.0 <= r_score <= 1.0):
            return False, f"district_risks['{did}'].risk_score out of [0, 1]"
        if not (np.isfinite(mean_d) and mean_d >= 0.0 and np.isfinite(max_d) and max_d >= 0.0):
            return False, f"district_risks['{did}'] depths must be finite and non-negative"
    if not isinstance(output["vulnerable_locations"], list):
        return False, "vulnerable_locations must be a list"
    if not isinstance(output["recommendations"], list):
        return False, "recommendations must be a list"

    return True, "OK"


def _summarize_grids_to_contract(
    data: dict[str, Any],
    rainfall_mm: float,
    depth_grid: np.ndarray,
    risk_grid: np.ndarray,
    source: str,
    is_demo: bool,
    model_name: str,
    fallback_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble standardized district risks, hotspots, and recommendations from grids."""
    n = int(data.get("grid_size", 15))
    grid = data["grid"]

    vulnerable_candidates: list[dict[str, Any]] = []
    for r in range(n):
        for c in range(n):
            t = grid[r][c]
            ttype = t.get("tile_type", "empty")
            relocated = bool(t.get("residents_relocated", False))
            pop = int(t.get("population", 0))
            depth = float(depth_grid[r, c])
            risk = float(risk_grid[r, c])
            if ttype in ("residential", "road", "drainage") and risk >= 0.42:
                vulnerable_candidates.append(
                    {
                        "row": r,
                        "col": c,
                        "district_id": t["district_id"],
                        "tile_type": ttype,
                        "predicted_depth_m": round(depth, 2),
                        "risk_score": round(risk, 2),
                        "population_at_risk": 0 if relocated else pop,
                    }
                )

    district_risks: dict[str, dict[str, Any]] = {}
    for d in data.get("districts", []):
        did = d["id"]
        rs, re = int(d["row_start"]), int(d["row_end"])
        land_risks = [
            float(risk_grid[r, c])
            for r in range(rs, re + 1)
            for c in range(n)
            if grid[r][c].get("tile_type") != "water"
        ]
        land_depths = [
            float(depth_grid[r, c])
            for r in range(rs, re + 1)
            for c in range(n)
            if grid[r][c].get("tile_type") != "water"
        ]
        mean_r = float(sum(land_risks) / max(1, len(land_risks)))
        mean_d = float(sum(land_depths) / max(1, len(land_depths)))
        max_d = float(max(land_depths)) if land_depths else 0.0
        district_risks[did] = {
            "risk_score": round(mean_r, 3),
            "level": classify_risk_level(mean_r),
            "mean_depth_m": round(mean_d, 2),
            "max_depth_m": round(max_d, 2),
        }

    vulnerable_candidates.sort(
        key=lambda x: (x["risk_score"], x["population_at_risk"], x["predicted_depth_m"]),
        reverse=True,
    )

    return {
        "source": source,
        "is_demo": is_demo,
        "model_name": model_name,
        "fallback_reason": fallback_reason,
        "rainfall_mm": float(rainfall_mm),
        "depth_grid_m": depth_grid.astype(np.float32),
        "risk_grid": risk_grid.astype(np.float32),
        "district_risks": district_risks,
        "vulnerable_locations": vulnerable_candidates[:5],
        "recommendations": _build_demo_recommendations(grid, risk_grid),
    }


def _load_compiled_openvino_model(model_path: Path) -> Any:
    """Load and compile an OpenVINO model lazily with caching."""
    try:
        import openvino as ov  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("OpenVINO runtime package ('openvino') is not installed") from exc

    cache_key = f"{model_path.resolve()}::{model_path.stat().st_mtime_ns}"
    if cache_key in _COMPILED_MODEL_CACHE:
        return _COMPILED_MODEL_CACHE[cache_key]

    core = ov.Core()
    model = core.read_model(str(model_path))
    compiled = core.compile_model(model, "CPU")
    _COMPILED_MODEL_CACHE[cache_key] = compiled
    return compiled


def _run_openvino_inference(
    data: dict[str, Any],
    rainfall_mm: float,
    model_path: Path,
) -> dict[str, Any]:
    """Execute local Intel OpenVINO inference and validate against the AI contract."""
    n = int(data.get("grid_size", 15))
    compiled = _load_compiled_openvino_model(model_path)
    input_tensor = build_model_input_tensor(data, rainfall_mm)

    raw_outputs = compiled([input_tensor])
    if isinstance(raw_outputs, dict):
        values = list(raw_outputs.values())
    elif isinstance(raw_outputs, (list, tuple)):
        values = list(raw_outputs)
    else:
        values = [raw_outputs]

    if not values:
        raise ValueError("OpenVINO model returned empty outputs")

    depth_grid = _coerce_spatial_grid(values[0], n, "depth_grid_m")
    if float(depth_grid.min()) < -0.05:
        raise ValueError(f"Model predicted invalid negative flood depth: {float(depth_grid.min())}")
    depth_grid = np.clip(depth_grid, 0.0, 5.0).astype(np.float32)

    if len(values) >= 2:
        risk_grid = _coerce_spatial_grid(values[1], n, "risk_grid")
        if float(risk_grid.min()) < 0.0 or float(risk_grid.max()) > 1.0:
            raise ValueError("Model risk_grid outside valid [0.0, 1.0] range")
    else:
        risk_grid = np.clip(depth_grid / 1.25, 0.0, 1.0).astype(np.float32)

    result = _summarize_grids_to_contract(
        data=data,
        rainfall_mm=rainfall_mm,
        depth_grid=depth_grid,
        risk_grid=risk_grid,
        source="OPENVINO_MODEL",
        is_demo=False,
        model_name=f"Intel OpenVINO ({model_path.name})",
        fallback_reason=None,
    )
    ok, reason = validate_prediction_output(result, grid_size=n)
    if not ok:
        raise ValueError(reason)
    return result


def _run_demo_prediction(
    data: dict[str, Any],
    rainfall_mm: float,
    fallback_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministic sample/demo heuristic used when no real model is loaded."""
    n = int(data.get("grid_size", 15))
    grid = data["grid"]

    rain_factor = max(0.2, float(rainfall_mm) / 140.0)
    depth_grid = np.zeros((n, n), dtype=np.float32)
    risk_grid = np.zeros((n, n), dtype=np.float32)

    pond_coords: list[tuple[int, int]] = []
    clean_drain_coords: list[tuple[int, int]] = []
    clogged_drain_coords: list[tuple[int, int]] = []
    water_coords: list[tuple[int, int]] = []
    for r in range(n):
        for c in range(n):
            t = grid[r][c]
            if t.get("has_retention_pond"):
                pond_coords.append((r, c))
            if t.get("tile_type") == "drainage":
                if t.get("drain_clogged", False):
                    clogged_drain_coords.append((r, c))
                else:
                    clean_drain_coords.append((r, c))
            if t.get("tile_type") == "water":
                water_coords.append((r, c))

    for r in range(n):
        for c in range(n):
            t = grid[r][c]
            ttype = t.get("tile_type", "empty")
            elev = float(t.get("elevation_m", 3.5))
            drain_cap = float(t.get("drainage_capacity", 0.4))
            clogged = bool(t.get("drain_clogged", False))
            pond = bool(t.get("has_retention_pond", False))
            raised = bool(t.get("road_raised", False))
            relocated = bool(t.get("residents_relocated", False))

            min_w_dist = min((abs(r - wr) + abs(c - wc) for wr, wc in water_coords), default=6)
            channel_pressure = max(0.0, (3.6 - min_w_dist) * 0.15)

            pond_relief = 0.0
            for pr, pc in pond_coords:
                d = abs(r - pr) + abs(c - pc)
                if d <= 2:
                    pond_relief += 0.36 if d == 0 else (0.24 if d == 1 else 0.13)

            neighborhood_drain_delta = 0.0
            for dr, dc in clean_drain_coords:
                d = abs(r - dr) + abs(c - dc)
                if 1 <= d <= 2:
                    neighborhood_drain_delta += 0.15 if d == 1 else 0.08
            for dr, dc in clogged_drain_coords:
                d = abs(r - dr) + abs(c - dc)
                if 1 <= d <= 2:
                    neighborhood_drain_delta -= 0.07 if d == 1 else 0.03

            elev_exposure = max(0.03, (5.95 - elev) * 0.19)
            drain_relief = drain_cap * (0.20 if clogged else 0.56) + neighborhood_drain_delta
            road_relief = 0.28 if raised else 0.0

            raw_depth = (elev_exposure + channel_pressure) * rain_factor - drain_relief - pond_relief - road_relief
            if ttype == "water":
                raw_depth = max(0.9, raw_depth + 0.65 * rain_factor)
            elif pond:
                raw_depth = max(0.0, raw_depth * 0.35)
            else:
                raw_depth = max(0.0, raw_depth)

            depth = round(float(min(2.4, raw_depth)), 2)
            depth_grid[r, c] = depth

            risk = min(1.0, max(0.0, depth / 1.25))
            if clogged:
                risk = min(1.0, risk + 0.14)
            if relocated:
                risk = risk * 0.55
            risk_grid[r, c] = round(float(risk), 3)

    return _summarize_grids_to_contract(
        data=data,
        rainfall_mm=rainfall_mm,
        depth_grid=depth_grid,
        risk_grid=risk_grid,
        source="DEMO_PLACEHOLDER",
        is_demo=True,
        model_name="Sample Heuristic Preview (Awaiting Teammate OpenVINO/ONNX Model)",
        fallback_reason=fallback_reason,
    )


def predict_flood_depth(
    city_state: Any,
    rainfall_mm: float,
    model_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Predict per-tile flood depth and risk metrics for a city state & rainfall.

    Attempts local Intel OpenVINO inference if a model file is available;
    otherwise falls back safely to DEMO_PLACEHOLDER with `is_demo=True`.
    """
    data = _normalize_city_dict(city_state)
    resolved_path, missing_reason = resolve_model_path(model_path)

    if resolved_path is None:
        return _run_demo_prediction(data, rainfall_mm, fallback_reason=missing_reason)

    try:
        return _run_openvino_inference(data, rainfall_mm, resolved_path)
    except Exception as exc:
        return _run_demo_prediction(
            data,
            rainfall_mm,
            fallback_reason=f"OpenVINO fallback: {exc}",
        )


def _build_demo_recommendations(grid: list[list[dict[str, Any]]], risk_grid: np.ndarray) -> list[str]:
    """Generate deterministic actionable suggestions based on current city vulnerabilities."""
    recs: list[str] = []

    clogged_drains = [
        (float(risk_grid[r, c]), r, c, grid[r][c]["district_id"])
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c]["tile_type"] == "drainage" and grid[r][c].get("drain_clogged")
    ]
    clogged_drains.sort(reverse=True)
    if clogged_drains:
        _, r, c, did = clogged_drains[0]
        recs.append(f"Clean clogged drain at ({r}, {c}) in {did} District (₹8L) to ease runoff.")

    empty_sites = [
        (float(risk_grid[r, c]), r, c, grid[r][c]["district_id"])
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c]["tile_type"] in ("empty", "park") and not grid[r][c].get("has_retention_pond")
    ]
    empty_sites.sort(reverse=True)
    if empty_sites:
        _, r, c, did = empty_sites[0]
        recs.append(f"Build Retention Pond at ({r}, {c}) in {did} District (₹18L) to absorb surge.")

    high_res = [
        (float(risk_grid[r, c]), r, c, grid[r][c]["district_id"], grid[r][c].get("population", 0))
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c]["tile_type"] == "residential" and not grid[r][c].get("residents_relocated")
    ]
    high_res.sort(reverse=True)
    if high_res and high_res[0][0] >= 0.48:
        _, r, c, did, pop = high_res[0]
        recs.append(f"Relocate {pop} residents at ({r}, {c}) in {did} District (₹15L) before storm.")

    high_roads = [
        (float(risk_grid[r, c]), r, c, grid[r][c]["district_id"])
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c]["tile_type"] == "road" and not grid[r][c].get("road_raised")
    ]
    high_roads.sort(reverse=True)
    if high_roads and high_roads[0][0] >= 0.45:
        _, r, c, did = high_roads[0]
        recs.append(f"Raise critical road at ({r}, {c}) in {did} District (₹12L) to keep routes open.")

    if not recs:
        recs.append("All high-priority demo flood safeguards are currently deployed.")
    return recs[:4]
