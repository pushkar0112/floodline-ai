"""Versioned V2.1 11-channel CNN flood predictor with Main AI contract adapter.

Flow:
    Main CityState -> city_state_to_reference_grid() -> encode_city_v2_1()
                   -> V2.1 CNN (OpenVINO IR / ONNX / PyTorch) -> Main contract

Does not modify legacy `ai/inference.py` or its 10-channel V1 contract.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Optional
import numpy as np

try:
    import openvino as ov  # type: ignore[import-not-found]
except ImportError:
    ov = None

from ai.encoding_v2_1 import encode_city_v2_1
from ai.inference import classify_risk_level, validate_prediction_output
from simulation.schema_adapter import city_state_to_reference_grid

MODELS_V2_1_DIR = Path(__file__).resolve().parent / "models" / "v2_1"
DEFAULT_OV_V2_1_PATH = MODELS_V2_1_DIR / "flood_cnn_v2_1.xml"
DEFAULT_ONNX_V2_1_PATH = MODELS_V2_1_DIR / "flood_cnn_v2_1.onnx"
DEFAULT_PTH_V2_1_PATH = MODELS_V2_1_DIR / "flood_cnn_v2_1_best.pth"

FLOOD_THRESHOLD_M = 0.45
BACKEND_SOURCES = {
    "openvino": "OPENVINO_V2_1",
    "onnx": "ONNX_V2_1",
    "pytorch": "PYTORCH_V2_1",
}
_PREDICTOR_CACHE: dict[tuple[str, str], "FloodPredictorV2_1"] = {}


def _default_path_for_backend(backend: str) -> Path:
    if backend == "openvino":
        return DEFAULT_OV_V2_1_PATH
    if backend == "onnx":
        return DEFAULT_ONNX_V2_1_PATH
    if backend == "pytorch":
        return DEFAULT_PTH_V2_1_PATH
    raise ValueError(f"Unsupported backend {backend!r}; expected 'openvino', 'onnx', or 'pytorch'")


def _is_reference_grid(city_state: Any) -> bool:
    if not isinstance(city_state, (list, tuple)) or len(city_state) != 15:
        return False
    first = city_state[0]
    if not isinstance(first, (list, tuple)) or len(first) != 15:
        return False
    cell = first[0]
    return isinstance(cell, dict) and "elevation" in cell and "tile_type" in cell


def _extract_main_and_reference_grids(
    city_state: Any,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Return `(main_metadata_grid, reference_grid, district_entries)` without mutating source."""
    if _is_reference_grid(city_state):
        ref_grid = city_state
        districts = [
            {"id": d_id}
            for d_id in sorted({str(t.get("district", "Unassigned")) for row in ref_grid for t in row})
        ]
        return ref_grid, ref_grid, districts

    ref_grid = city_state_to_reference_grid(city_state)
    if isinstance(city_state, dict):
        raw_districts = city_state.get("districts")
    else:
        raw_districts = getattr(city_state, "districts", None)

    districts: list[dict[str, Any]] = []
    if isinstance(raw_districts, (list, tuple)) and raw_districts:
        for d in raw_districts:
            did = d["id"] if isinstance(d, dict) else getattr(d, "id")
            rs = d["row_start"] if isinstance(d, dict) else getattr(d, "row_start")
            re = d["row_end"] if isinstance(d, dict) else getattr(d, "row_end")
            districts.append({"id": str(did), "row_start": int(rs), "row_end": int(re)})
    else:
        districts = [
            {"id": "NORTH", "row_start": 0, "row_end": 4},
            {"id": "CENTRAL", "row_start": 5, "row_end": 9},
            {"id": "SOUTH", "row_start": 10, "row_end": 14},
        ]

    return ref_grid, ref_grid, districts


def _build_v2_1_recommendations(grid: list[list[dict[str, Any]]], risk_grid: np.ndarray) -> list[str]:
    """Build deterministic recommendations from V2.1 risk map and tile eligibility."""
    recs: list[str] = []

    clogged_drains = [
        (float(risk_grid[r, c]), r, c, str(grid[r][c].get("district_id", grid[r][c].get("district", ""))))
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("drain_clogged", False)
    ]
    clogged_drains.sort(reverse=True)
    if clogged_drains:
        _, r, c, did = clogged_drains[0]
        recs.append(f"Clean clogged drain at ({r}, {c}) in {did} District (₹8L) to restore capacity.")

    pond_sites = [
        (float(risk_grid[r, c]), r, c, str(grid[r][c].get("district_id", grid[r][c].get("district", ""))))
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("original_tile_type", grid[r][c].get("tile_type")) in ("empty", "park")
        and not grid[r][c].get("has_retention_pond", False)
        and grid[r][c].get("intervention") != "retention_pond"
    ]
    pond_sites.sort(reverse=True)
    if pond_sites:
        _, r, c, did = pond_sites[0]
        recs.append(f"Build Retention Pond at ({r}, {c}) in {did} District (₹18L) to absorb surge.")

    res_sites = [
        (
            float(risk_grid[r, c]),
            r,
            c,
            str(grid[r][c].get("district_id", grid[r][c].get("district", ""))),
            int(grid[r][c].get("population", 0)),
        )
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("original_tile_type", grid[r][c].get("tile_type")) in ("residential", "house")
        and not grid[r][c].get("residents_relocated", False)
    ]
    res_sites.sort(reverse=True)
    if res_sites and res_sites[0][0] >= 0.36:
        _, r, c, did, pop = res_sites[0]
        recs.append(f"Relocate {pop} residents at ({r}, {c}) in {did} District (₹15L) before storm.")

    roads = [
        (float(risk_grid[r, c]), r, c, str(grid[r][c].get("district_id", grid[r][c].get("district", ""))))
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("original_tile_type", grid[r][c].get("tile_type")) == "road"
        and not grid[r][c].get("road_raised", False)
        and grid[r][c].get("intervention") != "raise_road"
    ]
    roads.sort(reverse=True)
    if roads and roads[0][0] >= 0.36:
        _, r, c, did = roads[0]
        recs.append(f"Raise critical road at ({r}, {c}) in {did} District (₹12L) to maintain corridors.")

    if not recs:
        recs.append("All high-priority flood safeguards are already deployed.")
    return recs[:4]


class FloodPredictorV2_1:
    """11-channel CNN V2.1 predictor supporting OpenVINO (primary), ONNX, and PyTorch."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        backend: str = "openvino",
    ) -> None:
        self.backend = backend.strip().lower()
        if self.backend not in BACKEND_SOURCES:
            raise ValueError(f"Unsupported backend {backend!r}")

        self.model_path = Path(model_path) if model_path is not None else _default_path_for_backend(self.backend)
        self.source = BACKEND_SOURCES[self.backend]

        self._ov_request = None
        self._ov_output_port = None
        self._ort_session = None
        self._ort_input_name = None
        self._torch_model = None
        self._torch = None

        if self.backend == "openvino":
            if ov is None:
                raise ImportError("OpenVINO runtime ('openvino') is required for OpenVINO V2.1 inference")
            bin_path = self.model_path.with_suffix(".bin")
            if not self.model_path.exists() or not bin_path.exists():
                raise FileNotFoundError(f"Missing OpenVINO V2.1 IR pair at {self.model_path}")
            core = ov.Core()
            compiled = core.compile_model(
                str(self.model_path),
                "CPU",
                {
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_NUM_THREADS": min(8, os.cpu_count() or 4),
                    "INFERENCE_PRECISION_HINT": "f32",
                },
            )
            self._ov_request = compiled.create_infer_request()
            self._ov_output_port = compiled.output(0)
            self.model_name = f"Intel OpenVINO CNN V2.1 ({self.model_path.name})"
        elif self.backend == "onnx":
            import onnxruntime as ort

            if not self.model_path.exists():
                raise FileNotFoundError(f"Missing ONNX V2.1 model at {self.model_path}")
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.model_name = f"ONNX Runtime CNN V2.1 ({self.model_path.name})"
        else:
            import torch
            from ai.flood_cnn_v2_1 import FloodCNNv2_1

            if not self.model_path.exists():
                raise FileNotFoundError(f"Missing PyTorch V2.1 checkpoint at {self.model_path}")
            model = FloodCNNv2_1()
            state = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self._torch = torch
            self._torch_model = model
            self.model_name = f"PyTorch CPU CNN V2.1 ({self.model_path.name})"

    def _run_backend_raw(self, inputs: np.ndarray) -> Any:
        if self.backend == "openvino":
            res = self._ov_request.infer({0: inputs})
            return res[self._ov_output_port]
        if self.backend == "onnx":
            return self._ort_session.run(None, {self._ort_input_name: inputs})[0]
        assert self._torch is not None and self._torch_model is not None
        with self._torch.no_grad():
            return self._torch_model(self._torch.from_numpy(inputs)).cpu().numpy()

    @staticmethod
    def _validate_raw_depth(raw_output: Any, lake_mask: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_output)
        if not np.issubdtype(arr.dtype, np.floating):
            raise RuntimeError(f"Invalid V2.1 output dtype: {arr.dtype}")
        if arr.shape != (1, 1, 15, 15):
            raise RuntimeError(f"Invalid V2.1 output shape: {arr.shape}")
        depth = arr[0, 0].astype(np.float32, copy=True)
        if not np.isfinite(depth).all():
            raise RuntimeError("Invalid V2.1 output values (non-finite)")
        if np.any(depth < 0.0):
            raise RuntimeError("Negative V2.1 predicted depth")
        if np.any(depth[lake_mask] != 0.0):
            raise RuntimeError("Non-zero V2.1 prediction on water/lake cells")
        return depth

    def predict(self, city_state: Any, rainfall_mm: float) -> dict[str, Any]:
        """Run V2.1 inference and return a dict matching Main's AI prediction contract."""
        t0 = time.perf_counter()
        meta_grid, ref_grid, districts = _extract_main_and_reference_grids(city_state)

        encoded = encode_city_v2_1(ref_grid, rainfall_mm)
        if encoded.shape != (11, 15, 15) or encoded.dtype != np.float32:
            raise RuntimeError(f"Invalid V2.1 encoded input: {encoded.shape} {encoded.dtype}")
        if not np.all(encoded[5] == 0.0):
            raise RuntimeError("V2.1 contract violation: channel 5 must be zero")

        inputs = np.ascontiguousarray(encoded[np.newaxis, ...], dtype=np.float32)
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        inf_t0 = time.perf_counter()
        raw_output = self._run_backend_raw(inputs)
        lake_mask = encoded[6] >= 0.5
        depth_grid = self._validate_raw_depth(raw_output, lake_mask)
        if float(rainfall_mm) == 0.0:
            depth_grid.fill(0.0)
        inference_ms = (time.perf_counter() - inf_t0) * 1000.0

        land_mask = ~lake_mask
        risk_grid = np.clip(depth_grid / 1.25, 0.0, 1.0).astype(np.float32)
        flooded_mask = (depth_grid >= FLOOD_THRESHOLD_M) & land_mask

        vulnerable_candidates: list[dict[str, Any]] = []
        flooded_roads = 0
        flooded_buildings = 0
        affected_population = 0
        residential_population = 0

        for r in range(15):
            for c in range(15):
                t = meta_grid[r][c]
                orig_type = str(t.get("original_tile_type", t.get("tile_type", "empty")))
                relocated = bool(t.get("residents_relocated", False))
                pop = int(t.get("population", 0))
                depth_val = float(depth_grid[r, c])
                risk_val = float(risk_grid[r, c])

                if orig_type in ("residential", "house") and not relocated:
                    residential_population += pop
                if flooded_mask[r, c]:
                    if orig_type == "road":
                        flooded_roads += 1
                    if orig_type in ("residential", "house", "commercial"):
                        flooded_buildings += 1
                    if orig_type in ("residential", "house") and not relocated:
                        affected_population += pop

                if orig_type in ("residential", "house", "road", "drainage", "drain") and risk_val >= 0.36:
                    vulnerable_candidates.append(
                        {
                            "row": r,
                            "col": c,
                            "district_id": str(t.get("district_id", t.get("district", ""))),
                            "tile_type": orig_type,
                            "predicted_depth_m": round(depth_val, 2),
                            "risk_score": round(risk_val, 2),
                            "population_at_risk": 0 if relocated else pop,
                        }
                    )

        district_risks: dict[str, dict[str, Any]] = {}
        for d in districts:
            did = d["id"]
            rs = d.get("row_start")
            re = d.get("row_end")
            if rs is not None and re is not None:
                coords = [(r, c) for r in range(rs, re + 1) for c in range(15)]
            else:
                coords = [
                    (r, c)
                    for r in range(15)
                    for c in range(15)
                    if str(meta_grid[r][c].get("district_id", meta_grid[r][c].get("district"))) == did
                ]
            land_risks = [float(risk_grid[r, c]) for r, c in coords if not lake_mask[r, c]]
            land_depths = [float(depth_grid[r, c]) for r, c in coords if not lake_mask[r, c]]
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
            key=lambda item: (item["risk_score"], item["population_at_risk"], item["predicted_depth_m"]),
            reverse=True,
        )

        land_cells = int(land_mask.sum())
        flooded_cells = int(flooded_mask.sum())
        flooded_pct = flooded_cells / max(1, land_cells) * 100.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        result: dict[str, Any] = {
            "source": self.source,
            "is_demo": False,
            "model_name": self.model_name,
            "fallback_reason": None,
            "rainfall_mm": float(rainfall_mm),
            "depth_grid_m": depth_grid,
            "risk_grid": risk_grid,
            "district_risks": district_risks,
            "vulnerable_locations": vulnerable_candidates[:5],
            "recommendations": _build_v2_1_recommendations(meta_grid, risk_grid),
            # Additional Reference/diagnostics compatibility fields
            "final_depth_grid_m": depth_grid.tolist(),
            "flood_mask": flooded_mask.tolist(),
            "flood_threshold_m": FLOOD_THRESHOLD_M,
            "summary": {
                "land_cells": land_cells,
                "flooded_cells": flooded_cells,
                "flooded_percentage": flooded_pct,
                "max_depth_m": float(depth_grid[land_mask].max()) if land_cells else 0.0,
                "mean_depth_m": float(depth_grid[land_mask].mean()) if land_cells else 0.0,
                "flooded_roads": flooded_roads,
                "flooded_buildings": flooded_buildings,
                "affected_population": affected_population,
                "residential_population": residential_population,
                "resilience_score": 100.0 - flooded_pct,
            },
            "performance": {
                "preprocessing_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "total_ms": total_ms,
            },
        }
        if {"NORTH", "CENTRAL", "SOUTH"}.issubset(district_risks.keys()):
            ok, reason = validate_prediction_output(result, grid_size=15)
            if not ok:
                raise RuntimeError(f"V2.1 contract validation failed: {reason}")
        return result


def get_predictor_v2_1(
    model_path: Optional[str | Path] = None,
    backend: str = "openvino",
) -> FloodPredictorV2_1:
    """Return a cached FloodPredictorV2_1 instance per `(backend, model_path)`."""
    resolved = str((Path(model_path) if model_path is not None else _default_path_for_backend(backend)).resolve())
    key = (backend.strip().lower(), resolved)
    if key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[key] = FloodPredictorV2_1(model_path=model_path, backend=backend)
    return _PREDICTOR_CACHE[key]


def predict_flood_depth_v2_1(
    city_state: Any,
    rainfall_mm: float,
    model_path: Optional[str | Path] = None,
    backend: str = "openvino",
) -> dict[str, Any]:
    """Main AI contract adapter backed by CNN V2.1."""
    predictor = get_predictor_v2_1(model_path=model_path, backend=backend)
    return predictor.predict(city_state, rainfall_mm)
