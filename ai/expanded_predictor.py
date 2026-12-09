"""Deployment adapter for the expanded 12-channel surrogate.

This is a separate input contract from the V1 model: it needs surface
permeability and antecedent depth, and it accepts a wet initial city.  The
encoder is imported from ``expanded.scenario.encode`` so training and the 3D
application share one implementation and one set of range checks.

If a tile cannot be encoded (for example an elevation outside the documented
range), the encoder raises.  Nothing is clipped or filled with zeros here.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = ROOT / "models" / "expanded" / "scaling_100000_best.pth"
FP32_IR = ROOT / "models" / "expanded" / "expanded_fp32.xml"
FP16_IR = ROOT / "models" / "expanded" / "expanded_fp16.xml"
ONNX_PATH = ROOT / "models" / "expanded" / "expanded.onnx"

FLOOD_THRESHOLD = 0.45
WATER_CHANNEL = 6


# --------------------------------------------------------------------------- #
# model loading and export
# --------------------------------------------------------------------------- #
def load_torch_model(checkpoint: Path | str = DEFAULT_CHECKPOINT):
    """Return (model, state, parameter_count) for an expanded checkpoint."""
    import torch

    from expanded import models

    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    arch = state["arch"]
    model = models.build(arch)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state, models.count_parameters(model)


def export_onnx(checkpoint: Path | str = DEFAULT_CHECKPOINT,
                target: Path | str = ONNX_PATH) -> Path:
    """Write an ONNX graph that matches the trained weights exactly."""
    import torch

    model, _, _ = load_torch_model(checkpoint)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 12, 15, 15, dtype=torch.float32)
    torch.onnx.export(
        model, sample, str(target), input_names=["input"], output_names=["depth"],
        opset_version=17, dynamo=False, do_constant_folding=True,
    )
    return target


def export_ir(precision: str = "FP32",
              checkpoint: Path | str = DEFAULT_CHECKPOINT) -> Path:
    """Build an OpenVINO IR from the ONNX export (never overwrites V1 files)."""
    import openvino as ov

    onnx_path = export_onnx(checkpoint)
    target = FP16_IR if precision.upper() == "FP16" else FP32_IR
    core = ov.Core()
    model = core.read_model(str(onnx_path))
    if precision.upper() == "FP16":
        ov.save_model(model, str(target), compress_to_fp16=True)
    else:
        ov.save_model(model, str(target))
    return target


# --------------------------------------------------------------------------- #
# input encoding
# --------------------------------------------------------------------------- #
def _as_grid(city_state):
    if hasattr(city_state, "export_grid"):
        return city_state.export_grid()
    if isinstance(city_state, dict) and "grid" in city_state:
        return city_state["grid"]
    return city_state


def encode_input(city_state, rainfall_mm: float) -> np.ndarray:
    """Build the (1, 12, 15, 15) float32 tensor for one scenario."""
    from expanded.scenario import encode

    grid = _as_grid(city_state)
    features = encode(grid, float(rainfall_mm))
    return np.ascontiguousarray(features[np.newaxis, ...], dtype=np.float32)


def summarize(depth: np.ndarray, grid, land: np.ndarray) -> dict:
    """Same summary contract as the V1 predictor, computed from the depths."""
    flooded = (depth >= FLOOD_THRESHOLD) & land
    flooded_roads = 0
    flooded_buildings = 0
    affected_population = 0
    residential_population = 0
    for y, row in enumerate(grid):
        for x, tile in enumerate(row):
            tile_type = tile["tile_type"]
            if tile_type == "house":
                residential_population += int(tile.get("population", 0))
            if not flooded[y, x]:
                continue
            if tile_type == "road":
                flooded_roads += 1
            if tile_type in ("house", "commercial"):
                flooded_buildings += 1
            if tile_type == "house":
                affected_population += int(tile.get("population", 0))
    land_cells = int(land.sum())
    flooded_cells = int(flooded.sum())
    return {
        "land_cells": land_cells,
        "flooded_cells": flooded_cells,
        "flooded_percentage": flooded_cells / max(land_cells, 1) * 100.0,
        "max_depth_m": float(depth[land].max()) if land_cells else 0.0,
        "mean_depth_m": float(depth[land].mean()) if land_cells else 0.0,
        "flooded_roads": flooded_roads,
        "flooded_buildings": flooded_buildings,
        "affected_population": affected_population,
        "residential_population": residential_population,
        "resilience_score": 100.0 - flooded_cells / max(land_cells, 1) * 100.0,
    }


# --------------------------------------------------------------------------- #
# deployed predictor
# --------------------------------------------------------------------------- #
class ExpandedPredictor:
    """Expanded surrogate on OpenVINO, with a PyTorch path for verification."""

    def __init__(self, device: str = "CPU", precision: str = "FP32",
                 checkpoint: Path | str = DEFAULT_CHECKPOINT,
                 threads: int = 4) -> None:
        self.device = device
        self.precision = precision.upper()
        self.checkpoint = str(checkpoint)
        self.threads = threads
        self._torch_model = None
        self._compiled = None
        self._request = None
        self._port = None

        ir = FP16_IR if self.precision == "FP16" else FP32_IR
        if not ir.exists():
            ir = export_ir(self.precision, checkpoint)
        self.ir_path = ir
        self.model_size_bytes = int(ir.stat().st_size
                                    + ir.with_suffix(".bin").stat().st_size)

        import openvino as ov

        self.core = ov.Core()
        properties = {"PERFORMANCE_HINT": "LATENCY"}
        if threads > 0:
            properties["INFERENCE_NUM_THREADS"] = int(threads)
        if self.precision == "FP16":
            properties["INFERENCE_PRECISION_HINT"] = "f16"
        self._compiled = self.core.compile_model(str(ir), device, properties)
        self._request = self._compiled.create_infer_request()
        self._port = self._compiled.output(0)
        try:
            self.device_name = self.core.get_property(device, "FULL_DEVICE_NAME")
        except Exception:
            self.device_name = device
        self.backend_name = f"Expanded AI {self.precision} ({device}, {threads}T)"
        print(f"FLOODLINE AI: expanded model loaded ({self.backend_name}, "
              f"{self.device_name})")

    # ------------------------------------------------------------------ #
    def torch_model(self):
        if self._torch_model is None:
            self._torch_model, self._state, self.parameters = load_torch_model(
                self.checkpoint)
        return self._torch_model

    def infer(self, inputs: np.ndarray) -> np.ndarray:
        result = self._request.infer({0: inputs})
        return np.asarray(result[self._port][0, 0], dtype=np.float64)

    # ------------------------------------------------------------------ #
    def predict(self, city_state, rainfall_mm):
        start = time.perf_counter()
        rainfall_mm = float(rainfall_mm)
        if not 0.0 <= rainfall_mm <= 1000.0:
            raise ValueError("Rainfall must be between 0 and 1000 mm")
        grid = _as_grid(city_state)
        inputs = encode_input(grid, rainfall_mm)
        preprocess_ms = (time.perf_counter() - start) * 1000.0

        inference_start = time.perf_counter()
        depth = self.infer(inputs)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        if depth.shape != (15, 15):
            raise RuntimeError(f"Invalid model output shape {depth.shape}")
        if not np.isfinite(depth).all():
            raise RuntimeError("Invalid model output values")
        if np.any(depth < 0):
            raise RuntimeError("Negative predicted depth")

        land = inputs[0, WATER_CHANNEL] < 0.5
        if np.any(depth[~land] != 0.0):
            raise RuntimeError("Depth on a water-body cell")
        summary = summarize(depth, grid, land)
        return {
            "source": f"Expanded CNN ({self.precision}, {self.device})",
            "rainfall_mm": rainfall_mm,
            "final_depth_grid_m": depth.tolist(),
            "flood_mask": ((depth >= FLOOD_THRESHOLD) & land).tolist(),
            "flood_threshold_m": FLOOD_THRESHOLD,
            "summary": summary,
            "performance": {
                "preprocessing_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "total_ms": (time.perf_counter() - start) * 1000.0,
            },
        }
