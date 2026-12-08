
import time
from pathlib import Path

import numpy as np
import openvino as ov

from generate_dataset import encode_city


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "flood_cnn.xml"

FLOOD_THRESHOLD = 0.45


class FloodPredictor:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        self.core = ov.Core()

        self.compiled_model = self.core.compile_model(
            str(model_path),
            "CPU",
            {
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_NUM_THREADS": 8,
                "INFERENCE_PRECISION_HINT": "f32"
            }
        )

        self.request = (
            self.compiled_model.create_infer_request()
        )

        self.output_port = self.compiled_model.output(0)

        print("FLOODLINE AI: OpenVINO model loaded")


    def predict(self, city_state, rainfall_mm):

        start = time.perf_counter()

        rainfall_mm = float(rainfall_mm)

        if not 0 <= rainfall_mm <= 1000:
            raise ValueError(
                "Rainfall must be between 0 and 1000 mm"
            )

        if hasattr(city_state, "export_grid"):

            grid = city_state.export_grid()

        elif isinstance(city_state, dict):

            grid = city_state["grid"]

        else:

            grid = city_state

        # Use exactly the same preprocessing as training.
        # The model supports dry initial city states only.

        if any(float(tile.get("water_level", 0)) != 0 for row in grid for tile in row):
            raise ValueError("V1 requires a dry initial city")

        inputs = encode_city(
            grid,
            rainfall_mm
        )

        inputs = np.ascontiguousarray(
            inputs[np.newaxis, ...],
            dtype=np.float32
        )

        preprocess_ms = (
            time.perf_counter() - start
        ) * 1000

        inference_start = time.perf_counter()

        result = self.request.infer({0: inputs})

        depth = result[self.output_port][0, 0].copy()
        if rainfall_mm == 0:
            depth.fill(0.0)

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        if depth.shape != (15, 15):
            raise RuntimeError("Invalid model output shape")

        if not np.isfinite(depth).all():
            raise RuntimeError("Invalid model output values")

        if np.any(depth < 0):
            raise RuntimeError("Negative predicted depth")

        land = inputs[0, 6] < 0.5

        flooded = (
            (depth >= FLOOD_THRESHOLD) & land
        )

        affected_population = 0
        flooded_roads = 0
        flooded_buildings = 0
        residential_population = 0

        for y, row in enumerate(grid):

            for x, tile in enumerate(row):

                tile_type = tile["tile_type"]

                if tile_type == "house":

                    residential_population += int(
                        tile.get("population", 0)
                    )

                if not flooded[y, x]:
                    continue

                if tile_type == "road":

                    flooded_roads += 1

                if tile_type in ("house", "commercial"):

                    flooded_buildings += 1

                if tile_type == "house":

                    affected_population += int(
                        tile.get("population", 0)
                    )

        land_cells = int(land.sum())
        flooded_cells = int(flooded.sum())

        flooded_percentage = (
            flooded_cells / max(land_cells, 1) * 100
        )

        total_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "source": "Intel OpenVINO CNN",
            "rainfall_mm": rainfall_mm,
            "final_depth_grid_m": depth.tolist(),
            "flood_mask": flooded.tolist(),
            "flood_threshold_m": FLOOD_THRESHOLD,
            "summary": {
                "land_cells": land_cells,
                "flooded_cells": flooded_cells,
                "flooded_percentage": flooded_percentage,
                "max_depth_m": float(depth[land].max()),
                "mean_depth_m": float(depth[land].mean()),
                "flooded_roads": flooded_roads,
                "flooded_buildings": flooded_buildings,
                "affected_population": affected_population,
                "residential_population": residential_population,
                "resilience_score": 100 - flooded_percentage
            },
            "performance": {
                "preprocessing_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "total_ms": total_ms
            }
        }
