"""Bellandur real-data scene.

Builds a 15 x 15 tile grid from the bundled OpenStreetMap snapshot and the
Mapzen terrarium elevation tile.  Heights are estimated and normalised to the
simulator's elevation range; buildings without a height tag get an estimated
height from their level count.  No flood model is run on this grid.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from game import settings
from game.tile import Tile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "real_world" / "bellandur_v1"


class BellandurCity:
    """A city built from real Bellandur data, shaped like CityMap."""

    def __init__(self, seed: int = 42) -> None:
        self.size = settings.GRID_SIZE
        self.seed = seed
        self.rng = random.Random(seed)
        self.tiles: list[list[Tile]] = []
        self.label = "Bellandur (real OSM + terrarium, estimated heights)"
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        nodes = self._load_nodes()
        ways = self._load_ways()
        elev = self._load_elevation()
        # tile type grid
        grid = [[None for _ in range(self.size)] for _ in range(self.size)]
        population = [[0 for _ in range(self.size)] for _ in range(self.size)]
        for way in ways:
            tag = way["tags"]
            kind = self._classify(tag)
            if kind is None:
                continue
            pts = [nodes[nid] for nid in way["nodes"] if nid in nodes]
            if len(pts) < 2:
                continue
            # rasterise way into tiles
            for lat, lon in pts:
                x, y = self._ll_to_tile(lat, lon)
                if 0 <= x < self.size and 0 <= y < self.size:
                    if grid[y][x] is None or self._priority(kind) > self._priority(grid[y][x]):
                        grid[y][x] = kind
            # population estimate for buildings
            if kind in (settings.TILE_HOUSE, settings.TILE_COMMERCIAL):
                levels = self._levels(tag)
                pop = 60 * levels if kind == settings.TILE_COMMERCIAL else 40 * levels
                for lat, lon in pts:
                    x, y = self._ll_to_tile(lat, lon)
                    if 0 <= x < self.size and 0 <= y < self.size:
                        population[y][x] += pop // 4

        # elevation per tile (mean of terrarium block)
        elev_tile = self._tile_elevation(elev)

        self.tiles = []
        for y in range(self.size):
            row = []
            for x in range(self.size):
                kind = grid[y][x]
                if kind is None:
                    kind = settings.TILE_EMPTY
                elev_m = float(elev_tile[y][x])
                tile = Tile(
                    x=x, y=y, district="Bellandur", tile_type=kind,
                    elevation=elev_m, drainage_capacity=self._drainage(kind),
                    drainage_blockage=0.2, surface_permeability=self._perm(kind),
                    population=min(population[y][x], 400), water_level=0.0,
                )
                row.append(tile)
            self.tiles.append(row)

    # ------------------------------------------------------------------ #
    def _load_nodes(self) -> dict[int, tuple[float, float]]:
        tree = ET.parse(RAW / "map.osm")
        root = tree.getroot()
        out = {}
        for node in root.findall("node"):
            out[int(node.get("id"))] = (float(node.get("lat")), float(node.get("lon")))
        return out

    def _load_ways(self) -> list[dict]:
        tree = ET.parse(RAW / "map.osm")
        root = tree.getroot()
        out = []
        for way in root.findall("way"):
            nodes = [int(nd.get("ref")) for nd in way.findall("nd")]
            tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
            out.append({"nodes": nodes, "tags": tags})
        return out

    def _classify(self, tags: dict) -> str | None:
        if "building" in tags:
            b = tags.get("building", "")
            if b in ("apartments", "commercial", "retail", "office", "hotel"):
                return settings.TILE_COMMERCIAL
            return settings.TILE_HOUSE
        if "highway" in tags:
            return settings.TILE_ROAD
        if tags.get("natural") == "water" or tags.get("waterway"):
            return settings.TILE_LAKE
        if tags.get("leisure") in ("park", "garden", "playground", "sports_centre"):
            return settings.TILE_PARK
        if tags.get("waterway") == "drain":
            return settings.TILE_DRAIN
        if tags.get("landuse") in ("residential", "commercial"):
            return settings.TILE_EMPTY
        return None

    def _priority(self, kind: str | None) -> int:
        order = {settings.TILE_LAKE: 5, settings.TILE_ROAD: 4,
                 settings.TILE_COMMERCIAL: 3, settings.TILE_HOUSE: 2,
                 settings.TILE_PARK: 1, settings.TILE_DRAIN: 1,
                 settings.TILE_EMPTY: 0}
        return order.get(kind, 0)

    def _levels(self, tags: dict) -> int:
        try:
            return int(float(tags.get("building:levels", "4")))
        except (TypeError, ValueError):
            try:
                h = float(tags.get("height", "12"))
                return max(1, int(h / 3.0))
            except (TypeError, ValueError):
                return 4

    def _load_elevation(self) -> np.ndarray:
        img = Image.open(RAW / "terrain_13_5863_3799.png").convert("RGB")
        arr = np.asarray(img, dtype=np.float64)
        # terrarium decode
        elev = arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0 - 32768.0
        return elev

    def _tile_elevation(self, elev: np.ndarray) -> np.ndarray:
        h, w = elev.shape
        out = np.zeros((self.size, self.size), dtype=np.float64)
        bh = h // self.size
        bw = w // self.size
        for y in range(self.size):
            for x in range(self.size):
                block = elev[y * bh:(y + 1) * bh, x * bw:(x + 1) * bw]
                out[y, x] = float(np.mean(block))
        # normalise to simulator elevation range 2.0..4.0
        mn, mx = float(out.min()), float(out.max())
        if mx - mn < 1e-6:
            return np.full_like(out, 2.5)
        norm = (out - mn) / (mx - mn)
        return 2.0 + norm * 2.0

    def _ll_to_tile(self, lat: float, lon: float) -> tuple[int, int]:
        # bbox from manifest
        minlat, minlon, maxlat, maxlon = 12.922577, 77.660511, 12.931423, 77.669489
        fx = (lon - minlon) / (maxlon - minlon)
        fy = (maxlat - lat) / (maxlat - minlat)
        x = int(fx * self.size)
        y = int(fy * self.size)
        return x, y

    def _drainage(self, kind: str) -> float:
        return {"road": 20.0, "lake": 80.0, "drain": 60.0}.get(kind, 30.0)

    def _perm(self, kind: str) -> float:
        return {"park": 0.9, "lake": 0.9, "house": 0.35,
                "commercial": 0.15, "road": 0.05, "empty": 0.5}.get(kind, 0.4)

    def export_grid(self):
        return [[t.to_dict() for t in row] for row in self.tiles]

    def get_tile(self, x, y):
        if 0 <= x < self.size and 0 <= y < self.size:
            return self.tiles[y][x]
        return None

    def count_interventions(self) -> int:
        return sum(1 for row in self.tiles for t in row if t.has_intervention)


class BellandurPredictor:
    backend_name = "Bellandur (no model)"

    def __init__(self):
        self.threads = 0
        print("FLOODLINE AI: Bellandur mode - no flood model run")

    def predict(self, city_state, rainfall_mm):
        import time
        start = time.perf_counter()
        rainfall_mm = float(rainfall_mm)
        if hasattr(city_state, "export_grid"):
            grid = city_state.export_grid()
        else:
            grid = city_state
        size = len(grid)
        depth = [[0.0] * size for _ in range(size)]
        land = [[tile["tile_type"] != "lake" for tile in row] for row in grid]
        land_cells = sum(sum(1 for v in row if v) for row in land)
        total_ms = (time.perf_counter() - start) * 1000
        return {
            "source": "Bellandur (estimated terrain, no flood model)",
            "rainfall_mm": rainfall_mm,
            "final_depth_grid_m": depth,
            "flood_mask": [[False] * size for _ in range(size)],
            "flood_threshold_m": 0.45,
            "summary": {
                "land_cells": land_cells,
                "flooded_cells": 0,
                "flooded_percentage": 0.0,
                "max_depth_m": 0.0,
                "mean_depth_m": 0.0,
                "flooded_roads": 0,
                "flooded_buildings": 0,
                "affected_population": 0,
                "residential_population": sum(t.get("population", 0) for row in grid for t in row if t["tile_type"] == "house"),
                "resilience_score": 100.0,
            },
            "performance": {"preprocessing_ms": 0.0, "inference_ms": total_ms, "total_ms": total_ms},
        }
