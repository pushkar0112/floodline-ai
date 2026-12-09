"""Shared geometry constants and the terrain height field.

One simulation tile is two world units wide.  Terrain elevation and flood
depth use the same fixed vertical exaggeration so the two stay comparable:
``ELEV_SCALE`` world units per metre.  The value is written in the HUD.
"""

from __future__ import annotations

import math

import numpy as np

SIZE = 15
TILE = 2.0
SPAN = SIZE * TILE
ELEV_SCALE = 1.6
DEPTH_SCALE = 1.6  # same exaggeration as elevation: honest relative heights
BASE_ELEVATION = 2.0


def tile_center(x: float, y: float) -> tuple[float, float]:
    """World position of a (fractional) tile coordinate."""
    return ((x + 0.5) * TILE - SPAN * 0.5, (y + 0.5) * TILE - SPAN * 0.5)


def world_to_grid(wx: float, wy: float) -> tuple[float, float]:
    return (wx + SPAN * 0.5) / TILE - 0.5, (wy + SPAN * 0.5) / TILE - 0.5


class TerrainField:
    """Continuous height field derived from the simulation tiles.

    Elevation is bilinearly interpolated between tile centres, lakes are
    carved into a shallow basin and a small deterministic ripple breaks up the
    flat grid so the city never reads as a checkerboard.
    """

    def __init__(self, city) -> None:
        self.elevation = np.array(
            [[float(t.elevation) for t in row] for row in city.tiles],
            dtype=np.float64,
        )
        self.lake = np.array(
            [[t.tile_type == "lake" for t in row] for row in city.tiles],
            dtype=np.float64,
        )
        self.road = np.array(
            [[t.tile_type == "road" for t in row] for row in city.tiles],
            dtype=np.float64,
        )
        self._lake_level = None

    # ------------------------------------------------------------------ #
    def _bilinear(self, field: np.ndarray, fx: float, fy: np.float64) -> float:
        fx = max(-0.499, min(SIZE - 0.501, fx))
        fy = max(-0.499, min(SIZE - 0.501, fy))
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        tx = fx - x0
        ty = fy - y0
        x1 = min(x0 + 1, SIZE - 1)
        y1 = min(y0 + 1, SIZE - 1)
        a = field[y0, x0] * (1 - tx) + field[y0, x1] * tx
        b = field[y1, x0] * (1 - tx) + field[y1, x1] * tx
        return float(a * (1 - ty) + b * ty)

    def _noise(self, wx: float, wy: float) -> float:
        return (
            0.075 * math.sin(wx * 0.42 + 0.7) * math.cos(wy * 0.51 - 0.4)
            + 0.035 * math.sin(wx * 1.13 + 1.9) * math.sin(wy * 0.97 + 0.3)
        )

    # ------------------------------------------------------------------ #
    def height_grid(self, fx: float, fy: float) -> float:
        elev = self._bilinear(self.elevation, fx, fy)
        wx, wy = tile_center(fx, fy)
        z = (elev - BASE_ELEVATION) * ELEV_SCALE
        z += self._noise(wx, wy)
        lake = self._bilinear(self.lake, fx, fy)
        if lake > 0.001:
            z -= 1.25 * (lake ** 1.3)
        return z

    def height_world(self, wx: float, wy: float) -> float:
        fx, fy = world_to_grid(wx, wy)
        return self.height_grid(fx, fy)

    def pad_height(self, x: int, y: int) -> float:
        return self.height_grid(float(x), float(y))

    # ------------------------------------------------------------------ #
    @property
    def lake_level(self) -> float:
        if self._lake_level is None:
            cells = [
                (x, y)
                for y in range(SIZE)
                for x in range(SIZE)
                if self.lake[y][x] > 0.5
            ]
            if not cells:
                self._lake_level = -100.0
            else:
                bed = sum(self.height_grid(x, y) for x, y in cells) / len(cells)
                self._lake_level = bed + 0.62
        return self._lake_level
