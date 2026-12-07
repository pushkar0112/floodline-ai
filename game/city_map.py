"""City map generation and management for Intel Safe Bengaluru.

Builds a deterministic 15 x 15 tile grid divided into three districts and
populated with logically connected roads, buildings, parks, lakes and drains.
"""

from __future__ import annotations

import random
from typing import List, Optional

from . import settings
from .tile import Tile
from .districts import DISTRICTS


class CityMap:
    """Owns the 2-D grid of :class:`Tile` objects."""

    def __init__(self, seed: int = 42) -> None:
        self.size: int = settings.GRID_SIZE
        self.seed: int = seed
        self.rng: random.Random = random.Random(seed)
        self.tiles: List[List[Tile]] = []
        self._build()

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        """Generate the full grid."""
        self.tiles = []
        for y in range(self.size):
            row: List[Tile] = []
            for x in range(self.size):
                tile = self._create_tile(x, y)
                row.append(tile)
            self.tiles.append(row)

    def _district_for(self, x: int, y: int) -> str:
        """Assign a district based on position (Bengaluru-inspired layout)."""
        # Residential: north-west quadrant
        if x < 7 and y < 7:
            return settings.DISTRICT_RESIDENTIAL_NAME
        # Commercial: north-east and central band
        if x >= 7 and y < 9:
            return settings.DISTRICT_COMMERCIAL_NAME
        # Lake & Green: southern band and far west strip
        if y >= 9:
            return settings.DISTRICT_LAKE_GREEN_NAME
        if x < 3 and y >= 7:
            return settings.DISTRICT_LAKE_GREEN_NAME
        # Central commercial fallback
        return settings.DISTRICT_COMMERCIAL_NAME

    def _is_road(self, x: int, y: int) -> bool:
        """Decide whether a tile is a road for natural connectivity."""
        # Main horizontal arterial road
        if y == 7:
            return True
        # Main vertical arterial road
        if x == 7:
            return True
        # Secondary horizontal roads
        if y in (3, 11) and x not in (7,):
            return True
        # Secondary vertical roads
        if x in (3, 11) and y not in (7,):
            return True
        # Small connectors in residential block
        if x == 5 and y in (1, 2, 4, 5):
            return True
        return False

    def _create_tile(self, x: int, y: int) -> Tile:
        district = self._district_for(x, y)
        is_road = self._is_road(x, y)

        if is_road:
            tile_type = settings.TILE_ROAD
        elif district == settings.DISTRICT_LAKE_GREEN_NAME:
            tile_type = self._green_tile_type(x, y)
        elif district == settings.DISTRICT_COMMERCIAL_NAME:
            tile_type = self._commercial_tile_type(x, y)
        else:
            tile_type = self._residential_tile_type(x, y)

        # Elevation: gentle slope, lower near lakes (south)
        base_elev = 2.0 + (self.size - y) * 0.15 + (x % 3) * 0.1
        if district == settings.DISTRICT_LAKE_GREEN_NAME:
            base_elev -= 0.4
        elevation = round(base_elev, 2)

        # Drainage capacity
        if tile_type == settings.TILE_DRAIN:
            drainage_cap = 60.0
        elif tile_type == settings.TILE_ROAD:
            drainage_cap = 20.0
        elif tile_type == settings.TILE_LAKE:
            drainage_cap = 80.0
        else:
            drainage_cap = 30.0

        # Permeability
        if tile_type in (settings.TILE_PARK, settings.TILE_LAKE):
            perm = 0.9
        elif tile_type == settings.TILE_HOUSE:
            perm = 0.35
        elif tile_type == settings.TILE_COMMERCIAL:
            perm = 0.15
        elif tile_type == settings.TILE_ROAD:
            perm = 0.05
        elif tile_type == settings.TILE_EMPTY:
            perm = 0.5
        else:
            perm = 0.4

        # Blockage: drains can be blocked; others low
        if tile_type == settings.TILE_DRAIN:
            blockage = round(self.rng.uniform(0.2, 0.7), 2)
        else:
            blockage = round(self.rng.uniform(0.0, 0.15), 2)

        # Population
        if tile_type == settings.TILE_HOUSE:
            population = self.rng.randint(80, 260)
        elif tile_type == settings.TILE_COMMERCIAL:
            population = self.rng.randint(20, 80)
        elif tile_type == settings.TILE_ROAD:
            population = 0
        else:
            population = 0

        tile = Tile(
            x=x,
            y=y,
            district=district,
            tile_type=tile_type,
            elevation=elevation,
            drainage_capacity=drainage_cap,
            drainage_blockage=blockage,
            surface_permeability=perm,
            population=population,
            water_level=0.0,
        )
        return tile

    def _green_tile_type(self, x: int, y: int) -> str:
        # Lakes in the south-east corner
        if x >= 10 and y >= 11:
            return settings.TILE_LAKE
        if x >= 9 and y >= 12:
            return settings.TILE_LAKE
        # Drains near water bodies
        if self.rng.random() < 0.15:
            return settings.TILE_DRAIN
        # Parks scattered
        if (x + y) % 3 == 0:
            return settings.TILE_PARK
        # Empty construction land
        if self.rng.random() < 0.25:
            return settings.TILE_EMPTY
        return settings.TILE_PARK

    def _commercial_tile_type(self, x: int, y: int) -> str:
        if self.rng.random() < 0.2:
            return settings.TILE_DRAIN
        if self.rng.random() < 0.6:
            return settings.TILE_COMMERCIAL
        if self.rng.random() < 0.5:
            return settings.TILE_EMPTY
        return settings.TILE_COMMERCIAL

    def _residential_tile_type(self, x: int, y: int) -> str:
        if self.rng.random() < 0.2:
            return settings.TILE_DRAIN
        if self.rng.random() < 0.65:
            return settings.TILE_HOUSE
        if self.rng.random() < 0.4:
            return settings.TILE_EMPTY
        return settings.TILE_HOUSE

    # ------------------------------------------------------------------ #
    # Access helpers
    # ------------------------------------------------------------------ #
    def get_tile(self, x: int, y: int) -> Optional[Tile]:
        if 0 <= x < self.size and 0 <= y < self.size:
            return self.tiles[y][x]
        return None

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def reset(self) -> None:
        """Regenerate the city from scratch."""
        self.rng = random.Random(self.seed)
        self._build()

    def export_grid(self) -> List[List[dict]]:
        """Export the whole grid as structured data for the future simulation.

        Returns a list of rows, each a list of tile dictionaries (see
        :meth:`Tile.to_dict`).  This is the hand-off point for the teammate's
        flood-simulation / AI engine.
        """
        return [[tile.to_dict() for tile in row] for row in self.tiles]

    def count_interventions(self) -> int:
        total = 0
        for row in self.tiles:
            for t in row:
                if t.has_intervention:
                    total += 1
        return total

    def total_population(self) -> int:
        return sum(t.population for row in self.tiles for t in row)