"""Tile data model for Intel Safe Bengaluru.

A :class:`Tile` stores every piece of environmental and gameplay state for a
single grid cell.  The dataclass is intentionally rich so that the future
flood-simulation and AI teammates can consume it directly without changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import settings


@dataclass
class Tile:
    """Represents one cell of the city grid.

    Attributes
    ----------
    x, y:
        Grid coordinates (column, row), zero-based.
    district:
        Name of the district this tile belongs to.
    tile_type:
        One of the ``TILE_*`` string constants from settings.
    elevation:
        Height above sea level in metres (simulated).
    drainage_capacity:
        How much water the tile can carry away per tick (simulated).
    drainage_blockage:
        0.0 (clear) .. 1.0 (fully blocked).  Cleaning drains lowers this.
    surface_permeability:
        0.0 (impermeable concrete) .. 1.0 (fully absorbent).
    population:
        Number of residents on this tile (simulated).
    water_level:
        Current flood water depth in metres (simulated).
    intervention:
        Identifier of the intervention applied, or ``None``.
    """

    x: int
    y: int
    district: str
    tile_type: str

    # Environmental / simulation properties (all simulated game data)
    elevation: float = 0.0
    drainage_capacity: float = 0.0
    drainage_blockage: float = 0.0
    surface_permeability: float = 0.5
    population: int = 0
    water_level: float = 0.0

    # Gameplay state
    intervention: Optional[str] = None

    # Visual helpers (not persisted to simulation export)
    _hover: bool = field(default=False, repr=False, compare=False)

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    @property
    def has_intervention(self) -> bool:
        return self.intervention is not None

    def apply_intervention(self, intervention_id: str) -> None:
        """Record an intervention and update simulation properties."""
        self.intervention = intervention_id

        if intervention_id == settings.INTERVENTION_CLEAN_DRAIN:
            # Clear blockage and boost drainage capacity
            self.drainage_blockage = 0.0
            self.drainage_capacity = min(self.drainage_capacity + 20.0, 100.0)

        elif intervention_id == settings.INTERVENTION_RETENTION_POND:
            # Pond absorbs water and raises permeability
            self.surface_permeability = min(self.surface_permeability + 0.4, 1.0)
            self.drainage_capacity = min(self.drainage_capacity + 15.0, 100.0)

        elif intervention_id == settings.INTERVENTION_RAISE_ROAD:
            # Higher elevation, slightly better runoff
            self.elevation += 0.5
            self.drainage_capacity = min(self.drainage_capacity + 10.0, 100.0)

        elif intervention_id == settings.INTERVENTION_RELOCATE:
            # Residents moved out -> lower population on this tile
            self.population = max(0, self.population // 4)

    def to_dict(self) -> dict:
        """Export the tile as a plain dictionary for the future simulation engine."""
        return {
            "x": self.x,
            "y": self.y,
            "district": self.district,
            "tile_type": self.tile_type,
            "elevation": self.elevation,
            "drainage_capacity": self.drainage_capacity,
            "drainage_blockage": self.drainage_blockage,
            "surface_permeability": self.surface_permeability,
            "population": self.population,
            "water_level": self.water_level,
            "intervention": self.intervention,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"Tile({self.x},{self.y} {self.tile_type} "
            f"district={self.district} interv={self.intervention})"
        )