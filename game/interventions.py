"""Intervention definitions and placement validation.

An :class:`Intervention` bundles the display metadata (name, cost, colour)
with the rule that decides whether it may be applied to a given tile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import settings
from .tile import Tile


@dataclass(frozen=True)
class Intervention:
    id: str
    name: str
    cost: int
    colour: tuple[int, int, int]
    # Short hint shown in the UI
    hint: str


# Ordered list of the four Day-1 interventions
INTERVENTIONS: list[Intervention] = [
    Intervention(
        id=settings.INTERVENTION_CLEAN_DRAIN,
        name=settings.INTERVENTION_NAMES[settings.INTERVENTION_CLEAN_DRAIN],
        cost=settings.INTERVENTION_COSTS[settings.INTERVENTION_CLEAN_DRAIN],
        colour=settings.INTERVENTION_CLEAN,
        hint="Valid only on drainage tiles.",
    ),
    Intervention(
        id=settings.INTERVENTION_RETENTION_POND,
        name=settings.INTERVENTION_NAMES[settings.INTERVENTION_RETENTION_POND],
        cost=settings.INTERVENTION_COSTS[settings.INTERVENTION_RETENTION_POND],
        colour=settings.INTERVENTION_POND,
        hint="Valid only on suitable empty land.",
    ),
    Intervention(
        id=settings.INTERVENTION_RAISE_ROAD,
        name=settings.INTERVENTION_NAMES[settings.INTERVENTION_RAISE_ROAD],
        cost=settings.INTERVENTION_COSTS[settings.INTERVENTION_RAISE_ROAD],
        colour=settings.INTERVENTION_RAISE,
        hint="Valid only on road tiles.",
    ),
    Intervention(
        id=settings.INTERVENTION_RELOCATE,
        name=settings.INTERVENTION_NAMES[settings.INTERVENTION_RELOCATE],
        cost=settings.INTERVENTION_COSTS[settings.INTERVENTION_RELOCATE],
        colour=settings.INTERVENTION_RELOCATE_COLOR,
        hint="Valid only on residential tiles.",
    ),
]


def get_intervention(intervention_id: str) -> Optional[Intervention]:
    for iv in INTERVENTIONS:
        if iv.id == intervention_id:
            return iv
    return None


def is_valid_placement(
    intervention_id: str,
    tile: Tile,
    budget_available: int,
) -> tuple[bool, str]:
    """Return ``(valid, reason)`` for placing an intervention on a tile.

    ``reason`` is a human-readable explanation used for UI feedback.
    """
    iv = get_intervention(intervention_id)
    if iv is None:
        return False, "Unknown intervention."

    # Budget check
    if budget_available < iv.cost:
        return False, "Insufficient budget."

    # Duplicate check
    if tile.has_intervention:
        return False, "Intervention already applied here."

    # Tile-type check
    allowed = settings.INTERVENTION_VALID_TILES.get(intervention_id, set())
    if tile.tile_type not in allowed:
        return False, f"Not allowed on {tile.tile_type} tiles."

    return True, "Valid placement."