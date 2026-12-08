"""District definitions for Intel Safe Bengaluru.

Each district has a display name, a subtle background tint and a short
description.  The city map assigns every tile to one of these districts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from . import settings


@dataclass(frozen=True)
class District:
    name: str
    tint: tuple[int, int, int]
    description: str


DISTRICTS: Final[dict[str, District]] = {
    settings.DISTRICT_RESIDENTIAL_NAME: District(
        name=settings.DISTRICT_RESIDENTIAL_NAME,
        tint=settings.DISTRICT_RESIDENTIAL,
        description="Dense housing with moderate drainage. High population, "
                    "vulnerable to flash floods.",
    ),
    settings.DISTRICT_COMMERCIAL_NAME: District(
        name=settings.DISTRICT_COMMERCIAL_NAME,
        tint=settings.DISTRICT_COMMERCIAL,
        description="Roads, commercial buildings and high concrete coverage. "
                    "Low permeability, high runoff.",
    ),
    settings.DISTRICT_LAKE_GREEN_NAME: District(
        name=settings.DISTRICT_LAKE_GREEN_NAME,
        tint=settings.DISTRICT_LAKE_GREEN,
        description="Parks, lakes, vegetation and natural water absorption. "
                    "Best natural flood buffer.",
    ),
}

# Convenience list in a stable order
DISTRICT_ORDER: Final[list[str]] = [
    settings.DISTRICT_RESIDENTIAL_NAME,
    settings.DISTRICT_COMMERCIAL_NAME,
    settings.DISTRICT_LAKE_GREEN_NAME,
]