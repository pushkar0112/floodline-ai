"""Global settings, constants and colour palette for Intel Safe Bengaluru.

This module centralises every tunable value so that the rest of the
codebase stays free of magic numbers.  All colours are defined as
``(R, G, B)`` tuples and all sizes are in pixels unless stated otherwise.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Window / display
# ---------------------------------------------------------------------------
WINDOW_WIDTH: Final[int] = 1280
WINDOW_HEIGHT: Final[int] = 800
FPS_TARGET: Final[int] = 60
TITLE: Final[str] = "Intel Safe Bengaluru"

# ---------------------------------------------------------------------------
# Grid layout
# ---------------------------------------------------------------------------
GRID_SIZE: Final[int] = 15  # 15 x 15 tiles
TILE_SIZE: Final[int] = 40  # pixels per tile

# Derived grid pixel dimensions
GRID_PIXEL_WIDTH: Final[int] = GRID_SIZE * TILE_SIZE   # 600
GRID_PIXEL_HEIGHT: Final[int] = GRID_SIZE * TILE_SIZE  # 600

# ---------------------------------------------------------------------------
# Panel sizes (pixels)
# ---------------------------------------------------------------------------
TOP_BAR_HEIGHT: Final[int] = 56
LEFT_PANEL_WIDTH: Final[int] = 220
RIGHT_PANEL_WIDTH: Final[int] = 260
BOTTOM_PANEL_HEIGHT: Final[int] = 120

# Centre area for the grid
GRID_ORIGIN_X: Final[int] = LEFT_PANEL_WIDTH + 20
GRID_ORIGIN_Y: Final[int] = TOP_BAR_HEIGHT + 20

# ---------------------------------------------------------------------------
# Colours – dark navy interface with teal / green / amber / blue accents
# ---------------------------------------------------------------------------
# Backgrounds
NAVY_DARK: Final[tuple[int, int, int]] = (10, 20, 35)
NAVY_MID: Final[tuple[int, int, int]] = (18, 32, 54)
NAVY_LIGHT: Final[tuple[int, int, int]] = (28, 48, 80)
PANEL_BG: Final[tuple[int, int, int]] = (16, 28, 48)
PANEL_BORDER: Final[tuple[int, int, int]] = (40, 65, 100)

# Accents
TEAL: Final[tuple[int, int, int]] = (0, 180, 216)
GREEN: Final[tuple[int, int, int]] = (82, 183, 136)
AMBER: Final[tuple[int, int, int]] = (244, 162, 97)
BLUE: Final[tuple[int, int, int]] = (72, 202, 228)
RED: Final[tuple[int, int, int]] = (230, 57, 70)
WHITE: Final[tuple[int, int, int]] = (240, 245, 250)
GREY: Final[tuple[int, int, int]] = (120, 135, 155)
DARK_GREY: Final[tuple[int, int, int]] = (60, 70, 85)
LIGHT_GREY: Final[tuple[int, int, int]] = (180, 190, 205)

# Hover / selection
HOVER_OVERLAY: Final[tuple[int, int, int]] = (255, 255, 255)
SELECTED_OUTLINE: Final[tuple[int, int, int]] = (255, 215, 0)
VALID_HIGHLIGHT: Final[tuple[int, int, int]] = (82, 183, 136)
INVALID_HIGHLIGHT: Final[tuple[int, int, int]] = (230, 57, 70)

# District tints (subtle background wash per district)
DISTRICT_RESIDENTIAL: Final[tuple[int, int, int]] = (40, 30, 20)
DISTRICT_COMMERCIAL: Final[tuple[int, int, int]] = (25, 35, 55)
DISTRICT_LAKE_GREEN: Final[tuple[int, int, int]] = (15, 40, 30)

# Tile base colours
TILE_EMPTY_COLOR: Final[tuple[int, int, int]] = (90, 80, 60)
TILE_ROAD_COLOR: Final[tuple[int, int, int]] = (55, 58, 62)
TILE_ROAD_MARKING: Final[tuple[int, int, int]] = (200, 200, 200)
TILE_HOUSE_WALL: Final[tuple[int, int, int]] = (210, 190, 160)
TILE_HOUSE_ROOF: Final[tuple[int, int, int]] = (180, 60, 50)
TILE_COMMERCIAL_WALL: Final[tuple[int, int, int]] = (160, 175, 195)
TILE_COMMERCIAL_ROOF: Final[tuple[int, int, int]] = (70, 90, 120)
TILE_PARK_COLOR: Final[tuple[int, int, int]] = (60, 140, 70)
TILE_TREE_TRUNK: Final[tuple[int, int, int]] = (100, 70, 40)
TILE_TREE_LEAF: Final[tuple[int, int, int]] = (40, 120, 50)
TILE_LAKE_COLOR: Final[tuple[int, int, int]] = (40, 110, 180)
TILE_LAKE_SHIMMER: Final[tuple[int, int, int]] = (90, 170, 230)
TILE_DRAIN_COLOR: Final[tuple[int, int, int]] = (95, 100, 105)
TILE_DRAIN_GRATE: Final[tuple[int, int, int]] = (45, 48, 52)

# Intervention colours
INTERVENTION_CLEAN: Final[tuple[int, int, int]] = (100, 220, 180)
INTERVENTION_POND: Final[tuple[int, int, int]] = (60, 150, 220)
INTERVENTION_RAISE: Final[tuple[int, int, int]] = (244, 162, 97)
INTERVENTION_RELOCATE_COLOR: Final[tuple[int, int, int]] = (230, 57, 70)

# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------
STARTING_BUDGET: Final[int] = 50_000

# ---------------------------------------------------------------------------
# Tile type identifiers (strings used throughout the codebase)
# ---------------------------------------------------------------------------
TILE_EMPTY: Final[str] = "empty"
TILE_HOUSE: Final[str] = "house"
TILE_COMMERCIAL: Final[str] = "commercial"
TILE_ROAD: Final[str] = "road"
TILE_PARK: Final[str] = "park"
TILE_LAKE: Final[str] = "lake"
TILE_DRAIN: Final[str] = "drain"

# District identifiers
DISTRICT_RESIDENTIAL_NAME: Final[str] = "Residential District"
DISTRICT_COMMERCIAL_NAME: Final[str] = "Commercial District"
DISTRICT_LAKE_GREEN_NAME: Final[str] = "Lake and Green District"

# Intervention identifiers
INTERVENTION_CLEAN_DRAIN: Final[str] = "clean_drain"
INTERVENTION_RETENTION_POND: Final[str] = "retention_pond"
INTERVENTION_RAISE_ROAD: Final[str] = "raise_road"
INTERVENTION_RELOCATE: Final[str] = "relocate_residents"

# Intervention display names
INTERVENTION_NAMES: Final[dict[str, str]] = {
    INTERVENTION_CLEAN_DRAIN: "Clean Stormwater Drains",
    INTERVENTION_RETENTION_POND: "Build Retention Pond",
    INTERVENTION_RAISE_ROAD: "Raise Road Elevation",
    INTERVENTION_RELOCATE: "Relocate Vulnerable Residents",
}

# Intervention costs (fictional gameplay-balancing values)
INTERVENTION_COSTS: Final[dict[str, int]] = {
    INTERVENTION_CLEAN_DRAIN: 2000,
    INTERVENTION_RETENTION_POND: 6000,
    INTERVENTION_RAISE_ROAD: 4000,
    INTERVENTION_RELOCATE: 8000,
}

# Which tile types each intervention may be applied to
INTERVENTION_VALID_TILES: Final[dict[str, set[str]]] = {
    INTERVENTION_CLEAN_DRAIN: {TILE_DRAIN},
    INTERVENTION_RETENTION_POND: {TILE_EMPTY},
    INTERVENTION_RAISE_ROAD: {TILE_ROAD},
    INTERVENTION_RELOCATE: {TILE_HOUSE},
}

# ---------------------------------------------------------------------------
# Font sizes
# ---------------------------------------------------------------------------
FONT_TITLE: Final[int] = 22
FONT_HEADING: Final[int] = 16
FONT_BODY: Final[int] = 13
FONT_SMALL: Final[int] = 11