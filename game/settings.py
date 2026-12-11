"""Central configuration, palette, typography, and layout constants for FLOODLINE AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pygame

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAVE_FILE = DATA_DIR / "saved_mission.json"
CITY_CONFIG_FILE = DATA_DIR / "city_config.json"
INTERVENTIONS_CONFIG_FILE = DATA_DIR / "interventions.json"

# ---------------------------------------------------------------------------
# Window & Simulation Timing
# ---------------------------------------------------------------------------
GAME_TITLE = "FLOODLINE AI – Monsoon Survival Challenge"
SUBTITLE_TAG = "Game for Good 2026 • Track 1: Rebuild India – Intelligent Cities"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 760
FPS = 60
GRID_SIZE = 15

# Preparation phase defaults (in seconds and INR Lakhs for realism)
DEFAULT_BUDGET_LAKHS = 120
DEFAULT_PREP_TIME_SECONDS = 180
DEFAULT_RAINFALL_MM = 145.0

# ---------------------------------------------------------------------------
# Screen Identifiers
# ---------------------------------------------------------------------------
SCREEN_MENU = "menu"
SCREEN_CAMPAIGN = "campaign"
SCREEN_PREPARATION = "preparation"
SCREEN_INTELLIGENCE = "intelligence"
SCREEN_WHAT_IF = "what_if"
SCREEN_STORM = "storm"
SCREEN_RESULTS = "results"


# ---------------------------------------------------------------------------
# Color Palette (Modern Dark Navy Strategy UI with Blue & Green Accents)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Colors:
    BG_DEEP = (10, 16, 29)          # #0A101D
    BG_NAVY = (15, 23, 42)          # #0F172A
    PANEL = (20, 31, 56)            # #141F38
    PANEL_ALT = (26, 40, 71)        # #1A2847
    PANEL_HOVER = (33, 50, 88)      # #213258
    BORDER = (46, 68, 112)          # #2E4470
    BORDER_BRIGHT = (71, 112, 179)  # #4770B3

    ACCENT_BLUE = (56, 189, 248)    # #38BDF8 (Sky Cyan)
    PRIMARY_BLUE = (37, 99, 235)    # #2563EB (Strategy Blue)
    PRIMARY_BLUE_HOVER = (59, 130, 246)
    ACCENT_GREEN = (16, 185, 129)   # #10B981 (Emerald)
    ACCENT_GREEN_BRIGHT = (52, 211, 153)
    ACCENT_TEAL = (20, 184, 166)

    WARNING = (245, 158, 11)        # #F59E0B (Amber)
    DANGER = (239, 68, 68)          # #EF4444 (Crimson)
    DANGER_DARK = (127, 29, 29)

    TEXT_PRIMARY = (241, 245, 249)  # #F1F5F9
    TEXT_SECONDARY = (182, 196, 214)
    TEXT_MUTED = (146, 162, 184)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)

    # District accent colors
    DISTRICT_NORTH = (56, 189, 248)   # Cool blue
    DISTRICT_CENTRAL = (168, 85, 247) # Royal violet
    DISTRICT_SOUTH = (16, 185, 129)   # Coastal emerald


COLORS = Colors()

# ---------------------------------------------------------------------------
# Font Cache
# ---------------------------------------------------------------------------
_FONT_CACHE: dict[tuple[int, bool, bool], pygame.font.Font] = {}
_PREFERRED_FONTS = [
    "SF Pro Display",
    "Helvetica Neue",
    "Inter",
    "Segoe UI",
    "Arial",
]


def clear_font_cache() -> None:
    """Clear cached Font objects before/after pygame.quit() to avoid stale SDL pointers."""
    _FONT_CACHE.clear()


def get_font(size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
    """Return a cached Pygame font with consistent cross-platform fallbacks."""
    key = (size, bold, mono)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    if mono:
        font_names = ["Menlo", "SF Mono", "JetBrains Mono", "Consolas", "Courier New"]
    else:
        font_names = _PREFERRED_FONTS

    matched = None
    for name in font_names:
        path = pygame.font.match_font(name, bold=bold)
        if path:
            matched = path
            break

    if matched:
        font = pygame.font.Font(matched, size)
    else:
        font = pygame.font.SysFont(None, size, bold=bold)

    _FONT_CACHE[key] = font
    return font
