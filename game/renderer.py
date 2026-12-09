"""Rendering layer for Intel Safe Bengaluru.

All drawing goes through this module so that game logic (city_map, tile,
budget) stays free of Pygame calls.  Tiles are drawn with primitive shapes
only – no external image files are required.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import pygame

from . import settings
from .tile import Tile
from .city_map import CityMap
from .interventions import Intervention, get_intervention

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def grid_to_screen(gx: int, gy: int) -> Tuple[int, int]:
    """Convert grid coordinates to top-left pixel position of the tile."""
    return (
        settings.GRID_ORIGIN_X + gx * settings.TILE_SIZE,
        settings.GRID_ORIGIN_Y + gy * settings.TILE_SIZE,
    )


def screen_to_grid(px: int, py: int) -> Optional[Tuple[int, int]]:
    """Convert a screen pixel to grid coordinates, or None if outside grid."""
    gx = (px - settings.GRID_ORIGIN_X) // settings.TILE_SIZE
    gy = (py - settings.GRID_ORIGIN_Y) // settings.TILE_SIZE
    if 0 <= gx < settings.GRID_SIZE and 0 <= gy < settings.GRID_SIZE:
        return gx, gy
    return None


# ---------------------------------------------------------------------------
# Tile drawing
# ---------------------------------------------------------------------------

def _fit_width(rendered: pygame.Surface, max_width: int) -> pygame.Surface:
    """Shrink a rendered label proportionally so it is never clipped.

    Scaling both dimensions keeps the glyphs legible instead of squashing
    them horizontally.
    """
    if max_width <= 0 or rendered.get_width() <= max_width:
        return rendered
    ratio = max_width / rendered.get_width()
    return pygame.transform.smoothscale(
        rendered, (max_width, max(1, int(rendered.get_height() * ratio)))
    )


def _draw_base_tile(surface: pygame.Surface, rect: pygame.Rect, tile: Tile) -> None:
    """Draw the district tint background for a tile."""
    district_tint = {
        settings.DISTRICT_RESIDENTIAL_NAME: settings.DISTRICT_RESIDENTIAL,
        settings.DISTRICT_COMMERCIAL_NAME: settings.DISTRICT_COMMERCIAL,
        settings.DISTRICT_LAKE_GREEN_NAME: settings.DISTRICT_LAKE_GREEN,
    }.get(tile.district, settings.NAVY_MID)
    pygame.draw.rect(surface, district_tint, rect)


def _draw_empty(surface, rect):
    pygame.draw.rect(surface, settings.TILE_EMPTY_COLOR, rect)
    # Subtle texture dots
    for i in range(3):
        pygame.draw.circle(surface, (70, 60, 45), (rect.x + 8 + i * 12, rect.y + 10 + (i % 2) * 14), 2)


def _draw_house(surface, rect, tile):
    # Ground
    pygame.draw.rect(surface, settings.TILE_EMPTY_COLOR, rect)
    # Walls
    wall = pygame.Rect(rect.x + 4, rect.y + 12, rect.w - 8, rect.h - 16)
    pygame.draw.rect(surface, settings.TILE_HOUSE_WALL, wall)
    # Roof (triangle-ish via polygon)
    roof_points = [
        (rect.x + 2, rect.y + 14),
        (rect.centerx, rect.y + 4),
        (rect.right - 2, rect.y + 14),
    ]
    pygame.draw.polygon(surface, settings.TILE_HOUSE_ROOF, roof_points)
    # Door
    door = pygame.Rect(rect.centerx - 3, rect.bottom - 10, 6, 8)
    pygame.draw.rect(surface, (90, 60, 40), door)
    # Window
    pygame.draw.rect(surface, (180, 220, 240), (rect.x + 7, rect.y + 18, 5, 5))


def _draw_commercial(surface, rect, tile):
    pygame.draw.rect(surface, settings.TILE_EMPTY_COLOR, rect)
    bldg = pygame.Rect(rect.x + 2, rect.y + 6, rect.w - 4, rect.h - 8)
    pygame.draw.rect(surface, settings.TILE_COMMERCIAL_WALL, bldg)
    pygame.draw.rect(surface, settings.TILE_COMMERCIAL_ROOF, (rect.x + 2, rect.y + 6, rect.w - 4, 6))
    # Windows grid
    for wy in range(2):
        for wx in range(2):
            pygame.draw.rect(
                surface, (200, 220, 240),
                (rect.x + 6 + wx * 12, rect.y + 14 + wy * 10, 6, 6),
            )


def _draw_road(surface, rect, tile, city_map, gx, gy):
    pygame.draw.rect(surface, settings.TILE_ROAD_COLOR, rect)
    # Lane markings: dashes along horizontal/vertical roads
    # Determine orientation: if neighbours left/right are roads -> horizontal
    left_road = city_map.get_tile(gx - 1, gy) and city_map.get_tile(gx - 1, gy).tile_type == settings.TILE_ROAD
    right_road = city_map.get_tile(gx + 1, gy) and city_map.get_tile(gx + 1, gy).tile_type == settings.TILE_ROAD
    up_road = city_map.get_tile(gx, gy - 1) and city_map.get_tile(gx, gy - 1).tile_type == settings.TILE_ROAD
    down_road = city_map.get_tile(gx, gy + 1) and city_map.get_tile(gx, gy + 1).tile_type == settings.TILE_ROAD

    horizontal = left_road or right_road
    vertical = up_road or down_road

    if horizontal and not vertical:
        # horizontal dashes
        for dx in range(4, rect.w - 4, 12):
            pygame.draw.rect(surface, settings.TILE_ROAD_MARKING,
                             (rect.x + dx, rect.centery - 1, 6, 2))
    elif vertical and not horizontal:
        for dy in range(4, rect.h - 4, 12):
            pygame.draw.rect(surface, settings.TILE_ROAD_MARKING,
                             (rect.centerx - 1, rect.y + dy, 2, 6))
    else:
        # intersection: small square
        pygame.draw.rect(surface, settings.TILE_ROAD_MARKING,
                         (rect.centerx - 2, rect.centery - 2, 4, 4))


def _draw_park(surface, rect, tile):
    pygame.draw.rect(surface, settings.TILE_PARK_COLOR, rect)
    # Trees
    for tx, ty in ((10, 12), (26, 22), (14, 28)):
        # trunk
        pygame.draw.rect(surface, settings.TILE_TREE_TRUNK,
                         (rect.x + tx, rect.y + ty, 3, 6))
        # leaf canopy
        pygame.draw.circle(surface, settings.TILE_TREE_LEAF,
                           (rect.x + tx + 1, rect.y + ty - 2), 5)


def _draw_lake(surface, rect, tile, tick: int):
    pygame.draw.rect(surface, settings.TILE_LAKE_COLOR, rect)
    # Shimmer lines
    phase = (tick // 6) % 4
    for i in range(2):
        yoff = 10 + i * 12 + phase * 2
        pygame.draw.line(surface, settings.TILE_LAKE_SHIMMER,
                         (rect.x + 4, rect.y + yoff),
                         (rect.right - 4, rect.y + yoff), 1)


def _draw_drain(surface, rect, tile):
    pygame.draw.rect(surface, settings.TILE_DRAIN_COLOR, rect)
    # Grate
    grate = pygame.Rect(rect.x + 6, rect.y + 6, rect.w - 12, rect.h - 12)
    pygame.draw.rect(surface, settings.TILE_DRAIN_GRATE, grate)
    for i in range(3):
        pygame.draw.line(surface, (30, 32, 36),
                         (grate.x, grate.y + 4 + i * 6),
                         (grate.right, grate.y + 4 + i * 6), 1)


def _draw_intervention_marker(surface, rect, intervention_id: str):
    """Draw a small coloured marker indicating an applied intervention."""
    colour_map = {
        settings.INTERVENTION_CLEAN_DRAIN: settings.INTERVENTION_CLEAN,
        settings.INTERVENTION_RETENTION_POND: settings.INTERVENTION_POND,
        settings.INTERVENTION_RAISE_ROAD: settings.INTERVENTION_RAISE,
        settings.INTERVENTION_RELOCATE: settings.INTERVENTION_RELOCATE_COLOR,
    }
    col = colour_map.get(intervention_id, settings.WHITE)
    # Small circle in top-right corner
    pygame.draw.circle(surface, col, (rect.right - 6, rect.top + 6), 4)
    pygame.draw.circle(surface, settings.WHITE, (rect.right - 6, rect.top + 6), 4, 1)


def draw_tile(surface, tile: Tile, city_map: CityMap, tick: int,
              selected: bool, hovered: bool,
              preview_intervention: Optional[str],
              valid_preview: Optional[bool]) -> None:
    """Draw a single tile including highlights."""
    rect = pygame.Rect(*grid_to_screen(tile.x, tile.y), settings.TILE_SIZE, settings.TILE_SIZE)

    _draw_base_tile(surface, rect, tile)

    if tile.tile_type == settings.TILE_EMPTY:
        _draw_empty(surface, rect)
    elif tile.tile_type == settings.TILE_HOUSE:
        _draw_house(surface, rect, tile)
    elif tile.tile_type == settings.TILE_COMMERCIAL:
        _draw_commercial(surface, rect, tile)
    elif tile.tile_type == settings.TILE_ROAD:
        _draw_road(surface, rect, tile, city_map, tile.x, tile.y)
    elif tile.tile_type == settings.TILE_PARK:
        _draw_park(surface, rect, tile)
    elif tile.tile_type == settings.TILE_LAKE:
        _draw_lake(surface, rect, tile, tick)
    elif tile.tile_type == settings.TILE_DRAIN:
        _draw_drain(surface, rect, tile)

    # Intervention marker
    if tile.has_intervention:
        _draw_intervention_marker(surface, rect, tile.intervention)

    # Water level indicator (subtle blue overlay)
    if tile.water_level > 0:
        alpha = min(120, int(tile.water_level * 40))
        overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        overlay.fill((40, 110, 180, alpha))
        surface.blit(overlay, rect.topleft)

    # Hover highlight
    if hovered:
        overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 40))
        surface.blit(overlay, rect.topleft)

    # Preview intervention highlight
    if preview_intervention is not None and valid_preview is not None:
        if valid_preview:
            pygame.draw.rect(surface, settings.VALID_HIGHLIGHT, rect, 2)
        else:
            pygame.draw.rect(surface, settings.INVALID_HIGHLIGHT, rect, 2)

    # Selected outline
    if selected:
        pygame.draw.rect(surface, settings.SELECTED_OUTLINE, rect, 2)

    # Tile border (subtle)
    pygame.draw.rect(surface, (0, 0, 0, 60), rect, 1)


def draw_grid(surface, city_map: CityMap, tick: int,
              selected_tile: Optional[Tuple[int, int]],
              hovered_tile: Optional[Tuple[int, int]],
              preview_intervention: Optional[str],
              valid_preview: Optional[bool]) -> None:
    for y in range(city_map.size):
        for x in range(city_map.size):
            tile = city_map.get_tile(x, y)
            is_sel = (selected_tile == (x, y))
            is_hov = (hovered_tile == (x, y))
            # Only show preview highlight on hovered tile
            prev = preview_intervention if (hovered_tile == (x, y)) else None
            vp = valid_preview if (hovered_tile == (x, y)) else None
            draw_tile(surface, tile, city_map, tick, is_sel, is_hov, prev, vp)


# ---------------------------------------------------------------------------
# Panel drawing helpers
# ---------------------------------------------------------------------------

def draw_top_bar(surface, fonts, title_text: str, budget_str: str,
                 day: int, weather: str) -> None:
    bar = pygame.Rect(0, 0, settings.WINDOW_WIDTH, settings.TOP_BAR_HEIGHT)
    pygame.draw.rect(surface, settings.PANEL_BG, bar)
    pygame.draw.line(surface, settings.PANEL_BORDER, (0, settings.TOP_BAR_HEIGHT),
                     (settings.WINDOW_WIDTH, settings.TOP_BAR_HEIGHT), 1)

    # Title
    title_surf = fonts["title"].render(title_text, True, settings.TEAL)
    surface.blit(title_surf, (16, 14))

    # Budget
    budget_surf = fonts["heading"].render(f"Budget: {budget_str}", True, settings.GREEN)
    surface.blit(budget_surf, (320, 18))

    # Day
    day_surf = fonts["heading"].render(f"Day: {day}", True, settings.WHITE)
    surface.blit(day_surf, (560, 18))

    # Weather
    weather_surf = fonts["heading"].render(f"Weather: {weather}", True, settings.BLUE)
    surface.blit(weather_surf, (700, 18))

    # Hint
    hint_surf = fonts["small"].render("1-4 pick | F B D view | T A G tools | H help", True, settings.GREY)
    surface.blit(hint_surf, (900, 22))


def draw_left_panel(surface, fonts, interventions, selected_intervention: Optional[str],
                    hovered_button: Optional[int]) -> None:
    panel = pygame.Rect(0, settings.TOP_BAR_HEIGHT, settings.LEFT_PANEL_WIDTH,
                        settings.WINDOW_HEIGHT - settings.TOP_BAR_HEIGHT - settings.BOTTOM_PANEL_HEIGHT)
    pygame.draw.rect(surface, settings.PANEL_BG, panel)
    pygame.draw.line(surface, settings.PANEL_BORDER,
                     (settings.LEFT_PANEL_WIDTH, settings.TOP_BAR_HEIGHT),
                     (settings.LEFT_PANEL_WIDTH, settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT), 1)

    y = settings.TOP_BAR_HEIGHT + 12
    header = fonts["heading"].render("Interventions", True, settings.TEAL)
    surface.blit(header, (12, y))
    y += 28

    for idx, iv in enumerate(interventions):
        btn_rect = pygame.Rect(10, y, settings.LEFT_PANEL_WIDTH - 20, 62)
        is_sel = (selected_intervention == iv.id)
        is_hov = (hovered_button == idx)

        # Button background
        bg = settings.NAVY_LIGHT if is_sel else (settings.NAVY_MID if is_hov else settings.NAVY_DARK)
        pygame.draw.rect(surface, bg, btn_rect, border_radius=6)
        border_col = iv.colour if is_sel else settings.PANEL_BORDER
        pygame.draw.rect(surface, border_col, btn_rect, 2, border_radius=6)

        # Colour swatch / icon
        pygame.draw.circle(surface, iv.colour, (btn_rect.x + 16, btn_rect.centery), 8)
        pygame.draw.circle(surface, settings.WHITE, (btn_rect.x + 16, btn_rect.centery), 8, 1)

        # Name
        label_width = btn_rect.width - 40
        name_surf = _fit_width(
            fonts["body"].render(iv.name, True, settings.WHITE), label_width
        )
        surface.blit(name_surf, (btn_rect.x + 32, btn_rect.y + 8))
        # Cost
        cost_surf = fonts["small"].render(f"Cost: Rs. {iv.cost:,}", True, settings.AMBER)
        surface.blit(cost_surf, (btn_rect.x + 32, btn_rect.y + 28))
        # Hint
        hint_surf = _fit_width(
            fonts["small"].render(iv.hint, True, settings.GREY), label_width
        )
        surface.blit(hint_surf, (btn_rect.x + 32, btn_rect.y + 44))

        y += 72

    # Footer note
    note_y = panel.bottom - 40
    note = fonts["small"].render("Select 1-4 or click a card.", True, settings.GREY)
    surface.blit(note, (12, note_y))


def left_panel_button_rects() -> list[pygame.Rect]:
    rects = []
    y = settings.TOP_BAR_HEIGHT + 12 + 28
    for _ in range(4):
        rects.append(pygame.Rect(10, y, settings.LEFT_PANEL_WIDTH - 20, 62))
        y += 72
    return rects


def draw_right_panel(surface, fonts, tile: Optional[Tile], budget) -> None:
    panel_x = settings.WINDOW_WIDTH - settings.RIGHT_PANEL_WIDTH
    panel = pygame.Rect(panel_x, settings.TOP_BAR_HEIGHT, settings.RIGHT_PANEL_WIDTH,
                        settings.WINDOW_HEIGHT - settings.TOP_BAR_HEIGHT - settings.BOTTOM_PANEL_HEIGHT)
    pygame.draw.rect(surface, settings.PANEL_BG, panel)
    pygame.draw.line(surface, settings.PANEL_BORDER,
                     (panel_x, settings.TOP_BAR_HEIGHT),
                     (panel_x, settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT), 1)

    y = settings.TOP_BAR_HEIGHT + 12
    header = fonts["heading"].render("Tile Info", True, settings.TEAL)
    surface.blit(header, (panel_x + 12, y))
    y += 26

    if tile is None:
        msg = fonts["body"].render("Click a tile to inspect.", True, settings.GREY)
        surface.blit(msg, (panel_x + 12, y))
        return

    rows = [
        ("District", tile.district),
        ("Tile type", tile.tile_type.title()),
        ("Elevation", f"{tile.elevation:.2f} m"),
        ("Drainage cap.", f"{tile.drainage_capacity:.1f}"),
        ("Drainage block.", f"{tile.drainage_blockage:.2f}"),
        ("Permeability", f"{tile.surface_permeability:.2f}"),
        ("Population", str(tile.population)),
        ("Intervention", tile.intervention if tile.intervention else "None"),
    ]

    for label, value in rows:
        ls = fonts["small"].render(label, True, settings.GREY)
        surface.blit(ls, (panel_x + 12, y))
        vs = _fit_width(
            fonts["body"].render(str(value), True, settings.WHITE),
            settings.RIGHT_PANEL_WIDTH - 24,
        )
        surface.blit(vs, (panel_x + 12, y + 14))
        y += 34

    # The legacy tile field is not a model prediction, so label the source.
    surface.blit(
        fonts["small"].render("AI depth: see AI panel", True, settings.GREY),
        (panel_x + 12, y),
    )

    # Budget summary at bottom of right panel
    y = panel.bottom - 54
    pygame.draw.line(surface, settings.PANEL_BORDER, (panel_x + 8, y), (panel_x + settings.RIGHT_PANEL_WIDTH - 8, y), 1)
    y += 6
    b1 = fonts["small"].render(f"Spent: Rs. {budget.total_spent:,}", True, settings.AMBER)
    surface.blit(b1, (panel_x + 12, y))
    y += 16
    b2 = fonts["small"].render(f"Interventions: {budget.intervention_count}", True, settings.GREEN)
    surface.blit(b2, (panel_x + 12, y))


def draw_bottom_panel(surface, fonts, notifications: list[str], status: str,
                      note: str = "") -> None:
    panel = pygame.Rect(0, settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT,
                        settings.WINDOW_WIDTH, settings.BOTTOM_PANEL_HEIGHT)
    pygame.draw.rect(surface, settings.PANEL_BG, panel)
    pygame.draw.line(surface, settings.PANEL_BORDER,
                     (0, settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT),
                     (settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT), 1)

    # Notifications (left)
    x = 12
    y = settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT + 8
    header = fonts["heading"].render("Notifications", True, settings.TEAL)
    surface.blit(header, (x, y))
    y += 22
    for msg in notifications[-4:]:
        ms = fonts["small"].render(msg, True, settings.LIGHT_GREY)
        surface.blit(ms, (x, y))
        y += 16

    # Status (right)
    sx = settings.WINDOW_WIDTH // 2 + 40
    sy = settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT + 8
    sh = fonts["heading"].render("Status", True, settings.TEAL)
    surface.blit(sh, (sx, sy))
    sy += 22
    ss = fonts["body"].render(status, True, settings.WHITE)
    surface.blit(ss, (sx, sy))

    # Controls hint
    cx = settings.WINDOW_WIDTH - 360
    cy = settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT + 8
    ch = fonts["heading"].render("Controls", True, settings.TEAL)
    surface.blit(ch, (cx, cy))
    cy += 22
    controls = [
        "LMB apply | RMB cancel",
        "1-4 interventions",
        "F flood | B compare",
        "D details | R reset",
        "H help | T storm | A plan",
        "G terrain | Esc cancel",
    ]
    for c in controls:
        cs = fonts["small"].render(c, True, settings.GREY)
        surface.blit(cs, (cx, cy))
        cy += 14

    if note:
        ns = _fit_width(
            fonts["small"].render(note, True, settings.AMBER),
            settings.WINDOW_WIDTH - 24,
        )
        surface.blit(ns, (12, panel.bottom - 19))


def draw_help_overlay(surface, fonts) -> None:
    overlay = pygame.Surface((settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (0, 0))

    box = pygame.Rect(110, 60, 1060, 680)
    pygame.draw.rect(surface, settings.PANEL_BG, box, border_radius=10)
    pygame.draw.rect(surface, settings.TEAL, box, 2, border_radius=10)

    title = fonts["title"].render("Help & Controls", True, settings.TEAL)
    surface.blit(title, (box.centerx - title.get_width() // 2, box.y + 16))

    columns = [
        (
            "CONTROLS",
            [
                ("Rainfall: Up/Down +-50 mm, or drag the slider", 0),
                ("1-4 or a card: choose an intervention", 0),
                ("Left click map: apply or inspect a tile", 0),
                ("Right click / Esc: cancel the selection", 0),
                ("F: show or hide the flood depth overlay", 0),
                ("B: switch modified city / original city", 0),
                ("D: open and close impact details", 0),
                ("A: recommend a plan and export JSON", 0),
                ("T: cycle historical ERA5 3-hour peaks", 0),
                ("G: Bellandur terrain preview (experimental)", 0),
                ("R then Y: reset city, budget and rainfall", 0),
                ("H: this help    Esc: close this help", 0),
            ],
        ),
        (
            "WHAT YOU ARE SEEING",
            [
                ("AI depth is a CNN estimate of a simulator-generated", 0),
                ("flood depth. It is not an observation and it is not a", 0),
                ("real-world forecast.", 1),
                ("Rainfall is one total depth for a synthetic 3-hour", 0),
                ("storm on a fictional 15x15 city. 0.45 m marks flooded.", 0),
                ("T uses ERA5 reanalysis 3-hour windows for a nearby", 0),
                ("grid point, not gauge observations for this city.", 0),
                ("Interventions are budgeted game actions. Relocation", 0),
                ("lowers exposed residents only; tile depth is unchanged.", 0),
                ("A raised road can push water onto neighbouring tiles;", 0),
                ("plan reports list those local depth increases.", 0),
                ("G shows real terrain and OpenStreetMap data at 25 m", 0),
                ("cells as an offline experiment, not a live forecast.", 0),
                ("Model: 76,833 parameters, FP32, OpenVINO on CPU.", 0),
            ],
        ),
    ]
    top = box.y + 56
    for index, (header, lines) in enumerate(columns):
        x = box.x + 24 + index * 520
        surface.blit(fonts["heading"].render(header, True, settings.TEAL), (x, top))
        y = top + 26
        for line, emphasis in lines:
            colour = settings.WHITE if emphasis else settings.LIGHT_GREY
            surface.blit(fonts["body"].render(line, True, colour), (x, y))
            y += 21

    y = box.bottom - 132
    pygame.draw.line(surface, settings.PANEL_BORDER, (box.x + 16, y), (box.right - 16, y), 1)
    y += 10
    for name, cost, where in (
        ("Clean Stormwater Drains", "Rs. 2,000", "drain tiles"),
        ("Build Retention Pond", "Rs. 6,000", "empty land"),
        ("Raise Road Elevation", "Rs. 4,000", "road tiles"),
        ("Relocate Residents", "Rs. 8,000", "house tiles: exposure only"),
    ):
        line = f"{name}  {cost}  ({where})"
        surface.blit(fonts["small"].render(line, True, settings.GREY), (box.x + 24, y))
        y += 16

    hint = fonts["small"].render("Press H to close", True, settings.GREY)
    surface.blit(hint, (box.centerx - hint.get_width() // 2, box.bottom - 18))


def draw_reset_confirm(surface, fonts) -> None:
    overlay = pygame.Surface((settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (0, 0))

    box = pygame.Rect(400, 300, 480, 160)
    pygame.draw.rect(surface, settings.PANEL_BG, box, border_radius=10)
    pygame.draw.rect(surface, settings.AMBER, box, 2, border_radius=10)

    t = fonts["heading"].render("Reset city?", True, settings.AMBER)
    surface.blit(t, (box.centerx - t.get_width() // 2, box.y + 24))
    m = fonts["body"].render("All interventions and budget will be reset.", True, settings.WHITE)
    surface.blit(m, (box.centerx - m.get_width() // 2, box.y + 60))
    m2 = fonts["small"].render("Press Y to confirm, N or Esc to cancel.", True, settings.GREY)
    surface.blit(m2, (box.centerx - m2.get_width() // 2, box.y + 100))