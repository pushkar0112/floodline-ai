"""90-degree overhead orthographic SimCity-inspired city renderer for FLOODLINE AI.

Renders the 15x15 Navapur `CityState` as a cohesive top-down urban environment:
- Continuous asphalt road network with sidewalks, lane markings, intersections,
  raised viaduct causeways, and bridges across the central canal.
- Subtle storm-drain curb inlets integrated into streets and catch-basin aprons.
- District-differentiated urban blocks: Old Town pitched/courtyard homes (North),
  denser commercial/civic blocks with HVAC/parking (Central), and coastal estuary
  clusters (South) with shadows, compound walls, and gardens.
- Landscaped parks with walking paths and layered tree canopies, terraced empty
  parcels, and excavated retention basins.
- Continuous meandering central water channel with revetments, shoals, and drift
  shimmers, plus physically driven floodwater spread across roads and parcels.

Uses a 2x-supersampled cached static city surface invalidated strictly when
tile geometry/interventions change, preserving 100% of tile coordinates, hitboxes,
CityState semantics, and numerical simulation values.
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np
import pygame

from game.game_state import CityState, TileState
from game.settings import COLORS, get_font
from game.ui_components import Button
from game.water_renderer import ContinuousWaterRenderer, _dilate_mask
from simulation.flood_engine import (
    DEEP_FLOOD_THRESHOLD_M,
    DRY_DEPTH_THRESHOLD_M,
    MODERATE_FLOOD_THRESHOLD_M,
)

# Legend swatches exported for dashboard compatibility
TILE_BASE_COLORS = {
    "residential": (166, 98, 78),
    "road": (48, 54, 68),
    "park": (44, 128, 72),
    "drainage": (56, 114, 152),
    "empty": (108, 100, 84),
    "water": (22, 108, 154),
}

DISTRICT_ACCENTS = {
    "NORTH": COLORS.DISTRICT_NORTH,
    "CENTRAL": COLORS.DISTRICT_CENTRAL,
    "SOUTH": COLORS.DISTRICT_SOUTH,
}

# Internal high-resolution cell size (pixels) used to render crisp anti-aliased city blocks
_SUPERSAMPLE_TILE_PX = 72


def _cell_hash(row: int, col: int, salt: int = 0) -> int:
    """Deterministic integer hash in [0, 2^31) for stable procedural city variations."""
    x = (row + 1) * 73856093 ^ (col + 1) * 19349663 ^ (salt + 1) * 83492791
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    return abs((x >> 16) ^ x) & 0x7FFFFFFF


def _neighbor_type(grid: list[list[TileState]], r: int, c: int, dr: int, dc: int) -> Optional[str]:
    nr, nc = r + dr, c + dc
    if 0 <= nr < len(grid) and 0 <= nc < len(grid[nr]):
        return grid[nr][nc].tile_type
    return None


def _is_road_connectable(grid: list[list[TileState]], r: int, c: int, dr: int, dc: int) -> bool:
    """Return True if neighbor connects into the street/bridge corridor."""
    nr, nc = r + dr, c + dc
    if not (0 <= nr < len(grid) and 0 <= nc < len(grid[nr])):
        return False
    nt = grid[nr][nc]
    if nt.tile_type == "road":
        return True
    if nt.tile_type == "water":
        # Canal crossing bridge when road approaches from opposite sides
        if dc != 0:
            left_road = _neighbor_type(grid, nr, nc, 0, -1) == "road"
            right_road = _neighbor_type(grid, nr, nc, 0, 1) == "road"
            return left_road and right_road
        if dr != 0:
            up_road = _neighbor_type(grid, nr, nc, -1, 0) == "road"
            down_road = _neighbor_type(grid, nr, nc, 1, 0) == "road"
            return up_road and down_road
    if nt.tile_type == "drainage":
        # Street drainage apron aligns with adjacent straight street
        if dc != 0 and (
            _neighbor_type(grid, nr, nc, 0, -1) == "road"
            and _neighbor_type(grid, nr, nc, 0, 1) == "road"
        ):
            return True
        if dr != 0 and (
            _neighbor_type(grid, nr, nc, -1, 0) == "road"
            and _neighbor_type(grid, nr, nc, 1, 0) == "road"
        ):
            return True
    return False


def _is_bridge_tile(grid: list[list[TileState]], r: int, c: int) -> tuple[bool, str]:
    """Check if a water-channel tile carries an E-W or N-S bridge crossing."""
    if grid[r][c].tile_type != "water":
        return False, ""
    w_r = _neighbor_type(grid, r, c, 0, -1) == "road"
    e_r = _neighbor_type(grid, r, c, 0, 1) == "road"
    if w_r and e_r:
        return True, "ew"
    n_r = _neighbor_type(grid, r, c, -1, 0) == "road"
    s_r = _neighbor_type(grid, r, c, 1, 0) == "road"
    if n_r and s_r:
        return True, "ns"
    return False, ""


def _draw_ground_biome(surf: pygame.Surface, rect: pygame.Rect, tile: TileState) -> None:
    """Paint continuous district-appropriate terrain beneath urban blocks."""
    h = _cell_hash(tile.row, tile.col, 11)
    if tile.district_id == "NORTH":
        base = (66, 86, 62) if (h % 3) else (72, 92, 66)
        speck = (78, 99, 72)
    elif tile.district_id == "CENTRAL":
        base = (72, 79, 88) if (h % 2) else (68, 75, 84)
        speck = (82, 90, 100)
    else:
        base = (60, 81, 67) if (h % 3) else (66, 86, 70)
        speck = (74, 96, 78)

    pygame.draw.rect(surf, base, rect)
    s = rect.width
    for idx in range(5):
        sh = _cell_hash(tile.row, tile.col, 20 + idx)
        sx = rect.x + 6 + (sh % max(1, s - 12))
        sy = rect.y + 6 + ((sh >> 7) % max(1, s - 12))
        rad = 2 + (sh % 3)
        pygame.draw.circle(surf, speck, (sx, sy), rad)


def _draw_canal_tile(surf: pygame.Surface, rect: pygame.Rect, grid: list[list[TileState]], tile: TileState) -> None:
    """Draw continuous riverbanks, shallow edges, and deep water channel without box seams."""
    r, c = tile.row, tile.col
    s = rect.width
    is_w_n = _neighbor_type(grid, r, c, -1, 0) == "water"
    is_w_s = _neighbor_type(grid, r, c, 1, 0) == "water"
    is_w_w = _neighbor_type(grid, r, c, 0, -1) == "water"
    is_w_e = _neighbor_type(grid, r, c, 0, 1) == "water"

    # Outer bank earth/concrete embankment when bordering land
    pad_n = 0 if is_w_n else int(s * 0.14)
    pad_s = 0 if is_w_s else int(s * 0.14)
    pad_w = 0 if is_w_w else int(s * 0.14)
    pad_e = 0 if is_w_e else int(s * 0.14)

    # Retaining wall & riparian grass margin on non-water edges
    if not is_w_n:
        pygame.draw.rect(surf, (112, 118, 114), (rect.x, rect.y + pad_n - 4, s, 5))
        pygame.draw.rect(surf, (72, 104, 68), (rect.x, rect.y, s, max(1, pad_n - 4)))
    if not is_w_s:
        pygame.draw.rect(surf, (112, 118, 114), (rect.x, rect.bottom - pad_s, s, 5))
        pygame.draw.rect(surf, (72, 104, 68), (rect.x, rect.bottom - max(1, pad_s - 4), s, max(1, pad_s - 4)))
    if not is_w_w:
        pygame.draw.rect(surf, (112, 118, 114), (rect.x + pad_w - 4, rect.y, 5, s))
        pygame.draw.rect(surf, (72, 104, 68), (rect.x, rect.y, max(1, pad_w - 4), s))
    if not is_w_e:
        pygame.draw.rect(surf, (112, 118, 114), (rect.right - pad_e, rect.y, 5, s))
        pygame.draw.rect(surf, (72, 104, 68), (rect.right - max(1, pad_e - 4), rect.y, max(1, pad_e - 4), s))

    # Shallow turquoise shoal margin
    shoal = pygame.Rect(
        rect.x + pad_w,
        rect.y + pad_n,
        s - pad_w - pad_e,
        s - pad_n - pad_s,
    )
    pygame.draw.rect(surf, (26, 118, 156), shoal)

    # Deeper central channel
    deep_pad_n = 0 if is_w_n else 4
    deep_pad_s = 0 if is_w_s else 4
    deep_pad_w = 0 if is_w_w else 5
    deep_pad_e = 0 if is_w_e else 5
    deep = pygame.Rect(
        shoal.x + deep_pad_w,
        shoal.y + deep_pad_n,
        max(4, shoal.width - deep_pad_w - deep_pad_e),
        max(4, shoal.height - deep_pad_n - deep_pad_s),
    )
    pygame.draw.rect(surf, (14, 78, 118), deep)


def _draw_road_tile(
    surf: pygame.Surface,
    rect: pygame.Rect,
    grid: list[list[TileState]],
    tile: TileState,
    *,
    drain_inline: bool = False,
) -> None:
    """Draw continuous asphalt road + sidewalks + intersections + markings + raised viaduct."""
    r, c = tile.row, tile.col
    s = rect.width
    cx, cy = rect.center

    n_conn = _is_road_connectable(grid, r, c, -1, 0)
    s_conn = _is_road_connectable(grid, r, c, 1, 0)
    w_conn = _is_road_connectable(grid, r, c, 0, -1)
    e_conn = _is_road_connectable(grid, r, c, 0, 1)

    if not (n_conn or s_conn or w_conn or e_conn):
        w_conn = e_conn = True

    sw_w = int(s * 0.74)   # sidewalk span
    rd_w = int(s * 0.54)   # asphalt width
    half_sw = sw_w // 2
    half_rd = rd_w // 2

    sidewalk_col = (138, 146, 156) if not tile.road_raised else (164, 178, 198)
    asphalt_col = (46, 52, 64) if not tile.road_raised else (64, 78, 100)
    curb_col = (94, 102, 114) if not tile.road_raised else (56, 189, 248)

    # Shadow underneath elevated viaduct road
    if tile.road_raised:
        sh_offset = 4
        if w_conn or e_conn:
            pygame.draw.rect(surf, (20, 26, 36), (rect.x, cy - half_sw + sh_offset, s, sw_w + 3))
        if n_conn or s_conn:
            pygame.draw.rect(surf, (20, 26, 36), (cx - half_sw + sh_offset, rect.y, sw_w + 3, s))

    # 1. Sidewalk & curb base geometry
    pygame.draw.rect(surf, sidewalk_col, (cx - half_sw, cy - half_sw, sw_w, sw_w), border_radius=6)
    if n_conn:
        pygame.draw.rect(surf, sidewalk_col, (cx - half_sw, rect.y, sw_w, cy - rect.y + 2))
    if s_conn:
        pygame.draw.rect(surf, sidewalk_col, (cx - half_sw, cy - 2, sw_w, rect.bottom - cy + 2))
    if w_conn:
        pygame.draw.rect(surf, sidewalk_col, (rect.x, cy - half_sw, cx - rect.x + 2, sw_w))
    if e_conn:
        pygame.draw.rect(surf, sidewalk_col, (cx - 2, cy - half_sw, rect.right - cx + 2, sw_w))

    # 2. Asphalt carriageway
    pygame.draw.rect(surf, asphalt_col, (cx - half_rd, cy - half_rd, rd_w, rd_w), border_radius=4)
    if n_conn:
        pygame.draw.rect(surf, asphalt_col, (cx - half_rd, rect.y, rd_w, cy - rect.y + 2))
    if s_conn:
        pygame.draw.rect(surf, asphalt_col, (cx - half_rd, cy - 2, rd_w, rect.bottom - cy + 2))
    if w_conn:
        pygame.draw.rect(surf, asphalt_col, (rect.x, cy - half_rd, cx - rect.x + 2, rd_w))
    if e_conn:
        pygame.draw.rect(surf, asphalt_col, (cx - 2, cy - half_rd, rect.right - cx + 2, rd_w))

    # Curb bevel lines on unconnected edges
    if not n_conn:
        pygame.draw.line(surf, curb_col, (cx - half_rd, cy - half_rd), (cx + half_rd, cy - half_rd), 2)
    if not s_conn:
        pygame.draw.line(surf, curb_col, (cx - half_rd, cy + half_rd), (cx + half_rd, cy + half_rd), 2)
    if not w_conn:
        pygame.draw.line(surf, curb_col, (cx - half_rd, cy - half_rd), (cx - half_rd, cy + half_rd), 2)
    if not e_conn:
        pygame.draw.line(surf, curb_col, (cx + half_rd, cy - half_rd), (cx + half_rd, cy + half_rd), 2)

    # 3. Lane markings & crosswalks
    arm_count = int(n_conn) + int(s_conn) + int(w_conn) + int(e_conn)
    lane_col = (224, 186, 84)
    cross_col = (212, 220, 232)

    if arm_count >= 3:
        # Crosswalk stripes at T/4-way junctions
        stripe_step = 6
        if n_conn:
            for sx in range(cx - half_rd + 5, cx + half_rd - 3, stripe_step):
                pygame.draw.line(surf, cross_col, (sx, cy - half_rd - 4), (sx, cy - half_rd + 2), 2)
        if s_conn:
            for sx in range(cx - half_rd + 5, cx + half_rd - 3, stripe_step):
                pygame.draw.line(surf, cross_col, (sx, cy + half_rd - 2), (sx, cy + half_rd + 4), 2)
        if w_conn:
            for sy in range(cy - half_rd + 5, cy + half_rd - 3, stripe_step):
                pygame.draw.line(surf, cross_col, (cx - half_rd - 4, sy), (cx - half_rd + 2, sy), 2)
        if e_conn:
            for sy in range(cy - half_rd + 5, cy + half_rd - 3, stripe_step):
                pygame.draw.line(surf, cross_col, (cx + half_rd - 2, sy), (cx + half_rd + 4, sy), 2)
    else:
        if w_conn and not (n_conn or s_conn):
            pygame.draw.line(surf, lane_col, (rect.x + 5, cy), (rect.x + 17, cy), 2)
        if e_conn and not (n_conn or s_conn):
            pygame.draw.line(surf, lane_col, (rect.right - 17, cy), (rect.right - 5, cy), 2)
        if n_conn and not (w_conn or e_conn):
            pygame.draw.line(surf, lane_col, (cx, rect.y + 5), (cx, rect.y + 17), 2)
        if s_conn and not (w_conn or e_conn):
            pygame.draw.line(surf, lane_col, (cx, rect.bottom - 17), (cx, rect.bottom - 5), 2)
        if w_conn and e_conn:
            pygame.draw.line(surf, lane_col, (cx - 5, cy), (cx + 5, cy), 2)
        elif n_conn and s_conn:
            pygame.draw.line(surf, lane_col, (cx, cy - 5), (cx, cy + 5), 2)

    # Raised-road viaduct parapet edge highlight
    if tile.road_raised:
        parapet = (56, 189, 248)
        if w_conn or e_conn:
            pygame.draw.line(surf, parapet, (rect.x, cy - half_sw + 1), (rect.right, cy - half_sw + 1), 2)
            pygame.draw.line(surf, parapet, (rect.x, cy + half_sw - 1), (rect.right, cy + half_sw - 1), 2)
        if n_conn or s_conn:
            pygame.draw.line(surf, parapet, (cx - half_sw + 1, rect.y), (cx - half_sw + 1, rect.bottom), 2)
            pygame.draw.line(surf, parapet, (cx + half_sw - 1, rect.y), (cx + half_sw - 1, rect.bottom), 2)

    if drain_inline:
        _draw_compact_grate(surf, pygame.Rect(cx - 10, cy + half_rd - 9, 20, 8), tile.drain_clogged)


def _draw_bridge_crossing(surf: pygame.Surface, rect: pygame.Rect, orientation: str) -> None:
    """Render an overhead concrete bridge spanning the canal between two road banks."""
    s = rect.width
    cx, cy = rect.center
    deck_w = int(s * 0.62)
    rd_w = int(s * 0.46)

    if orientation == "ew":
        # Cast shadow onto canal water south of the bridge
        pygame.draw.rect(surf, (10, 46, 74), (rect.x, cy - deck_w // 2 + 5, s, deck_w + 2))
        # Bridge abutments & concrete deck
        pygame.draw.rect(surf, (158, 166, 176), (rect.x, cy - deck_w // 2, s, deck_w))
        pygame.draw.rect(surf, (58, 66, 80), (rect.x, cy - rd_w // 2, s, rd_w))
        # Guardrails
        pygame.draw.line(surf, (214, 222, 232), (rect.x, cy - deck_w // 2 + 2), (rect.right, cy - deck_w // 2 + 2), 2)
        pygame.draw.line(surf, (214, 222, 232), (rect.x, cy + deck_w // 2 - 2), (rect.right, cy + deck_w // 2 - 2), 2)
        # Center dashed line
        pygame.draw.line(surf, (224, 186, 84), (rect.x + 6, cy), (rect.x + 20, cy), 2)
        pygame.draw.line(surf, (224, 186, 84), (cx - 7, cy), (cx + 7, cy), 2)
        pygame.draw.line(surf, (224, 186, 84), (rect.right - 20, cy), (rect.right - 6, cy), 2)
    else:
        pygame.draw.rect(surf, (10, 46, 74), (cx - deck_w // 2 + 5, rect.y, deck_w + 2, s))
        pygame.draw.rect(surf, (158, 166, 176), (cx - deck_w // 2, rect.y, deck_w, s))
        pygame.draw.rect(surf, (58, 66, 80), (cx - rd_w // 2, rect.y, rd_w, s))
        pygame.draw.line(surf, (214, 222, 232), (cx - deck_w // 2 + 2, rect.y), (cx - deck_w // 2 + 2, rect.bottom), 2)
        pygame.draw.line(surf, (214, 222, 232), (cx + deck_w // 2 - 2, rect.y), (cx + deck_w // 2 - 2, rect.bottom), 2)
        pygame.draw.line(surf, (224, 186, 84), (cx, rect.y + 6), (cx, rect.y + 20), 2)
        pygame.draw.line(surf, (224, 186, 84), (cx, cy - 7), (cx, cy + 7), 2)
        pygame.draw.line(surf, (224, 186, 84), (cx, rect.bottom - 20), (cx, rect.bottom - 6), 2)


def _draw_compact_grate(surf: pygame.Surface, box: pygame.Rect, clogged: bool) -> None:
    """Draw a subtle steel stormwater grate (with amber debris tint when clogged)."""
    frame_col = (146, 108, 56) if clogged else (88, 114, 136)
    slit_col = (245, 158, 11) if clogged else (56, 189, 248)
    pygame.draw.rect(surf, (32, 42, 54), box, border_radius=2)
    pygame.draw.rect(surf, frame_col, box, width=1, border_radius=2)
    step = max(3, box.width // 5)
    for x in range(box.x + 3, box.right - 2, step):
        pygame.draw.line(surf, slit_col, (x, box.y + 2), (x, box.bottom - 3), 1)
    if clogged:
        # Subtle silt/leaf debris dot on corner of clogged inlet
        pygame.draw.circle(surf, (217, 119, 6), (box.right - 3, box.y + 3), 2)


def _draw_drainage_tile(surf: pygame.Surface, rect: pygame.Rect, grid: list[list[TileState]], tile: TileState) -> None:
    """Render drainage infrastructure integrated cleanly with nearby roads or as compact catch basins."""
    r, c = tile.row, tile.col
    s = rect.width
    cx, cy = rect.center

    # If inline between two road tiles along a street corridor, blend seamlessly as paved road + storm grate
    ew_inline = _neighbor_type(grid, r, c, 0, -1) == "road" and _neighbor_type(grid, r, c, 0, 1) == "road"
    ns_inline = _neighbor_type(grid, r, c, -1, 0) == "road" and _neighbor_type(grid, r, c, 1, 0) == "road"
    if ew_inline or ns_inline:
        _draw_road_tile(surf, rect, grid, tile, drain_inline=True)
        return

    # Otherwise render a compact concrete stormwater catch-basin apron connected by service strip to adjacent road
    apron = pygame.Rect(rect.x + int(s * 0.14), rect.y + int(s * 0.14), int(s * 0.72), int(s * 0.72))
    # Service apron extension toward adjacent road
    if _neighbor_type(grid, r, c, -1, 0) == "road":
        pygame.draw.rect(surf, (96, 106, 118), (cx - 12, rect.y, 24, apron.y - rect.y + 4))
    if _neighbor_type(grid, r, c, 1, 0) == "road":
        pygame.draw.rect(surf, (96, 106, 118), (cx - 12, apron.bottom - 4, 24, rect.bottom - apron.bottom + 4))
    if _neighbor_type(grid, r, c, 0, -1) == "road":
        pygame.draw.rect(surf, (96, 106, 118), (rect.x, cy - 12, apron.x - rect.x + 4, 24))
    if _neighbor_type(grid, r, c, 0, 1) == "road":
        pygame.draw.rect(surf, (96, 106, 118), (apron.right - 4, cy - 12, rect.right - apron.right + 4, 24))

    pygame.draw.rect(surf, (108, 116, 126), apron, border_radius=6)
    pygame.draw.rect(surf, (76, 84, 96), apron, width=1, border_radius=6)
    # Recessed drainage basin & steel grates
    grate = apron.inflate(-14, -18)
    _draw_compact_grate(surf, grate, tile.drain_clogged)

    # Small corner vegetation or manhole cap
    pygame.draw.circle(surf, (132, 140, 150), (apron.x + 8, apron.y + 8), 3)
    if tile.drain_clogged:
        pygame.draw.circle(surf, (180, 110, 42), (apron.right - 9, apron.bottom - 9), 4)


def _draw_tree(surf: pygame.Surface, x: int, y: int, radius: int, h: int) -> None:
    """Draw an overhead tree canopy with drop shadow and sunlit leaf highlights."""
    pygame.draw.circle(surf, (24, 38, 28), (x + 3, y + 3), radius)
    dark_leaf = (28, 106, 56) if (h % 2) else (34, 118, 62)
    mid_leaf = (46, 148, 78) if (h % 2) else (56, 162, 86)
    hi_leaf = (88, 190, 108)
    pygame.draw.circle(surf, dark_leaf, (x, y), radius)
    pygame.draw.circle(surf, mid_leaf, (x - 1, y - 1), max(2, int(radius * 0.78)))
    pygame.draw.circle(surf, hi_leaf, (x - max(1, radius // 4), y - max(1, radius // 4)), max(2, radius // 3))


def _draw_park_tile(surf: pygame.Surface, rect: pygame.Rect, tile: TileState, *, layer: str = "all") -> None:
    """Draw manicured urban park with grass gradient, curved footpaths, plaza, and tree canopies."""
    s = rect.width
    h = _cell_hash(tile.row, tile.col, 33)
    if layer != "protrusion":
        lawn = pygame.Rect(rect.x + 3, rect.y + 3, s - 6, s - 6)
        pygame.draw.rect(surf, (44, 106, 60), lawn, border_radius=6)
        pygame.draw.rect(surf, (56, 124, 70), lawn.inflate(-8, -8), border_radius=5)

        # Curved gravel walking paths
        path_col = (162, 158, 144)
        if h % 2 == 0:
            pts = [(rect.x + 6, rect.y + int(s * 0.72)), (rect.centerx, rect.centery), (rect.right - 6, rect.y + int(s * 0.28))]
        else:
            pts = [(rect.x + int(s * 0.28), rect.y + 6), (rect.centerx, rect.centery), (rect.x + int(s * 0.74), rect.bottom - 6)]
        pygame.draw.lines(surf, path_col, False, pts, 5)
        pygame.draw.circle(surf, (176, 170, 156), rect.center, 7)

    # Organic tree canopies placed around path
    tree_specs = [
        (rect.x + int(s * 0.24), rect.y + int(s * 0.26), 9),
        (rect.x + int(s * 0.75), rect.y + int(s * 0.72), 8),
        (rect.x + int(s * 0.76), rect.y + int(s * 0.25), 7),
        (rect.x + int(s * 0.25), rect.y + int(s * 0.76), 7),
    ]
    for idx, (tx, ty, rad) in enumerate(tree_specs):
        if idx == 3 and (h % 3 == 0):
            continue
        _draw_tree(surf, tx, ty, rad, h + idx)


def _draw_retention_pond(surf: pygame.Surface, rect: pygame.Rect, tile: TileState, *, layer: str = "all") -> None:
    """Draw an excavated stormwater retention basin surrounded by riprap rim & vegetation."""
    if layer != "protrusion":
        if tile.tile_type == "park":
            pygame.draw.rect(surf, (46, 110, 62), rect.inflate(-4, -4), border_radius=7)
        else:
            pygame.draw.rect(surf, (84, 92, 74), rect.inflate(-4, -4), border_radius=7)

        # Terraced stone berm & vegetated swale edge
        rim = rect.inflate(-14, -14)
        pygame.draw.rect(surf, (124, 134, 142), rim, border_radius=12)
        swale = rim.inflate(-6, -6)
        pygame.draw.rect(surf, (46, 128, 86), swale, border_radius=10)
        pool = swale.inflate(-6, -6)
        pygame.draw.rect(surf, (18, 108, 156), pool, border_radius=8)
        pygame.draw.rect(surf, (38, 154, 206), pool.inflate(-8, -8), border_radius=6)
        # Weir spillway notch on low side
        pygame.draw.rect(surf, (148, 160, 174), (rect.centerx - 6, rim.bottom - 4, 12, 6), border_radius=2)

    # Corner trees on park ponds
    if tile.tile_type == "park":
        _draw_tree(surf, rect.x + 11, rect.y + 11, 6, tile.row + tile.col)
        _draw_tree(surf, rect.right - 11, rect.bottom - 11, 6, tile.row * 3)


def _draw_empty_plot(surf: pygame.Surface, rect: pygame.Rect, tile: TileState) -> None:
    """Draw realistic undeveloped graded earthen parcel with survey stakes and scrub."""
    s = rect.width
    h = _cell_hash(tile.row, tile.col, 55)
    plot = rect.inflate(-6, -6)
    pygame.draw.rect(surf, (104, 96, 80), plot, border_radius=4)
    pygame.draw.rect(surf, (118, 108, 90), plot.inflate(-8, -8), border_radius=3)

    # Subtle property fence & survey corner stakes
    pygame.draw.rect(surf, (82, 78, 68), plot, width=1, border_radius=4)
    for corner in (plot.topleft, (plot.right - 2, plot.top), (plot.left, plot.bottom - 2), (plot.right - 2, plot.bottom - 2)):
        pygame.draw.rect(surf, (156, 146, 124), (*corner, 2, 2))

    # Wild scrub tufts & subtle soil tire tracks / gravel pile
    pygame.draw.circle(surf, (76, 108, 64), (plot.x + 9, plot.y + 10), 4)
    pygame.draw.circle(surf, (72, 102, 62), (plot.right - 10, plot.bottom - 10), 5)
    if h % 2 == 0:
        pygame.draw.rect(surf, (132, 126, 114), (plot.x + int(s * 0.25), plot.y + int(s * 0.30), 14, 9), border_radius=2)
    else:
        pygame.draw.circle(surf, (86, 116, 70), (plot.centerx + 4, plot.centery - 4), 4)


def _draw_pitched_house(
    surf: pygame.Surface,
    b_rect: pygame.Rect,
    base_rgb: tuple[int, int, int],
    relocated: bool,
    horizontal_ridge: bool,
) -> None:
    """Render an orthographic pitched-roof house with drop shadow and shaded ridge slope."""
    # Drop shadow
    pygame.draw.rect(surf, (26, 34, 42), b_rect.move(3, 3), border_radius=2)
    if relocated:
        lit = (88, 98, 112)
        shade = (68, 76, 88)
        ridge = (114, 126, 140)
    else:
        lit = base_rgb
        shade = (max(0, base_rgb[0] - 28), max(0, base_rgb[1] - 28), max(0, base_rgb[2] - 28))
        ridge = (min(255, base_rgb[0] + 24), min(255, base_rgb[1] + 24), min(255, base_rgb[2] + 24))

    pygame.draw.rect(surf, lit, b_rect, border_radius=2)
    if horizontal_ridge:
        lower = pygame.Rect(b_rect.x, b_rect.centery, b_rect.width, b_rect.height - b_rect.height // 2)
        pygame.draw.rect(surf, shade, lower, border_radius=1)
        pygame.draw.line(surf, ridge, (b_rect.x + 2, b_rect.centery), (b_rect.right - 3, b_rect.centery), 2)
    else:
        right_half = pygame.Rect(b_rect.centerx, b_rect.y, b_rect.width - b_rect.width // 2, b_rect.height)
        pygame.draw.rect(surf, shade, right_half, border_radius=1)
        pygame.draw.line(surf, ridge, (b_rect.centerx, b_rect.y + 2), (b_rect.centerx, b_rect.bottom - 3), 2)
    pygame.draw.rect(surf, (44, 48, 56), b_rect, width=1, border_radius=2)


def _draw_commercial_block(
    surf: pygame.Surface,
    parcel: pygame.Rect,
    h: int,
    relocated: bool,
    *,
    layer: str = "all",
) -> None:
    """Render a larger Central-district commercial/civic building with HVAC units & parking."""
    if layer != "protrusion":
        # Concrete plaza / parking pad base (floodable ground plane)
        pygame.draw.rect(surf, (92, 98, 108), parcel, border_radius=4)
        bay_y = parcel.bottom - 9
        for px in range(parcel.x + 8, parcel.right - 8, 9):
            pygame.draw.line(surf, (148, 154, 164), (px, bay_y), (px, parcel.bottom - 3), 1)

    # Main commercial building footprint (protrudes above shallow/moderate floodwater)
    w_main = int(parcel.width * 0.78)
    h_main = int(parcel.height * 0.68)
    b_main = pygame.Rect(parcel.x + 5, parcel.y + 5, w_main, h_main)
    if layer != "protrusion":
        pygame.draw.rect(surf, (24, 30, 40), b_main.move(4, 4), border_radius=3)

    if relocated:
        roof = (82, 92, 106)
        trim = (108, 120, 134)
        sky = (56, 168, 126)
    else:
        palettes = [
            ((118, 128, 142), (154, 164, 178), (82, 148, 196)),
            ((134, 126, 118), (168, 160, 150), (96, 162, 198)),
            ((98, 114, 136), (138, 156, 178), (104, 176, 212)),
        ]
        roof, trim, sky = palettes[h % len(palettes)]

    pygame.draw.rect(surf, roof, b_main, border_radius=3)
    pygame.draw.rect(surf, trim, b_main, width=2, border_radius=3)

    # Rooftop mechanical penthouse & HVAC units + skylight
    pent = b_main.inflate(-14, -14)
    pygame.draw.rect(surf, (max(0, roof[0] - 18), max(0, roof[1] - 18), max(0, roof[2] - 18)), pent, border_radius=2)
    pygame.draw.rect(surf, sky, (b_main.x + 7, b_main.y + 7, 10, 7), border_radius=1)
    pygame.draw.rect(surf, (172, 180, 190), (b_main.right - 15, b_main.y + 8, 7, 7), border_radius=1)
    pygame.draw.rect(surf, (172, 180, 190), (b_main.right - 15, b_main.y + 18, 7, 5), border_radius=1)


def _draw_urban_building_tile(
    surf: pygame.Surface,
    rect: pygame.Rect,
    grid: list[list[TileState]],
    tile: TileState,
    *,
    layer: str = "all",
) -> None:
    """Render residential neighborhood plots or Central commercial blocks seamlessly."""
    r, c = tile.row, tile.col
    s = rect.width
    h = _cell_hash(r, c, 77)
    parcel = rect.inflate(-6, -6)

    # Central transit spine (especially flanking row 6 & row 9) mixes larger commercial blocks
    is_central_commercial = (
        tile.district_id == "CENTRAL"
        and (
            _neighbor_type(grid, r, c, -1, 0) == "road"
            or _neighbor_type(grid, r, c, 1, 0) == "road"
            or (h % 3 != 0)
        )
    )
    if is_central_commercial:
        _draw_commercial_block(surf, parcel, h, tile.residents_relocated, layer=layer)
    else:
        if layer != "protrusion":
            # Residential plot: compound courtyard + lawn + gardens (floodable ground plane)
            yard_col = (74, 102, 68) if tile.district_id == "NORTH" else (68, 96, 66)
            wall_col = (128, 124, 114) if not tile.residents_relocated else (88, 94, 102)
            pygame.draw.rect(surf, yard_col, parcel, border_radius=4)
            pygame.draw.rect(surf, wall_col, parcel, width=1, border_radius=4)
            pygame.draw.rect(surf, (142, 138, 128), (parcel.x + 6, parcel.centery - 3, parcel.width - 12, 6), border_radius=2)

        roof_palettes = [
            (176, 94, 70),   # Terracotta tile
            (164, 122, 74),  # Warm ochre / sandstone
            (116, 132, 152), # Slate blue-grey
            (156, 86, 78),   # Brick clay
            (88, 134, 138),  # Coastal teal corrugated roof
        ]

        if tile.district_id == "SOUTH" or (h % 2 == 0):
            # 3-building cluster
            b1 = pygame.Rect(parcel.x + 5, parcel.y + 5, int(s * 0.34), int(s * 0.32))
            b2 = pygame.Rect(parcel.right - int(s * 0.36) - 4, parcel.y + 6, int(s * 0.34), int(s * 0.28))
            b3 = pygame.Rect(parcel.x + 8, parcel.bottom - int(s * 0.32) - 4, int(s * 0.44), int(s * 0.28))
            boxes = [(b1, 0, True), (b2, 1, False), (b3, 2, True)]
        else:
            # 2 larger North townhome villas + garden tree
            b1 = pygame.Rect(parcel.x + 6, parcel.y + 6, int(s * 0.42), int(s * 0.36))
            b2 = pygame.Rect(parcel.right - int(s * 0.42) - 5, parcel.bottom - int(s * 0.38) - 5, int(s * 0.40), int(s * 0.34))
            boxes = [(b1, 0, True), (b2, 2, False)]

        for b_rect, p_off, horiz in boxes:
            col = roof_palettes[(h + p_off) % len(roof_palettes)]
            _draw_pitched_house(surf, b_rect, col, tile.residents_relocated, horiz)

        # Yard garden shrub / tree
        _draw_tree(surf, parcel.right - 10, parcel.y + int(s * 0.62), 5, h)

    if tile.residents_relocated:
        # Subtle emerald evacuation badge tucked in upper-right corner of compound
        badge = pygame.Rect(rect.right - 14, rect.y + 4, 10, 10)
        pygame.draw.circle(surf, (16, 185, 129), badge.center, 5)
        pygame.draw.circle(surf, (236, 253, 245), badge.center, 2)


class CityMapView:
    """Top-down orthographic renderer and hitbox handler for the 15x15 Navapur city map."""

    def __init__(
        self,
        origin_x: int,
        origin_y: int,
        tile_size: int = 36,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        on_expand: Optional[object] = None,
    ) -> None:
        self._box_x = int(origin_x)
        self._box_y = int(origin_y)
        vw = int(width) if width is not None else int(tile_size * 15)
        vh = int(height) if height is not None else int(tile_size * 15)
        if width is not None or height is not None:
            tile_size = max(12, min(vw, vh) // 15)
        self.tile_size = tile_size
        self.grid_px = tile_size * 15
        self.bounds = pygame.Rect(self._box_x, self._box_y, vw, vh)
        self.origin_x = self._box_x + (vw - self.grid_px) // 2 if (width is not None or height is not None) else self._box_x
        self.origin_y = self._box_y + (vh - self.grid_px) // 2 if (width is not None or height is not None) else self._box_y
        self.hovered_tile: Optional[tuple[int, int]] = None
        self.show_grid: bool = True
        self.show_district_labels: bool = True
        self.show_expand_button: bool = True
        self.on_expand = on_expand
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.traffic_enabled: bool = True
        self.env_animation_enabled: bool = True
        self.weather_enabled: bool = True
        self._anim_time = 0.0
        self._overlay_surface: Optional[pygame.Surface] = None
        self._cached_base_key: Optional[tuple] = None
        self._cached_base_surface: Optional[pygame.Surface] = None
        self._cached_protrusion_surface: Optional[pygame.Surface] = None
        self._protrusion_mask: Optional[np.ndarray] = None
        self._wall_foam_ring: Optional[np.ndarray] = None
        self._bridge_mask: Optional[np.ndarray] = None
        self._canal_mask: Optional[np.ndarray] = None
        self._raised_road_mask: Optional[np.ndarray] = None
        self._water_renderer = ContinuousWaterRenderer()
        self._canal_coords: list[tuple[int, int, bool]] = []
        self.btn_expand = Button(
            rect=pygame.Rect(self.bounds.left + 8, self.bounds.bottom - 32, 90, 24),
            text="Full Map",
            on_click=self._trigger_expand,
            font_size=12,
            radius=6,
        )

    def _trigger_expand(self) -> None:
        if self.on_expand is not None:
            self.on_expand()

    def set_on_expand(self, callback: Optional[object]) -> None:
        self.on_expand = callback

    def set_controls_visible(
        self,
        *,
        zoom: Optional[bool] = None,
        living: Optional[bool] = None,
        expand: Optional[bool] = None,
    ) -> None:
        if expand is not None:
            self.show_expand_button = bool(expand)

    def set_bounds(
        self,
        origin_x: int,
        origin_y: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._box_x = int(origin_x)
        self._box_y = int(origin_y)
        vw = int(width) if width is not None else self.bounds.width
        vh = int(height) if height is not None else self.bounds.height
        new_ts = max(12, min(vw, vh) // 15)
        if new_ts != self.tile_size:
            self.tile_size = new_ts
            self.grid_px = new_ts * 15
            self._cached_base_key = None
        self.bounds = pygame.Rect(self._box_x, self._box_y, vw, vh)
        self.origin_x = self._box_x + (vw - self.grid_px) // 2
        self.origin_y = self._box_y + (vh - self.grid_px) // 2
        self.btn_expand.rect.topleft = (self.bounds.left + 8, self.bounds.bottom - 32)

    def reset_camera(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def zoom_by(self, factor: float, anchor_pos: Optional[tuple[int, int]] = None) -> None:
        return None

    def pan_by(self, dx: float, dy: float) -> None:
        return None

    def toggle_district_labels(self) -> bool:
        self.show_district_labels = not self.show_district_labels
        return self.show_district_labels

    def toggle_traffic(self) -> bool:
        self.traffic_enabled = not self.traffic_enabled
        return self.traffic_enabled

    def toggle_env_animation(self) -> bool:
        self.env_animation_enabled = not self.env_animation_enabled
        return self.env_animation_enabled

    def toggle_weather(self) -> bool:
        self.weather_enabled = not self.weather_enabled
        return self.weather_enabled

    def toggle_grid(self) -> bool:
        """Toggle the subtle editing grid overlay and return the new state."""
        self.show_grid = not self.show_grid
        return self.show_grid

    def _get_overlay_surface(self, width: int, height: int) -> pygame.Surface:
        if self._overlay_surface is None or self._overlay_surface.get_size() != (width, height):
            self._overlay_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        return self._overlay_surface

    def tile_at_pos(self, pos: tuple[int, int]) -> Optional[tuple[int, int]]:
        """Return (row, col) under mouse coordinates, or None if outside grid."""
        if not self.bounds.collidepoint(pos):
            return None
        col = (pos[0] - self.origin_x) // self.tile_size
        row = (pos[1] - self.origin_y) // self.tile_size
        if 0 <= row < 15 and 0 <= col < 15:
            return (row, col)
        return None

    def tile_rect(self, row: int, col: int) -> pygame.Rect:
        return pygame.Rect(
            self.origin_x + col * self.tile_size,
            self.origin_y + row * self.tile_size,
            self.tile_size,
            self.tile_size,
        )

    def handle_event(self, event: pygame.event.Event, city_state: CityState) -> Optional[tuple[int, int]]:
        """Handle mouse hover, expand button, and click selection. Returns newly selected (row, col) if clicked."""
        if (
            self.show_expand_button
            and self.on_expand is not None
            and event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)
            and getattr(event, "button", None) == 1
        ):
            if self.btn_expand.handle_event(event) or self.btn_expand.rect.collidepoint(event.pos):
                return None
        if event.type == pygame.MOUSEMOTION:
            if self.show_expand_button and self.on_expand is not None and self.btn_expand.rect.collidepoint(event.pos):
                self.hovered_tile = None
            else:
                self.hovered_tile = self.tile_at_pos(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            clicked = self.tile_at_pos(event.pos)
            if clicked is not None:
                city_state.selected_tile = clicked
                return clicked
        return None

    def update(self, dt: float) -> None:
        self._anim_time += dt
        mouse_pos = pygame.mouse.get_pos()
        if self.show_expand_button and self.on_expand is not None:
            self.btn_expand.update(dt, mouse_pos)
            if self.btn_expand.rect.collidepoint(mouse_pos):
                self.hovered_tile = None
                return
        self.hovered_tile = self.tile_at_pos(mouse_pos)

    def _build_state_cache_key(self, city_state: CityState) -> tuple:
        return (
            self.tile_size,
            city_state.grid_size,
            tuple(
                (
                    t.tile_type,
                    t.district_id,
                    t.drain_clogged,
                    t.has_retention_pond,
                    t.road_raised,
                    t.residents_relocated,
                )
                for row in city_state.grid
                for t in row
            ),
        )

    def _ensure_cached_city_surface(self, city_state: CityState) -> pygame.Surface:
        """Render and cache 2x-supersampled orthographic city base when tile state changes."""
        key = self._build_state_cache_key(city_state)
        if self._cached_base_key == key and self._cached_base_surface is not None:
            return self._cached_base_surface

        n = city_state.grid_size
        grid = city_state.grid
        hs = _SUPERSAMPLE_TILE_PX
        hi_surf = pygame.Surface((n * hs, n * hs)).convert() if pygame.display.get_surface() else pygame.Surface((n * hs, n * hs))

        # 1. Ground terrain biome
        for r in range(n):
            for c in range(n):
                _draw_ground_biome(hi_surf, pygame.Rect(c * hs, r * hs, hs, hs), grid[r][c])

        # 2. Central continuous canal & riverbanks
        canal_list: list[tuple[int, int, bool]] = []
        for r in range(n):
            for c in range(n):
                t = grid[r][c]
                if t.tile_type == "water":
                    _draw_canal_tile(hi_surf, pygame.Rect(c * hs, r * hs, hs, hs), grid, t)
                    is_br, _ = _is_bridge_tile(grid, r, c)
                    canal_list.append((r, c, is_br))
        self._canal_coords = canal_list

        # 3. Road network & street drainage inlets
        for r in range(n):
            for c in range(n):
                t = grid[r][c]
                t_rect = pygame.Rect(c * hs, r * hs, hs, hs)
                if t.tile_type == "road" and not t.has_retention_pond:
                    _draw_road_tile(hi_surf, t_rect, grid, t)
                elif t.tile_type == "drainage" and not t.has_retention_pond:
                    _draw_drainage_tile(hi_surf, t_rect, grid, t)

        # 4. Bridges spanning across water canal
        for r, c, is_br in canal_list:
            if is_br:
                _, orient = _is_bridge_tile(grid, r, c)
                _draw_bridge_crossing(hi_surf, pygame.Rect(c * hs, r * hs, hs, hs), orient)

        # 5. Parks, empty plots, retention ponds, and residential/commercial buildings
        for r in range(n):
            for c in range(n):
                t = grid[r][c]
                t_rect = pygame.Rect(c * hs, r * hs, hs, hs)
                if t.has_retention_pond:
                    _draw_retention_pond(hi_surf, t_rect, t)
                elif t.tile_type == "park":
                    _draw_park_tile(hi_surf, t_rect, t)
                elif t.tile_type == "empty":
                    _draw_empty_plot(hi_surf, t_rect, t)
                elif t.tile_type == "residential":
                    _draw_urban_building_tile(hi_surf, t_rect, grid, t)

        target_size = (n * self.tile_size, n * self.tile_size)
        if target_size == hi_surf.get_size():
            scaled = hi_surf
        else:
            scaled = pygame.transform.smoothscale(hi_surf, target_size)

        self._cached_base_key = key
        self._cached_base_surface = scaled

        # 6. Build protrusion overlay (rooftops, bridges, tree canopies) & flood masks
        hi_prot = pygame.Surface((n * hs, n * hs), pygame.SRCALPHA)
        for r, c, is_br in canal_list:
            if is_br:
                _, orient = _is_bridge_tile(grid, r, c)
                _draw_bridge_crossing(hi_prot, pygame.Rect(c * hs, r * hs, hs, hs), orient)

        for r in range(n):
            for c in range(n):
                t = grid[r][c]
                t_rect = pygame.Rect(c * hs, r * hs, hs, hs)
                if t.has_retention_pond:
                    _draw_retention_pond(hi_prot, t_rect, t, layer="protrusion")
                elif t.tile_type == "park":
                    _draw_park_tile(hi_prot, t_rect, t, layer="protrusion")
                elif t.tile_type == "residential":
                    _draw_urban_building_tile(hi_prot, t_rect, grid, t, layer="protrusion")

        if target_size == hi_prot.get_size():
            prot_scaled = hi_prot
        else:
            prot_scaled = pygame.transform.smoothscale(hi_prot, target_size)
        if pygame.display.get_surface() is not None:
            prot_scaled = prot_scaled.convert_alpha()
        self._cached_protrusion_surface = prot_scaled

        # Extract [y, x] boolean masks once per city state change for zero-loop water shading
        ts = self.tile_size
        prot_alpha = pygame.surfarray.array_alpha(prot_scaled).T
        self._protrusion_mask = prot_alpha > 128
        self._wall_foam_ring = _dilate_mask(self._protrusion_mask, radius=2) & (~self._protrusion_mask)

        canal_mask = np.zeros((self.grid_px, self.grid_px), dtype=bool)
        bridge_mask = np.zeros((self.grid_px, self.grid_px), dtype=bool)
        raised_mask = np.zeros((self.grid_px, self.grid_px), dtype=bool)
        bank_inset = max(2, int(ts * 0.14))
        for r in range(n):
            y0, y1 = r * ts, (r + 1) * ts
            for c in range(n):
                x0, x1 = c * ts, (c + 1) * ts
                t = grid[r][c]
                if t.tile_type == "water":
                    iy0 = y0 if _neighbor_type(grid, r, c, -1, 0) == "water" else y0 + bank_inset
                    iy1 = y1 if _neighbor_type(grid, r, c, 1, 0) == "water" else y1 - bank_inset
                    ix0 = x0 if _neighbor_type(grid, r, c, 0, -1) == "water" else x0 + bank_inset
                    ix1 = x1 if _neighbor_type(grid, r, c, 0, 1) == "water" else x1 - bank_inset
                    if iy1 > iy0 and ix1 > ix0:
                        canal_mask[iy0:iy1, ix0:ix1] = True
                    is_br, orient = _is_bridge_tile(grid, r, c)
                    if is_br:
                        deck_w = int(ts * 0.62)
                        if orient == "ew":
                            cy = (y0 + y1) // 2
                            bridge_mask[max(y0, cy - deck_w // 2):min(y1, cy + deck_w // 2), x0:x1] = True
                        else:
                            cx = (x0 + x1) // 2
                            bridge_mask[y0:y1, max(x0, cx - deck_w // 2):min(x1, cx + deck_w // 2)] = True
                elif t.tile_type == "road" and t.road_raised:
                    raised_mask[y0:y1, x0:x1] = True

        self._canal_mask = canal_mask
        self._bridge_mask = bridge_mask
        self._raised_road_mask = raised_mask
        self._water_renderer.invalidate()
        return scaled

    def draw(
        self,
        surface: pygame.Surface,
        city_state: CityState,
        heatmap_matrix: Optional[np.ndarray] = None,
        water_matrix: Optional[np.ndarray] = None,
        show_selection: bool = True,
        placement_eligibility: Optional[dict[tuple[int, int], bool]] = None,
        deployment_flash: Optional[tuple[int, int, float]] = None,
        comparison_markers: Optional[list[tuple[int, int]]] = None,
        best_marker: Optional[tuple[int, int]] = None,
    ) -> None:
        """Draw the cohesive top-down city, animated water, flood/AI overlays, and selectors."""
        frame = self.bounds.inflate(8, 8)
        pygame.draw.rect(surface, COLORS.BG_DEEP, frame, border_radius=10)
        pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, frame, width=2, border_radius=10)

        grid_tl = (self.origin_x, self.origin_y)
        # 1. Blit pre-rendered orthographic city base
        base_surface = self._ensure_cached_city_surface(city_state)
        surface.blit(base_surface, grid_tl)

        # 2. Animated water drift along non-bridge canal tiles
        for r, c, is_br in self._canal_coords:
            rect = self.tile_rect(r, c)
            if not is_br:
                shift = int((self._anim_time * 12 + r * 5) % max(4, rect.height // 3))
                y1 = rect.y + 6 + shift
                y2 = rect.y + rect.height // 2 + (shift // 2)
                if rect.y + 4 < y1 < rect.bottom - 4:
                    pygame.draw.line(surface, (82, 198, 248), (rect.x + 6, y1), (rect.right - 7, y1), 1)
                if rect.y + 4 < y2 < rect.bottom - 4:
                    pygame.draw.line(surface, (56, 178, 228), (rect.x + 9, y2), (rect.right - 9, y2), 1)

        # 3. Optional AI Risk Heatmap or Continuous Simulator Flood Visualization
        if heatmap_matrix is not None:
            for r in range(city_state.grid_size):
                for c in range(city_state.grid_size):
                    tile = city_state.grid[r][c]
                    rect = self.tile_rect(r, c)
                    risk = float(heatmap_matrix[r, c])
                    if risk < -0.5 or math.isnan(risk):
                        continue
                    if tile.tile_type != "water" or risk > 0.01:
                        self._draw_risk_overlay(surface, rect, risk)

        if water_matrix is not None and self._cached_base_key is not None:
            wdata = self._water_renderer.get_water_render_data(
                water_matrix,
                city_state,
                self.grid_px,
                self.tile_size,
                geometry_key=self._cached_base_key,
                protrusion_mask=self._protrusion_mask,
                bridge_mask=self._bridge_mask,
                canal_mask=self._canal_mask,
                raised_road_mask=self._raised_road_mask,
                wall_foam_ring=self._wall_foam_ring,
            )
            if wdata is not None:
                surface.blit(wdata.surface, grid_tl)
                self._draw_water_ripples(surface, wdata.ripple_anchors)
                if self._cached_protrusion_surface is not None:
                    surface.blit(self._cached_protrusion_surface, grid_tl)
                if wdata.deep_mask_surface is not None:
                    surface.blit(wdata.deep_mask_surface, grid_tl)

        # 4. Subtle optional tile grid overlay for editing & coordinate alignment
        if self.show_grid:
            grid_ov = self._get_overlay_surface(self.grid_px, self.grid_px)
            grid_ov.fill((0, 0, 0, 0))
            line_col = (226, 236, 248, 24)
            for i in range(1, city_state.grid_size):
                pos = i * self.tile_size
                pygame.draw.line(grid_ov, line_col, (pos, 0), (pos, self.grid_px), 1)
                pygame.draw.line(grid_ov, line_col, (0, pos), (self.grid_px, pos), 1)
            surface.blit(grid_ov, grid_tl)

        if self.show_district_labels:
            self._draw_district_boundaries(surface, city_state)

        if placement_eligibility is not None:
            place_ov = self._get_overlay_surface(self.grid_px, self.grid_px)
            place_ov.fill((0, 0, 0, 0))
            pulse = 0.5 + 0.5 * math.sin(self._anim_time * 5.0)
            elig_col = (24, 224, 152, int(80 + 40 * pulse))
            inelig_col = (8, 12, 22, 120)
            for r in range(city_state.grid_size):
                for c in range(city_state.grid_size):
                    ok = bool(placement_eligibility.get((r, c), False))
                    local_r = pygame.Rect(c * self.tile_size, r * self.tile_size, self.tile_size, self.tile_size)
                    if ok:
                        place_ov.fill(elig_col, local_r)
                        pygame.draw.rect(place_ov, (110, 255, 200, 230), local_r, width=2)
                    else:
                        place_ov.fill(inelig_col, local_r)
            surface.blit(place_ov, grid_tl)

        # Hover highlight (crisp corner brackets)
        if self.hovered_tile is not None and show_selection:
            hr, hc = self.hovered_tile
            hrect = self.tile_rect(hr, hc)
            if placement_eligibility is not None:
                ok_hover = bool(placement_eligibility.get((hr, hc), False))
                pygame.draw.rect(surface, (110, 255, 190) if ok_hover else COLORS.DANGER, hrect, width=3)
            else:
                pygame.draw.rect(surface, COLORS.ACCENT_BLUE, hrect, width=2)

        if deployment_flash is not None:
            fr, fc, f_alpha = deployment_flash
            if 0.0 < f_alpha <= 1.0:
                frect = self.tile_rect(fr, fc)
                pygame.draw.rect(surface, (110, 255, 196), frect, width=3)

        # Selected tile animated target brackets
        if city_state.selected_tile is not None and show_selection:
            sr, sc = city_state.selected_tile
            srect = self.tile_rect(sr, sc)
            pulse = int(185 + 70 * math.sin(self._anim_time * 5.0))
            sel_color = (52, min(255, pulse), 192)
            pygame.draw.rect(surface, sel_color, srect, width=2)
            b = max(5, self.tile_size // 5)
            # Corner accents
            for cx0, cy0, dx, dy in (
                (srect.left, srect.top, 1, 1),
                (srect.right - 1, srect.top, -1, 1),
                (srect.left, srect.bottom - 1, 1, -1),
                (srect.right - 1, srect.bottom - 1, -1, -1),
            ):
                pygame.draw.line(surface, (236, 253, 245), (cx0, cy0), (cx0 + dx * b, cy0), 2)
                pygame.draw.line(surface, (236, 253, 245), (cx0, cy0), (cx0, cy0 + dy * b), 2)

        if comparison_markers:
            m_font = get_font(12, bold=True)
            for idx_m, (mr, mc) in enumerate(comparison_markers, start=1):
                is_best = best_marker is not None and (mr, mc) == tuple(best_marker)
                mrect = self.tile_rect(mr, mc)
                ring_col = COLORS.ACCENT_GREEN_BRIGHT if is_best else COLORS.ACCENT_BLUE
                pygame.draw.rect(surface, ring_col, mrect, width=3)
                badge_txt = f"#{idx_m} BEST" if is_best else f"#{idx_m}"
                ts = m_font.render(badge_txt, True, COLORS.WHITE)
                pill = pygame.Rect(mrect.centerx - ts.get_width() // 2 - 4, mrect.y + 2, ts.get_width() + 8, 18)
                pygame.draw.rect(surface, (14, 52, 42) if is_best else (16, 36, 68), pill, border_radius=4)
                surface.blit(ts, (pill.x + 4, pill.y + 2))

        if self.show_expand_button and self.on_expand is not None:
            self.btn_expand.draw(surface)

    def _draw_risk_overlay(self, surface: pygame.Surface, rect: pygame.Rect, risk: float) -> None:
        risk = max(0.0, min(1.0, risk))
        overlay = self._get_overlay_surface(rect.width, rect.height)
        if risk < 0.35:
            color = (16, 185, 129, int(36 + risk * 75))
        elif risk < 0.65:
            color = (245, 158, 11, int(72 + risk * 90))
        else:
            color = (239, 68, 68, int(98 + risk * 102))
        overlay.fill(color)
        surface.blit(overlay, rect.topleft)

    def _draw_water_ripples(
        self,
        surface: pygame.Surface,
        anchors: list[tuple[int, int, float, float]],
    ) -> None:
        """Draw subtle curved water wavelets strictly on flooded street/land spans."""
        if not anchors:
            return
        ox, oy = self.origin_x, self.origin_y
        old_clip = surface.get_clip()
        surface.set_clip(self.bounds)
        t = self._anim_time
        for ax, ay, depth, phase in anchors:
            drift = int(round(math.sin(t * 2.0 + phase) * 2.2))
            bob = int(round(math.cos(t * 1.6 + phase) * 1.1))
            half_len = 3 + (1 if depth >= MODERATE_FLOOD_THRESHOLD_M else 0) + (1 if depth >= DEEP_FLOOD_THRESHOLD_M else 0)
            col = (164, 214, 248) if depth >= DEEP_FLOOD_THRESHOLD_M else (146, 206, 244)
            px = ox + ax + drift
            py = oy + ay + bob
            pts = [
                (px - half_len, py + 1),
                (px, py),
                (px + half_len, py - 1),
            ]
            pygame.draw.lines(surface, col, False, pts, 1)
        surface.set_clip(old_clip)

    def _draw_district_boundaries(self, surface: pygame.Surface, city_state: CityState) -> None:
        """Draw subtle horizontal district boundary dividers and compact left tags."""
        label_font = get_font(11 if self.tile_size < 24 else 12, bold=True)
        for idx, district in enumerate(city_state.districts):
            accent = DISTRICT_ACCENTS.get(district.id, COLORS.ACCENT_BLUE)
            top_y = self.origin_y + district.row_start * self.tile_size
            band_h = (district.row_end - district.row_start + 1) * self.tile_size

            stripe = pygame.Rect(self.origin_x - 6, top_y + 2, 4, band_h - 4)
            pygame.draw.rect(surface, accent, stripe, border_radius=2)

            if idx > 0:
                pygame.draw.line(
                    surface,
                    accent,
                    (self.origin_x, top_y),
                    (self.origin_x + self.grid_px, top_y),
                    1 if self.tile_size < 24 else 2,
                )

            if self.tile_size >= 24:
                tag_surf = label_font.render(district.id, True, COLORS.WHITE)
                pill = pygame.Rect(self.origin_x + 4, top_y + 3, tag_surf.get_width() + 10, 16)
                pygame.draw.rect(surface, (10, 18, 34), pill, border_radius=4)
                pygame.draw.rect(surface, accent, pill, width=1, border_radius=4)
                surface.blit(tag_surf, (pill.x + 5, pill.y + 1))
