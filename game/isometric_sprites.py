"""Procedural 2.5D isometric sprite atlas for FLOODLINE AI.

Generates cached, lighting-consistent orthographic-isometric (2:1 diamond) architectural
and landscape sprites for Navapur's 15x15 grid:
- Warm top-left sunlight, cool blue-slate shaded right faces, SE ground drop shadows.
- 4 North residential styles (pitched villas, townhomes, low-rise courtyard apartments).
- 5 Central commercial/civic styles (glass curtain-wall towers, setback civic blocks,
  high-rise balcony apartments, podium retail/parking, L-shaped arcades).
- 4 South coastal residential styles (compact bungalows, pastel apartments, stilt duplexes).
- 3D layered parks, bushes, park lamps, footpaths, retention basins, drainage hubs,
  empty parcels, and concrete canal bridges.

Original procedural graphics only — no external copyrighted art assets.
"""

from __future__ import annotations

import math
from typing import Optional
import pygame

from game.game_state import TileState


# Canonical high-resolution isometric diamond geometry (exact 2:1 ratio)
CANON_TILE_W = 128
CANON_TILE_H = 64
CANON_HW = CANON_TILE_W * 0.5
CANON_HH = CANON_TILE_H * 0.5

# Sprite canvas size & diamond top-vertex anchor (generous upward headroom for tall towers)
SPRITE_CANON_W = 156
SPRITE_CANON_H = 280
ANCHOR_X = SPRITE_CANON_W * 0.5
ANCHOR_Y = float(SPRITE_CANON_H - CANON_TILE_H - 12)


def cell_hash(row: int, col: int, salt: int = 0) -> int:
    """Deterministic integer hash for stable building and tree variety."""
    x = (row + 1) * 73856093 ^ (col + 1) * 19349663 ^ (salt + 1) * 83492791
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    return abs((x >> 16) ^ x) & 0x7FFFFFFF


def iso_pt(
    u: float,
    v: float,
    z: float = 0.0,
    *,
    ax: float = ANCHOR_X,
    ay: float = ANCHOR_Y,
    hw: float = CANON_HW,
    hh: float = CANON_HH,
) -> tuple[float, float]:
    """Map local diamond coordinates (u in [0,1] NE->SW, v in [0,1] NW->SE, z up) to pixels."""
    return (ax + (v - u) * hw, ay + (u + v) * hh - z)


def _tint(rgb: tuple[int, int, int], factor: float, add: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor + add[0]))),
        max(0, min(255, int(rgb[1] * factor + add[1]))),
        max(0, min(255, int(rgb[2] * factor + add[2]))),
    )


def _draw_shadow_quad(
    surf: pygame.Surface,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    shift_v: float = 0.14,
    shift_u: float = 0.10,
    alpha: int = 78,
) -> None:
    """Cast a consistent SE directional ground drop shadow beneath an elevated structure."""
    pts = [
        iso_pt(u0 + shift_u, v0 + shift_v, 0.0),
        iso_pt(u0 + shift_u, v1 + shift_v, 0.0),
        iso_pt(u1 + shift_u, v1 + shift_v, 0.0),
        iso_pt(u1 + shift_u, v0 + shift_v, 0.0),
    ]
    pygame.draw.polygon(surf, (10, 18, 32, alpha), pts)


def _draw_iso_box(
    surf: pygame.Surface,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    z0: float,
    z1: float,
    top_col: tuple[int, int, int],
    left_col: Optional[tuple[int, int, int]] = None,
    right_col: Optional[tuple[int, int, int]] = None,
    *,
    edge_col: Optional[tuple[int, int, int]] = None,
) -> None:
    """Draw a 3D isometric axis-aligned prism with sunlit left wall, shaded right wall, and top."""
    if left_col is None:
        left_col = _tint(top_col, 0.84, (6, 2, -2))
    if right_col is None:
        right_col = _tint(top_col, 0.62, (-4, 0, 12))

    # Front-left wall (u = u1, v in [v0, v1]) — warm sunlit face
    left_pts = [
        iso_pt(u1, v0, z1),
        iso_pt(u1, v1, z1),
        iso_pt(u1, v1, z0),
        iso_pt(u1, v0, z0),
    ]
    pygame.draw.polygon(surf, left_col, left_pts)

    # Front-right wall (v = v1, u in [u0, u1]) — cool shadow face
    right_pts = [
        iso_pt(u0, v1, z1),
        iso_pt(u1, v1, z1),
        iso_pt(u1, v1, z0),
        iso_pt(u0, v1, z0),
    ]
    pygame.draw.polygon(surf, right_col, right_pts)

    # Top horizontal face (z = z1)
    top_pts = [
        iso_pt(u0, v0, z1),
        iso_pt(u0, v1, z1),
        iso_pt(u1, v1, z1),
        iso_pt(u1, v0, z1),
    ]
    pygame.draw.polygon(surf, top_col, top_pts)

    if edge_col is not None:
        pygame.draw.polygon(surf, edge_col, top_pts, width=1)
        pygame.draw.line(surf, edge_col, iso_pt(u1, v1, z0), iso_pt(u1, v1, z1), 1)
        pygame.draw.line(surf, edge_col, iso_pt(u1, v0, z0), iso_pt(u1, v0, z1), 1)
        pygame.draw.line(surf, edge_col, iso_pt(u0, v1, z0), iso_pt(u0, v1, z1), 1)


def _draw_pitched_roof(
    surf: pygame.Surface,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    z_eave: float,
    ridge_h: float,
    roof_col: tuple[int, int, int],
    *,
    ridge_along_v: bool = True,
    gable_wall_col: tuple[int, int, int] = (212, 206, 194),
) -> None:
    """Draw a 3D isometric sloped pitched roof over (u0..u1, v0..v1)."""
    lit_slope = _tint(roof_col, 1.06, (8, 4, 0))
    shade_slope = _tint(roof_col, 0.72, (-6, 0, 10))
    trim_col = _tint(roof_col, 0.55)
    z_peak = z_eave + ridge_h

    if ridge_along_v:
        um = 0.5 * (u0 + u1)
        # Sunlit slope faces front-left (um -> u1)
        slope_sw = [
            iso_pt(um, v0, z_peak),
            iso_pt(um, v1, z_peak),
            iso_pt(u1, v1, z_eave),
            iso_pt(u1, v0, z_eave),
        ]
        # Back-right slope (u0 -> um)
        slope_ne = [
            iso_pt(u0, v0, z_eave),
            iso_pt(u0, v1, z_eave),
            iso_pt(um, v1, z_peak),
            iso_pt(um, v0, z_peak),
        ]
        # Shaded front-right gable triangle at v = v1
        gable_se = [
            iso_pt(u0, v1, z_eave),
            iso_pt(um, v1, z_peak),
            iso_pt(u1, v1, z_eave),
        ]
        pygame.draw.polygon(surf, shade_slope, slope_ne)
        pygame.draw.polygon(surf, lit_slope, slope_sw)
        pygame.draw.polygon(surf, _tint(gable_wall_col, 0.74, (-4, 0, 10)), gable_se)
        pygame.draw.line(surf, _tint(roof_col, 1.18), iso_pt(um, v0, z_peak), iso_pt(um, v1, z_peak), 2)
        pygame.draw.polygon(surf, trim_col, slope_sw, width=1)
    else:
        vm = 0.5 * (v0 + v1)
        slope_nw = [
            iso_pt(u0, v0, z_eave),
            iso_pt(u0, vm, z_peak),
            iso_pt(u1, vm, z_peak),
            iso_pt(u1, v0, z_eave),
        ]
        slope_se = [
            iso_pt(u0, vm, z_peak),
            iso_pt(u0, v1, z_eave),
            iso_pt(u1, v1, z_eave),
            iso_pt(u1, vm, z_peak),
        ]
        gable_sw = [
            iso_pt(u1, v0, z_eave),
            iso_pt(u1, vm, z_peak),
            iso_pt(u1, v1, z_eave),
        ]
        pygame.draw.polygon(surf, lit_slope, slope_nw)
        pygame.draw.polygon(surf, shade_slope, slope_se)
        pygame.draw.polygon(surf, _tint(gable_wall_col, 0.88), gable_sw)
        pygame.draw.line(surf, _tint(roof_col, 1.18), iso_pt(u0, vm, z_peak), iso_pt(u1, vm, z_peak), 2)
        pygame.draw.polygon(surf, trim_col, slope_se, width=1)


def _draw_windows_on_faces(
    surf: pygame.Surface,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    z0: float,
    z1: float,
    floors: int,
    cols_sw: int,
    cols_se: int,
    *,
    lit_win_col: tuple[int, int, int] = (146, 212, 248),
    shade_win_col: tuple[int, int, int] = (72, 128, 174),
    balcony_col: Optional[tuple[int, int, int]] = None,
) -> None:
    """Paint perspective-aligned window grids (and optional balconies) on both visible walls."""
    fh = (z1 - z0) / max(1, floors)
    margin_v = (v1 - v0) * 0.12
    step_v = ((v1 - v0) - 2.0 * margin_v) / max(1, cols_sw)
    margin_u = (u1 - u0) * 0.12
    step_u = ((u1 - u0) - 2.0 * margin_u) / max(1, cols_se)

    for fl in range(floors):
        wz0 = z0 + fl * fh + fh * 0.25
        wz1 = z0 + fl * fh + fh * 0.72
        # Front-left wall (u = u1)
        for ci in range(cols_sw):
            va = v0 + margin_v + ci * step_v + step_v * 0.16
            vb = v0 + margin_v + (ci + 1) * step_v - step_v * 0.16
            pts = [
                iso_pt(u1 + 0.002, va, wz1),
                iso_pt(u1 + 0.002, vb, wz1),
                iso_pt(u1 + 0.002, vb, wz0),
                iso_pt(u1 + 0.002, va, wz0),
            ]
            pygame.draw.polygon(surf, lit_win_col, pts)
            if balcony_col is not None and fl > 0 and (ci % 2 == 0):
                bpts = [
                    iso_pt(u1 + 0.04, va - 0.01, wz0),
                    iso_pt(u1 + 0.04, vb + 0.01, wz0),
                    iso_pt(u1 + 0.04, vb + 0.01, wz0 - 2.5),
                    iso_pt(u1 + 0.04, va - 0.01, wz0 - 2.5),
                ]
                pygame.draw.polygon(surf, balcony_col, bpts)

        # Front-right wall (v = v1)
        for ci in range(cols_se):
            ua = u0 + margin_u + ci * step_u + step_u * 0.16
            ub = u0 + margin_u + (ci + 1) * step_u - step_u * 0.16
            pts = [
                iso_pt(ua, v1 + 0.002, wz1),
                iso_pt(ub, v1 + 0.002, wz1),
                iso_pt(ub, v1 + 0.002, wz0),
                iso_pt(ua, v1 + 0.002, wz0),
            ]
            pygame.draw.polygon(surf, shade_win_col, pts)
            if balcony_col is not None and fl > 0 and (ci % 2 == 1):
                bpts = [
                    iso_pt(ua - 0.01, v1 + 0.04, wz0),
                    iso_pt(ub + 0.01, v1 + 0.04, wz0),
                    iso_pt(ub + 0.01, v1 + 0.04, wz0 - 2.5),
                    iso_pt(ua - 0.01, v1 + 0.04, wz0 - 2.5),
                ]
                pygame.draw.polygon(surf, _tint(balcony_col, 0.78), bpts)


def _draw_iso_tree(
    surf: pygame.Surface,
    u: float,
    v: float,
    scale: float,
    seed: int,
    *,
    z_base: float = 0.0,
) -> None:
    """Draw a 3D multi-sphere broadleaf or tropical tree with cast SE shadow."""
    tx, ty = iso_pt(u, v, z_base)
    sx, sy = iso_pt(u + 0.04 * scale, v + 0.08 * scale, z_base)
    rad = max(5, int(10 * scale))
    pygame.draw.ellipse(surf, (14, 24, 34, 72), (sx - rad, sy - rad // 2, rad * 2, rad))

    # Wood trunk
    trunk_h = int(8 * scale)
    pygame.draw.line(surf, (96, 68, 44), (tx, ty), (tx, ty - trunk_h), max(2, int(2.6 * scale)))

    palettes = [
        ((32, 114, 58), (52, 152, 78), (94, 196, 108)),
        ((42, 124, 62), (66, 168, 84), (118, 208, 112)),
        ((28, 102, 68), (44, 140, 90), (82, 184, 122)),
    ]
    dark_c, mid_c, hi_c = palettes[seed % len(palettes)]
    cy = int(ty - trunk_h - rad * 0.45)
    cx = int(tx)

    # Clustered foliage puffs (bottom shadow, mid crown, upper sunlit crown)
    pygame.draw.circle(surf, dark_c, (cx + 2, cy + 3), rad)
    pygame.draw.circle(surf, mid_c, (cx - 2, cy + 1), max(4, int(rad * 0.88)))
    pygame.draw.circle(surf, mid_c, (cx + 1, cy - 2), max(4, int(rad * 0.82)))
    pygame.draw.circle(surf, hi_c, (cx - max(2, rad // 3), cy - max(2, rad // 3)), max(3, int(rad * 0.45)))


def _draw_rooftop_props(
    surf: pygame.Surface,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    z: float,
    h: int,
    *,
    is_tower: bool = False,
) -> None:
    """Add compact rooftop HVAC units, solar panels, elevator penthouses, or water tanks."""
    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    if is_tower:
        # Elevator penthouse + HVAC boxes
        _draw_iso_box(surf, um - 0.14, vm - 0.14, um + 0.10, vm + 0.10, z, z + 11, (162, 174, 188), edge_col=(110, 122, 138))
        _draw_iso_box(surf, u0 + 0.08, v1 - 0.20, u0 + 0.22, v1 - 0.08, z, z + 6, (186, 196, 208))
        if h % 3 == 0:
            # Telecom spire
            px, py = iso_pt(um - 0.02, vm - 0.02, z + 11)
            pygame.draw.line(surf, (214, 224, 236), (px, py), (px, py - 18), 2)
            pygame.draw.circle(surf, (239, 68, 68), (px, py - 18), 2)
    else:
        # Low-rise apartment rooftop parapet trim + Indian-style sky-blue water tank
        _draw_iso_box(surf, u0 + 0.08, v0 + 0.08, u0 + 0.24, v0 + 0.24, z, z + 8, (148, 160, 174))
        wx, wy = iso_pt(um + 0.12, vm - 0.12, z)
        pygame.draw.rect(surf, (56, 152, 206), (wx - 5, wy - 8, 10, 8), border_radius=2)
        pygame.draw.ellipse(surf, (108, 198, 242), (wx - 5, wy - 10, 10, 4))


def _render_central_building(surf: pygame.Surface, h: int, relocated: bool) -> None:
    """Render 5 distinct tall Central commercial towers, civic hubs, or apartment complexes."""
    variant = h % 5
    win_lit = (92, 114, 138) if relocated else (152, 220, 252)
    win_sh = (56, 72, 92) if relocated else (74, 134, 184)

    if variant == 0:
        # 1. Tall Sleek Setback Glass Office Tower (~7 stories)
        _draw_shadow_quad(surf, 0.16, 0.16, 0.84, 0.84, shift_v=0.22, shift_u=0.16, alpha=95)
        wall_col = (146, 164, 184) if not relocated else (96, 108, 124)
        _draw_iso_box(surf, 0.16, 0.16, 0.84, 0.84, 0, 26, (132, 144, 158), _tint(wall_col, 0.92), _tint(wall_col, 0.68))
        _draw_windows_on_faces(surf, 0.16, 0.16, 0.84, 0.84, 4, 24, 1, 4, 4, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_iso_box(surf, 0.22, 0.22, 0.78, 0.78, 26, 98, (158, 174, 192), (118, 146, 178), (78, 102, 134), edge_col=(182, 204, 224))
        _draw_windows_on_faces(surf, 0.22, 0.22, 0.78, 0.78, 30, 94, 4, 4, 4, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_iso_box(surf, 0.30, 0.30, 0.70, 0.70, 98, 128, (174, 188, 204), (132, 160, 192), (88, 112, 146), edge_col=(204, 220, 236))
        _draw_windows_on_faces(surf, 0.30, 0.30, 0.70, 0.70, 102, 124, 2, 3, 3, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_rooftop_props(surf, 0.30, 0.30, 0.70, 0.70, 128, h, is_tower=True)

    elif variant == 1:
        # 2. Twin Civic / Sandstone Mid-Rise Complex (~5 stories)
        _draw_shadow_quad(surf, 0.14, 0.14, 0.86, 0.86, shift_v=0.18, shift_u=0.14, alpha=88)
        base_c = (196, 178, 152) if not relocated else (112, 118, 128)
        _draw_iso_box(surf, 0.14, 0.14, 0.86, 0.86, 0, 74, (172, 164, 152), _tint(base_c, 0.92), _tint(base_c, 0.66), edge_col=(128, 118, 106))
        _draw_windows_on_faces(surf, 0.14, 0.14, 0.86, 0.86, 8, 70, 4, 4, 4, lit_win_col=win_lit, shade_win_col=win_sh, balcony_col=(214, 206, 194))
        _draw_iso_box(surf, 0.24, 0.24, 0.72, 0.72, 74, 94, (158, 154, 146), _tint(base_c, 0.88), _tint(base_c, 0.62))
        _draw_rooftop_props(surf, 0.24, 0.24, 0.72, 0.72, 94, h + 1, is_tower=True)

    elif variant == 2:
        # 3. Urban High-Rise Balcony Apartments (~5-6 stories, warm coral/amber facade)
        _draw_shadow_quad(surf, 0.18, 0.18, 0.84, 0.84, shift_v=0.18, shift_u=0.14, alpha=88)
        facade = (198, 128, 102) if not relocated else (106, 114, 124)
        _draw_iso_box(surf, 0.18, 0.18, 0.84, 0.84, 0, 96, (164, 158, 150), _tint(facade, 0.94), _tint(facade, 0.66), edge_col=(118, 86, 74))
        _draw_windows_on_faces(surf, 0.18, 0.18, 0.84, 0.84, 8, 92, 5, 3, 3, lit_win_col=win_lit, shade_win_col=win_sh, balcony_col=(224, 218, 208))
        _draw_rooftop_props(surf, 0.18, 0.18, 0.84, 0.84, 96, h, is_tower=False)

    elif variant == 3:
        # 4. Commercial Retail Podium + Parking Deck & Terraced Office (~4 stories)
        # Parking bays on front-right edge
        for pk in range(3):
            v_car = 0.68 + pk * 0.07
            cx, cy = iso_pt(0.76, v_car, 0.0)
            pygame.draw.line(surf, (168, 174, 184), iso_pt(0.68, v_car), iso_pt(0.86, v_car), 1)
            if (h + pk) % 2 == 0:
                _draw_iso_box(surf, 0.73, v_car + 0.01, 0.83, v_car + 0.05, 0, 4, (220, 92, 82) if pk == 0 else (72, 152, 212))
        _draw_shadow_quad(surf, 0.14, 0.14, 0.68, 0.84, shift_v=0.14, shift_u=0.12, alpha=80)
        facade = (144, 162, 176) if not relocated else (98, 108, 120)
        _draw_iso_box(surf, 0.14, 0.14, 0.68, 0.84, 0, 56, (138, 152, 166), _tint(facade, 0.94), _tint(facade, 0.68))
        _draw_windows_on_faces(surf, 0.14, 0.14, 0.68, 0.84, 6, 52, 3, 4, 3, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_rooftop_props(surf, 0.14, 0.14, 0.68, 0.84, 56, h, is_tower=True)

    else:
        # 5. L-Shaped Civic Tower + Park Terrace
        _draw_shadow_quad(surf, 0.16, 0.16, 0.84, 0.82, shift_v=0.16, shift_u=0.12, alpha=82)
        facade = (168, 176, 192) if not relocated else (102, 112, 126)
        _draw_iso_box(surf, 0.16, 0.16, 0.84, 0.56, 0, 82, (152, 164, 178), _tint(facade, 0.95), _tint(facade, 0.68))
        _draw_iso_box(surf, 0.16, 0.54, 0.56, 0.84, 0, 46, (132, 158, 146), _tint(facade, 0.90), _tint(facade, 0.64))
        _draw_windows_on_faces(surf, 0.16, 0.16, 0.84, 0.56, 8, 78, 4, 2, 4, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_windows_on_faces(surf, 0.16, 0.54, 0.56, 0.84, 6, 42, 2, 2, 2, lit_win_col=win_lit, shade_win_col=win_sh)
        _draw_iso_tree(surf, 0.74, 0.74, 0.82, h)


def _render_residential_tile(surf: pygame.Surface, tile: TileState, h: int) -> None:
    """Render varied 2.5D residential compounds across North & South districts."""
    rel = tile.residents_relocated
    variant = h % 4

    # Subtle open-air low compound gateposts (yard lawn itself stays on ground plane so floodwater fills yards)
    wall_col = (146, 140, 128) if not rel else (94, 102, 112)
    for pu, pv in ((0.09, 0.09), (0.09, 0.91), (0.91, 0.09), (0.91, 0.91)):
        _draw_iso_box(surf, pu - 0.02, pv - 0.02, pu + 0.02, pv + 0.02, 0, 4, wall_col)

    roof_palettes = [
        (194, 96, 68),   # Warm terracotta
        (182, 134, 72),  # Golden sandstone tile
        (78, 146, 156),  # Coastal teal slate
        (164, 84, 82),   # Red clay
        (114, 136, 162), # Cool slate blue
    ]
    wall_palettes = [
        (224, 214, 198), # Warm cream stucco
        (216, 196, 174), # Sandstone plaster
        (210, 218, 224), # Crisp off-white
        (222, 198, 186), # Pastel terracotta tint
    ]
    win_lit = (94, 110, 128) if rel else (112, 186, 232)
    win_sh = (56, 68, 84) if rel else (66, 116, 158)

    if variant == 0:
        # 1. Twin Pitched-Roof Bungalows + Backyard Tree
        for idx, (u0, v0, u1, v1, ridge_v) in enumerate([
            (0.16, 0.16, 0.56, 0.54, True),
            (0.50, 0.48, 0.86, 0.84, False),
        ]):
            rc = roof_palettes[(h + idx) % len(roof_palettes)] if not rel else (96, 106, 120)
            wc = wall_palettes[(h + idx) % len(wall_palettes)] if not rel else (112, 120, 132)
            _draw_shadow_quad(surf, u0, v0, u1, v1, shift_v=0.10, shift_u=0.08, alpha=70)
            _draw_iso_box(surf, u0, v0, u1, v1, 0, 16, wc, _tint(wc, 0.92), _tint(wc, 0.72))
            _draw_windows_on_faces(surf, u0, v0, u1, v1, 4, 14, 1, 2, 2, lit_win_col=win_lit, shade_win_col=win_sh)
            _draw_pitched_roof(surf, u0 - 0.02, v0 - 0.02, u1 + 0.02, v1 + 0.02, 16, 11, rc, ridge_along_v=ridge_v, gable_wall_col=wc)
        _draw_iso_tree(surf, 0.26, 0.76, 0.85, h)

    elif variant == 1:
        # 2. Two-Storey Townhome Villa with Side Veranda & Tree
        rc = roof_palettes[(h + 1) % len(roof_palettes)] if not rel else (96, 106, 120)
        wc = wall_palettes[(h + 2) % len(wall_palettes)] if not rel else (112, 120, 132)
        _draw_shadow_quad(surf, 0.18, 0.20, 0.78, 0.76, shift_v=0.12, shift_u=0.10, alpha=76)
        _draw_iso_box(surf, 0.18, 0.20, 0.78, 0.76, 0, 30, wc, _tint(wc, 0.92), _tint(wc, 0.70))
        _draw_windows_on_faces(surf, 0.18, 0.20, 0.78, 0.76, 4, 28, 2, 3, 3, lit_win_col=win_lit, shade_win_col=win_sh, balcony_col=(204, 198, 188))
        _draw_pitched_roof(surf, 0.15, 0.17, 0.81, 0.79, 30, 13, rc, ridge_along_v=(h % 2 == 0), gable_wall_col=wc)
        _draw_iso_tree(surf, 0.78, 0.24, 0.72, h + 3)

    elif variant == 2:
        # 3. 3-Storey Neighborhood Apartment Block with Rooftop Tank & Balconies
        wc = wall_palettes[h % len(wall_palettes)] if not rel else (106, 116, 128)
        accent = roof_palettes[(h + 2) % len(roof_palettes)] if not rel else (92, 102, 114)
        _draw_shadow_quad(surf, 0.18, 0.18, 0.82, 0.82, shift_v=0.14, shift_u=0.10, alpha=82)
        _draw_iso_box(surf, 0.18, 0.18, 0.82, 0.82, 0, 44, (170, 166, 158), _tint(wc, 0.94), _tint(wc, 0.70), edge_col=accent)
        _draw_windows_on_faces(surf, 0.18, 0.18, 0.82, 0.82, 4, 42, 3, 3, 3, lit_win_col=win_lit, shade_win_col=win_sh, balcony_col=accent)
        _draw_rooftop_props(surf, 0.18, 0.18, 0.82, 0.82, 44, h, is_tower=False)

    else:
        # 4. Compact 3-House Coastal / Old-Town Cluster
        slots = [
            (0.14, 0.16, 0.48, 0.48, 15, True),
            (0.14, 0.54, 0.46, 0.84, 14, False),
            (0.52, 0.26, 0.86, 0.68, 18, True),
        ]
        for idx, (u0, v0, u1, v1, bh, r_v) in enumerate(slots):
            rc = roof_palettes[(h + idx + 1) % len(roof_palettes)] if not rel else (96, 106, 120)
            wc = wall_palettes[(h + idx) % len(wall_palettes)] if not rel else (112, 120, 132)
            _draw_shadow_quad(surf, u0, v0, u1, v1, shift_v=0.08, shift_u=0.07, alpha=66)
            _draw_iso_box(surf, u0, v0, u1, v1, 0, bh, wc, _tint(wc, 0.92), _tint(wc, 0.72))
            _draw_windows_on_faces(surf, u0, v0, u1, v1, 3, bh - 2, 1, 2, 2, lit_win_col=win_lit, shade_win_col=win_sh)
            _draw_pitched_roof(surf, u0 - 0.02, v0 - 0.02, u1 + 0.02, v1 + 0.02, bh, 9, rc, ridge_along_v=r_v, gable_wall_col=wc)
        _draw_iso_tree(surf, 0.74, 0.80, 0.76, h + 5)

    if rel:
        # Crisp emerald evacuation beacon above evacuated tile
        bx, by = iso_pt(0.5, 0.5, 48)
        pygame.draw.circle(surf, (16, 185, 129), (int(bx), int(by)), 8)
        pygame.draw.circle(surf, (236, 253, 245), (int(bx), int(by)), 4)


def _render_park_tile(surf: pygame.Surface, h: int) -> None:
    """Render 3D park trees, park lamps, and raised fountain above the floodable lawn terrain."""
    px, py = iso_pt(0.50, 0.50)
    if h % 3 == 0:
        # Raised stone circular fountain basin
        pygame.draw.ellipse(surf, (158, 166, 178), (px - 12, py - 6, 24, 12))
        pygame.draw.ellipse(surf, (56, 172, 224), (px - 8, py - 4, 16, 8))

    # Landscaping bushes + park lamp post + layered 3D trees in depth order (u+v)
    tree_specs = [
        (0.24, 0.24, 1.05, h),
        (0.24, 0.76, 0.88, h + 1),
        (0.76, 0.24, 0.95, h + 2),
        (0.76, 0.76, 0.82, h + 3),
    ]
    for u, v, sc, sd in sorted(tree_specs, key=lambda x: x[0] + x[1]):
        _draw_iso_tree(surf, u, v, sc, sd)

    # Subtle park lamp near plaza
    lx, ly = iso_pt(0.42, 0.58)
    pygame.draw.line(surf, (64, 74, 88), (lx, ly), (lx, ly - 12), 2)
    pygame.draw.circle(surf, (254, 240, 138), (int(lx), int(ly - 13)), 3)


def _render_retention_pond(surf: pygame.Surface, tile: TileState, h: int) -> None:
    """Render raised stone weir berm & corner trees around the retention basin."""
    rim_pts = [iso_pt(0.14, 0.14), iso_pt(0.14, 0.86), iso_pt(0.86, 0.86), iso_pt(0.86, 0.14)]
    pygame.draw.polygon(surf, (132, 142, 154), rim_pts, width=3)
    pool_pts = [iso_pt(0.24, 0.24), iso_pt(0.24, 0.76), iso_pt(0.76, 0.76), iso_pt(0.76, 0.24)]
    pygame.draw.polygon(surf, (24, 128, 186), pool_pts)
    inner_pool = [iso_pt(0.32, 0.32), iso_pt(0.32, 0.68), iso_pt(0.68, 0.68), iso_pt(0.68, 0.32)]
    pygame.draw.polygon(surf, (58, 182, 228), inner_pool)
    if tile.tile_type == "park":
        _draw_iso_tree(surf, 0.20, 0.20, 0.74, h)
        _draw_iso_tree(surf, 0.80, 0.80, 0.70, h + 1)


def _render_drainage_hub(surf: pygame.Surface, tile: TileState) -> None:
    """Render 3D stormwater pump kiosk & warning beacon above the flooded basin apron."""
    _draw_iso_box(surf, 0.18, 0.68, 0.36, 0.86, 0, 11, (148, 158, 170), edge_col=(92, 104, 118))
    if tile.drain_clogged:
        wx, wy = iso_pt(0.50, 0.50, 14)
        pygame.draw.circle(surf, (245, 158, 11), (int(wx), int(wy)), 5)
        pygame.draw.circle(surf, (254, 243, 199), (int(wx), int(wy)), 2)


def _render_empty_plot(surf: pygame.Surface, h: int) -> None:
    """Render corner survey stakes, scrub, and gravel pile above graded soil terrain."""
    for u, v in ((0.12, 0.12), (0.12, 0.88), (0.88, 0.12), (0.88, 0.88)):
        sx, sy = iso_pt(u, v)
        pygame.draw.line(surf, (196, 180, 144), (sx, sy), (sx, sy - 6), 2)
    _draw_iso_tree(surf, 0.30, 0.72, 0.45, h)
    if h % 2 == 0:
        _draw_iso_box(surf, 0.52, 0.30, 0.70, 0.50, 0, 5, (148, 140, 128))


def _render_bridge(surf: pygame.Surface, orient: str) -> None:
    """Render an elevated concrete canal bridge with support piers, road deck, and guardrails."""
    deck_col = (64, 74, 88)
    parapet_col = (182, 192, 206)
    line_col = (242, 204, 92)

    if orient == "ew":
        # Spans West->East (v=0..1, u=0.18..0.82), lifted z=8..14
        _draw_shadow_quad(surf, 0.22, 0.08, 0.84, 0.92, shift_v=0.06, shift_u=0.08, alpha=86)
        # Piers dipping down into canal water
        _draw_iso_box(surf, 0.26, 0.20, 0.74, 0.30, -8, 8, (118, 128, 142))
        _draw_iso_box(surf, 0.26, 0.70, 0.74, 0.80, -8, 8, (118, 128, 142))
        # Bridge deck
        _draw_iso_box(surf, 0.18, 0.0, 0.82, 1.0, 7, 13, deck_col, (142, 152, 164), (104, 114, 128))
        # Center dashed line
        for va, vb in ((0.08, 0.26), (0.40, 0.60), (0.74, 0.92)):
            pygame.draw.line(surf, line_col, iso_pt(0.50, va, 13), iso_pt(0.50, vb, 13), 2)
        # Twin parapet walls
        _draw_iso_box(surf, 0.16, 0.0, 0.23, 1.0, 13, 18, parapet_col)
        _draw_iso_box(surf, 0.77, 0.0, 0.84, 1.0, 13, 18, parapet_col)
    else:
        _draw_shadow_quad(surf, 0.08, 0.22, 0.92, 0.84, shift_v=0.08, shift_u=0.06, alpha=86)
        _draw_iso_box(surf, 0.20, 0.26, 0.30, 0.74, -8, 8, (118, 128, 142))
        _draw_iso_box(surf, 0.70, 0.26, 0.80, 0.74, -8, 8, (118, 128, 142))
        _draw_iso_box(surf, 0.0, 0.18, 1.0, 0.82, 7, 13, deck_col, (142, 152, 164), (104, 114, 128))
        for ua, ub in ((0.08, 0.26), (0.40, 0.60), (0.74, 0.92)):
            pygame.draw.line(surf, line_col, iso_pt(ua, 0.50, 13), iso_pt(ub, 0.50, 13), 2)
        _draw_iso_box(surf, 0.0, 0.16, 1.0, 0.23, 13, 18, parapet_col)
        _draw_iso_box(surf, 0.0, 0.77, 1.0, 0.84, 13, 18, parapet_col)


class IsometricSpriteAtlas:
    """Caches canonical 2.5D object sprites and scales cleanly on zoom changes."""

    def __init__(self) -> None:
        self._canon_cache: dict[tuple, pygame.Surface] = {}
        self._scaled_zoom_key: Optional[int] = None
        self._scaled_cache: dict[tuple, pygame.Surface] = {}

    def _convert_surf(self, surf: pygame.Surface) -> pygame.Surface:
        if pygame.display.get_surface() is not None:
            return surf.convert_alpha()
        return surf

    def get_tile_object_sprite(
        self,
        tile: TileState,
        grid: list[list[TileState]],
        *,
        is_bridge: bool,
        bridge_orient: str,
        target_tile_w: int,
    ) -> Optional[pygame.Surface]:
        """Return a scaled 2.5D isometric sprite anchored by (top_x, top_y) of the tile diamond."""
        key = self._sprite_key(tile, grid, is_bridge, bridge_orient)
        if key is None:
            return None

        if self._scaled_zoom_key != target_tile_w:
            self._scaled_zoom_key = target_tile_w
            self._scaled_cache.clear()

        scaled = self._scaled_cache.get(key)
        if scaled is not None:
            return scaled

        canon = self._canon_cache.get(key)
        if canon is None:
            canon = self._build_canonical_sprite(key, tile)
            self._canon_cache[key] = canon

        scale = target_tile_w / float(CANON_TILE_W)
        sw = max(12, int(round(SPRITE_CANON_W * scale)))
        sh = max(16, int(round(SPRITE_CANON_H * scale)))
        scaled = pygame.transform.smoothscale(canon, (sw, sh))
        scaled = self._convert_surf(scaled)
        self._scaled_cache[key] = scaled
        return scaled

    @staticmethod
    def sprite_anchor_offset(target_tile_w: int) -> tuple[float, float]:
        """Pixel offset from sprite topleft to the tile diamond's top vertex."""
        scale = target_tile_w / float(CANON_TILE_W)
        return (ANCHOR_X * scale, ANCHOR_Y * scale)

    @staticmethod
    def _sprite_key(
        tile: TileState,
        grid: list[list[TileState]],
        is_bridge: bool,
        bridge_orient: str,
    ) -> Optional[tuple]:
        h = cell_hash(tile.row, tile.col, 77)
        if tile.tile_type == "water":
            return ("bridge", bridge_orient) if is_bridge else None
        if tile.has_retention_pond:
            return ("pond", tile.tile_type, h % 4)
        if tile.tile_type == "residential":
            if tile.district_id == "CENTRAL":
                # Mix towers + apartments along transit spine
                return ("central_bldg", h % 20, tile.residents_relocated)
            return ("res_bldg", tile.district_id, h % 20, tile.residents_relocated)
        if tile.tile_type == "park":
            return ("park", h % 6)
        if tile.tile_type == "drainage":
            r, c = tile.row, tile.col
            n = len(grid)
            ew = c > 0 and c + 1 < n and grid[r][c - 1].tile_type == "road" and grid[r][c + 1].tile_type == "road"
            ns = r > 0 and r + 1 < n and grid[r - 1][c].tile_type == "road" and grid[r + 1][c].tile_type == "road"
            if ew or ns:
                return None  # Inline drain renders cleanly on road surface
            return ("drain", tile.drain_clogged)
        if tile.tile_type == "empty":
            return ("empty", h % 4)
        return None

    def _build_canonical_sprite(self, key: tuple, tile: TileState) -> pygame.Surface:
        surf = pygame.Surface((SPRITE_CANON_W, SPRITE_CANON_H), pygame.SRCALPHA)
        kind = key[0]
        if kind == "bridge":
            _render_bridge(surf, key[1])
        elif kind == "pond":
            _render_retention_pond(surf, tile, int(key[2]))
        elif kind == "central_bldg":
            _render_central_building(surf, int(key[1]), bool(key[2]))
        elif kind == "res_bldg":
            _render_residential_tile(surf, tile, int(key[2]))
        elif kind == "park":
            _render_park_tile(surf, int(key[1]))
        elif kind == "drain":
            _render_drainage_hub(surf, tile)
        elif kind == "empty":
            _render_empty_plot(surf, int(key[1]))
        return surf
