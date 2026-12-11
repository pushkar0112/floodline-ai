"""Isometric 2.5D City-Builder Renderer for FLOODLINE AI (Phase 4.0 Prototype).

Renders Navapur's 15x15 `CityState` using an elevated 2:1 isometric projection:
    screen_x = origin_x + (col - row) * tile_width / 2
    screen_y = origin_y + (row + col) * tile_height / 2

Architecture highlights:
- Strictly non-mutating: reads `CityState`, `TileState`, and simulator `water_matrix`
  without modifying geography, hydrology, interventions, scoring, or saves.
- Supersampled cached terrain + continuous seamless isometric road & canal network.
- High-res cached procedural 2.5D building, tree, park, and bridge sprites rendered
  in strict Painter's order (`row + col`) so tall towers overlap rear streets cleanly.
- Vectorized Mitchell-Netravali bicubic projection of simulator `water_matrix` into
  isometric ground space so floodwater wraps continuously around building bases,
  submerges roads, and overflows canal banks beneath dry bridges and rooftops.
- Full camera pan, zoom around cursor, keyboard controls, and exact closed-form
  inverse projection for ground-tile selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Optional
import numpy as np
import pygame

from game.city_traffic import CityTrafficManager
from game.game_state import CityState, TileState
from game.isometric_sprites import CANON_TILE_W, IsometricSpriteAtlas, cell_hash
from game.settings import COLORS, get_font
from game.ui_components import Button
from game.water_renderer import _dilate_mask, _erode_edge, prepare_visual_depth_grid
from simulation.flood_engine import (
    DEEP_FLOOD_THRESHOLD_M,
    DRY_DEPTH_THRESHOLD_M,
    MODERATE_FLOOD_THRESHOLD_M,
)

DISTRICT_ACCENTS = {
    "NORTH": COLORS.DISTRICT_NORTH,
    "CENTRAL": COLORS.DISTRICT_CENTRAL,
    "SOUTH": COLORS.DISTRICT_SOUTH,
}

# Shared continuous depth->RGBA stops aligned with authoritative thresholds
_DEPTH_STOPS = np.array([0.0, 0.118, 0.120, 0.250, 0.450, 0.700, 0.900, 1.350], dtype=np.float32)
_RED_STOPS = np.array([96, 118, 108, 60, 24, 18, 14, 10], dtype=np.float32)
_GREEN_STOPS = np.array([196, 212, 202, 168, 132, 94, 60, 40], dtype=np.float32)
_BLUE_STOPS = np.array([248, 252, 248, 234, 218, 194, 168, 134], dtype=np.float32)
_ALPHA_STOPS = np.array([0, 0, 62, 108, 146, 182, 208, 232], dtype=np.float32)


def _mitchell_weights(x: np.ndarray) -> np.ndarray:
    """Separable 4-tap Mitchell-Netravali (B=1/3, C=1/3) cubic filter weights."""
    ax = np.abs(x)
    b, c = 1.0 / 3.0, 1.0 / 3.0
    p1 = (
        (12.0 - 9.0 * b - 6.0 * c) * ax**3
        + (-18.0 + 12.0 * b + 6.0 * c) * ax**2
        + (6.0 - 2.0 * b)
    ) / 6.0
    p2 = (
        (-b - 6.0 * c) * ax**3
        + (6.0 * b + 30.0 * c) * ax**2
        + (-12.0 * b - 48.0 * c) * ax
        + (8.0 * b + 24.0 * c)
    ) / 6.0
    return np.where(ax < 1.0, p1, np.where(ax < 2.0, p2, 0.0)).astype(np.float32)


def _neighbor_type(grid: list[list[TileState]], r: int, c: int, dr: int, dc: int) -> Optional[str]:
    nr, nc = r + dr, c + dc
    if 0 <= nr < len(grid) and 0 <= nc < len(grid[nr]):
        return grid[nr][nc].tile_type
    return None


def _is_road_connectable(grid: list[list[TileState]], r: int, c: int, dr: int, dc: int) -> bool:
    """Return True if neighbor connects seamlessly into the isometric street/bridge corridor."""
    nr, nc = r + dr, c + dc
    if not (0 <= nr < len(grid) and 0 <= nc < len(grid[nr])):
        return False
    nt = grid[nr][nc]
    if nt.tile_type == "road":
        return True
    if nt.tile_type == "water":
        if dc != 0:
            return _neighbor_type(grid, nr, nc, 0, -1) == "road" and _neighbor_type(grid, nr, nc, 0, 1) == "road"
        if dr != 0:
            return _neighbor_type(grid, nr, nc, -1, 0) == "road" and _neighbor_type(grid, nr, nc, 1, 0) == "road"
    if nt.tile_type == "drainage":
        if dc != 0:
            return _neighbor_type(grid, nr, nc, 0, -1) == "road" and _neighbor_type(grid, nr, nc, 0, 1) == "road"
        if dr != 0:
            return _neighbor_type(grid, nr, nc, -1, 0) == "road" and _neighbor_type(grid, nr, nc, 1, 0) == "road"
    return False


def _is_bridge_tile(grid: list[list[TileState]], r: int, c: int) -> tuple[bool, str]:
    """Check if a water-channel tile carries an E-W or N-S bridge crossing."""
    if grid[r][c].tile_type != "water":
        return False, ""
    if _neighbor_type(grid, r, c, 0, -1) == "road" and _neighbor_type(grid, r, c, 0, 1) == "road":
        return True, "ew"
    if _neighbor_type(grid, r, c, -1, 0) == "road" and _neighbor_type(grid, r, c, 1, 0) == "road":
        return True, "ns"
    return False, ""


def _local_iso(ox: float, oy: float, hw: float, hh: float, r: float, c: float, z: float = 0.0) -> tuple[float, float]:
    return (ox + (c - r) * hw, oy + (r + c) * hh - z)


def _draw_quad_grid(
    surf: pygame.Surface,
    ox: float,
    oy: float,
    hw: float,
    hh: float,
    r0: float,
    c0: float,
    r1: float,
    c1: float,
    color: tuple[int, int, int],
    *,
    width: int = 0,
    z: float = 0.0,
) -> None:
    pts = [
        _local_iso(ox, oy, hw, hh, r0, c0, z),
        _local_iso(ox, oy, hw, hh, r0, c1, z),
        _local_iso(ox, oy, hw, hh, r1, c1, z),
        _local_iso(ox, oy, hw, hh, r1, c0, z),
    ]
    pygame.draw.polygon(surf, color, pts, width=width)


@dataclass
class IsoWaterRenderData:
    """Cached continuous isometric floodwater layer & wave shimmer anchors."""

    surface: pygame.Surface
    ripple_anchors: list[tuple[int, int, float, float]]  # (local_x, local_y, depth_m, phase)


class ContinuousIsoWaterRenderer:
    """Projects 15x15 simulator `water_matrix` cleanly into continuous isometric ground space."""

    def __init__(self) -> None:
        self._coord_key: Optional[tuple] = None
        self._lut_data: Optional[tuple] = None
        self._cached_key: Optional[tuple] = None
        self._cached_data: Optional[IsoWaterRenderData] = None

    @property
    def cached_surface(self) -> Optional[pygame.Surface]:
        return self._cached_data.surface if self._cached_data is not None else None

    def invalidate(self) -> None:
        self._cached_key = None
        self._cached_data = None

    def _ensure_coord_tables(
        self,
        surf_w: int,
        surf_h: int,
        top_x: float,
        top_y: float,
        hw: float,
        hh: float,
        n: int,
    ) -> None:
        ckey = (surf_w, surf_h, round(top_x, 2), round(top_y, 2), round(hw, 3), round(hh, 3), n)
        if self._coord_key == ckey and self._lut_data is not None:
            return

        yy, xx = np.mgrid[0:surf_h, 0:surf_w].astype(np.float32)
        dx = xx - float(top_x)
        dy = yy - float(top_y)
        rc_sum = dy / float(hh)
        cr_diff = dx / float(hw)
        row_f = 0.5 * (rc_sum - cr_diff)
        col_f = 0.5 * (rc_sum + cr_diff)

        inside = (row_f >= 0.0) & (row_f < float(n)) & (col_f >= 0.0) & (col_f < float(n))
        ru = np.clip(row_f - 0.5, 0.0, float(n - 1))
        cv = np.clip(col_f - 0.5, 0.0, float(n - 1))

        r0 = np.floor(ru).astype(np.int32)
        c0 = np.floor(cv).astype(np.int32)
        tr = (ru - r0).astype(np.float32)
        tc = (cv - c0).astype(np.float32)

        rm1 = np.clip(r0 - 1, 0, n - 1)
        rp1 = np.clip(r0 + 1, 0, n - 1)
        rp2 = np.clip(r0 + 2, 0, n - 1)

        cm1 = np.clip(c0 - 1, 0, n - 1)
        cp1 = np.clip(c0 + 1, 0, n - 1)
        cp2 = np.clip(c0 + 2, 0, n - 1)

        wr = (_mitchell_weights(tr + 1.0), _mitchell_weights(tr), _mitchell_weights(tr - 1.0), _mitchell_weights(tr - 2.0))
        wc = (_mitchell_weights(tc + 1.0), _mitchell_weights(tc), _mitchell_weights(tc - 1.0), _mitchell_weights(tc - 2.0))

        # Isometric wave shimmer aligned roughly along street grid diagonals
        refl = 0.5 * np.sin(0.95 * (row_f + col_f) * 2.2 + 0.35 * (col_f - row_f)) + 0.5 * np.cos(1.4 * row_f - 1.1 * col_f)

        self._coord_key = ckey
        self._lut_data = (
            inside,
            rm1, r0, rp1, rp2,
            cm1, c0, cp1, cp2,
            tr, tc,
            wr, wc,
            refl.astype(np.float32),
            row_f,
            col_f,
        )

    def get_water_render_data(
        self,
        water_matrix: Optional[np.ndarray],
        city_state: CityState,
        surf_w: int,
        surf_h: int,
        top_x: float,
        top_y: float,
        hw: float,
        hh: float,
        *,
        geometry_key: tuple,
    ) -> Optional[IsoWaterRenderData]:
        """Build or return cached isometric floodwater surface covering flooded streets and yards."""
        if water_matrix is None:
            return None

        n = city_state.grid_size
        raw_arr = np.ascontiguousarray(water_matrix, dtype=np.float32)
        if raw_arr.shape != (n, n):
            return None

        if not np.any(raw_arr >= DRY_DEPTH_THRESHOLD_M):
            self._cached_key = None
            self._cached_data = None
            return None

        matrix_sig = hashlib.blake2b(raw_arr.tobytes(), digest_size=16).digest()
        cache_key = (surf_w, surf_h, round(hw, 3), round(hh, 3), geometry_key, matrix_sig)
        if self._cached_key == cache_key:
            return self._cached_data

        vis_nodes = prepare_visual_depth_grid(raw_arr, city_state)
        # Rasterize bicubic field at <=~520px width and smoothscale up when zoomed in
        ds = 2 if surf_w > 560 else 1
        rw = max(64, surf_w // ds)
        rh = max(48, surf_h // ds)
        rx_scale = rw / float(surf_w)
        ry_scale = rh / float(surf_h)
        r_top_x = top_x * rx_scale
        r_top_y = top_y * ry_scale
        r_hw = hw * rx_scale
        r_hh = hh * ry_scale

        self._ensure_coord_tables(rw, rh, r_top_x, r_top_y, r_hw, r_hh, n)
        assert self._lut_data is not None
        (
            inside,
            rm1, r0, rp1, rp2,
            cm1, c0, cp1, cp2,
            tr, tc,
            wr, wc,
            refl,
            row_f,
            col_f,
        ) = self._lut_data

        # Evaluate bicubic stencil strictly inside the isometric diamond
        d_cubic = np.zeros((rh, rw), dtype=np.float32)
        iy, ix = np.nonzero(inside)
        if iy.size == 0:
            return None

        r_idx = (rm1[iy, ix], r0[iy, ix], rp1[iy, ix], rp2[iy, ix])
        c_idx = (cm1[iy, ix], c0[iy, ix], cp1[iy, ix], cp2[iy, ix])
        w_r = (wr[0][iy, ix], wr[1][iy, ix], wr[2][iy, ix], wr[3][iy, ix])
        w_c = (wc[0][iy, ix], wc[1][iy, ix], wc[2][iy, ix], wc[3][iy, ix])

        acc = np.zeros(iy.size, dtype=np.float32)
        for kr in range(4):
            row_val = np.zeros(iy.size, dtype=np.float32)
            rk = r_idx[kr]
            for kc in range(4):
                row_val += vis_nodes[rk, c_idx[kc]] * w_c[kc]
            acc += row_val * w_r[kr]

        tri = tr[iy, ix]
        tci = tc[iy, ix]
        d_bilin = (
            vis_nodes[r_idx[1], c_idx[1]] * (1.0 - tri) * (1.0 - tci)
            + vis_nodes[r_idx[1], c_idx[2]] * (1.0 - tri) * tci
            + vis_nodes[r_idx[2], c_idx[1]] * tri * (1.0 - tci)
            + vis_nodes[r_idx[2], c_idx[2]] * tri * tci
        )
        d_cubic[iy, ix] = np.where(d_bilin < 0.035, 0.0, np.maximum(0.0, acc))

        red = np.interp(d_cubic, _DEPTH_STOPS, _RED_STOPS)
        green = np.interp(d_cubic, _DEPTH_STOPS, _GREEN_STOPS)
        blue = np.interp(d_cubic, _DEPTH_STOPS, _BLUE_STOPS)
        alpha = np.interp(d_cubic, _DEPTH_STOPS, _ALPHA_STOPS)

        refl_w = np.clip((d_cubic - 0.16) / 0.28, 0.0, 1.0)
        red = red + refl * 10.0 * refl_w
        green = green + refl * 12.0 * refl_w
        blue = blue + refl * 9.0 * refl_w

        flooded = inside & (d_cubic >= DRY_DEPTH_THRESHOLD_M)
        shore_edge = _erode_edge(flooded)
        shore_band = flooded & (d_cubic < 0.168)
        foam = shore_edge | (shore_band & _dilate_mask(shore_edge, radius=1))
        if np.any(foam):
            mix = np.where(shore_edge, 0.72, 0.38)
            red = np.where(foam, red * (1.0 - mix) + 216.0 * mix, red)
            green = np.where(foam, green * (1.0 - mix) + 244.0 * mix, green)
            blue = np.where(foam, blue * (1.0 - mix) + 255.0 * mix, blue)
            alpha = np.where(foam, np.maximum(alpha, 136.0), alpha)

        tile_is_water = np.zeros((n, n), dtype=bool)
        tile_is_raised = np.zeros((n, n), dtype=bool)
        grid = city_state.grid
        for r in range(n):
            for c in range(n):
                tile_is_water[r, c] = grid[r][c].tile_type == "water"
                tile_is_raised[r, c] = grid[r][c].tile_type == "road" and grid[r][c].road_raised

        ri_px = np.clip(np.floor(row_f[iy, ix]).astype(np.int32), 0, n - 1)
        ci_px = np.clip(np.floor(col_f[iy, ix]).astype(np.int32), 0, n - 1)
        canal_px = np.zeros((rh, rw), dtype=bool)
        canal_px[iy, ix] = tile_is_water[ri_px, ci_px]
        raised_px = np.zeros((rh, rw), dtype=bool)
        raised_px[iy, ix] = tile_is_raised[ri_px, ci_px]

        alpha = np.where(canal_px, alpha * 0.56, alpha)
        alpha = np.where(raised_px & (d_cubic < DEEP_FLOOD_THRESHOLD_M), alpha * 0.34, alpha)
        alpha = np.where(inside, alpha, 0.0)

        rgba = np.empty((rh, rw, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(red, 0.0, 255.0).astype(np.uint8)
        rgba[..., 1] = np.clip(green, 0.0, 255.0).astype(np.uint8)
        rgba[..., 2] = np.clip(blue, 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(alpha, 0.0, 255.0).astype(np.uint8)

        surf = pygame.image.frombuffer(rgba.tobytes(), (rw, rh), "RGBA")
        if (rw, rh) != (surf_w, surf_h):
            surf = pygame.transform.smoothscale(surf, (surf_w, surf_h))
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()

        # Sparse wave crest anchors scaled back into full terrain surface coordinates
        anchors: list[tuple[int, int, float, float]] = []
        step = max(12, int(r_hw * 0.65))
        for py in range(step // 2, rh - 4, step):
            for px in range(step // 2, rw - 4, step):
                if not flooded[py, px] or canal_px[py, px]:
                    continue
                d_val = float(d_cubic[py, px])
                if d_val < 0.24:
                    continue
                phase = (py * 0.19 + px * 0.13) % (2.0 * math.pi)
                anchors.append((int(round(px / rx_scale)), int(round(py / ry_scale)), d_val, phase))

        data = IsoWaterRenderData(surface=surf, ripple_anchors=anchors)
        self._cached_key = cache_key
        self._cached_data = data
        return data


class IsometricCityMapView:
    """Elevated 2.5D isometric city-builder renderer & camera controller for Navapur."""

    MIN_ZOOM = 0.70
    MAX_ZOOM = 3.20

    def __init__(
        self,
        origin_x: int = 24,
        origin_y: int = 78,
        tile_size: int = 36,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        on_expand: Optional[object] = None,
    ) -> None:
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.tile_size = tile_size
        self.grid_px = tile_size * 15
        vw = width if width is not None else self.grid_px
        vh = height if height is not None else self.grid_px
        self.bounds = pygame.Rect(origin_x, origin_y, vw, vh)

        # Base isometric tile dimensions at zoom=1.0 fit the 15x15 city diamond cleanly inside bounds
        self.base_tile_w = self._compute_base_tile_w(vw, vh)
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0

        self.hovered_tile: Optional[tuple[int, int]] = None
        self.show_grid: bool = False
        self.show_district_labels: bool = True
        self._anim_time: float = 0.0

        self._dragging: bool = False
        self._drag_moved: bool = False
        self._drag_start_pos: tuple[int, int] = (0, 0)
        self._last_drag_pos: tuple[int, int] = (0, 0)

        self._terrain_key: Optional[tuple] = None
        self._terrain_surface: Optional[pygame.Surface] = None
        self._terrain_top_offset: tuple[float, float] = (0.0, 0.0)
        self._canal_coords: list[tuple[int, int, bool]] = []
        self._fountain_tiles: list[tuple[int, int]] = []
        self._lamp_tiles: list[tuple[int, int]] = []
        self._beacon_tiles: list[tuple[int, int, float]] = []
        self._tree_shimmer_tiles: list[tuple[int, int]] = []
        self._risk_cache_key: Optional[tuple] = None
        self._risk_surface: Optional[pygame.Surface] = None

        self._sprite_atlas = IsometricSpriteAtlas()
        self._water_renderer = ContinuousIsoWaterRenderer()
        self.traffic_manager = CityTrafficManager()
        self._pending_traffic_dt: float = 0.0
        self.traffic_enabled: bool = True
        self.env_animation_enabled: bool = True
        self.weather_enabled: bool = True
        self._inclement_weather: bool = False

        self.on_expand = on_expand
        self.show_zoom_controls: bool = True
        self.show_living_controls: bool = True
        self.show_expand_button: bool = True

        self.living_buttons: list[Button] = []
        self.btn_toggle_traffic: Optional[Button] = None
        self.btn_toggle_env: Optional[Button] = None
        self.btn_toggle_weather: Optional[Button] = None
        self.btn_expand: Optional[Button] = None
        self._layout_controls()

    @staticmethod
    def _compute_base_tile_w(vw: int, vh: int) -> float:
        return max(12.0, min((vw - 16) / 15.0, (vh - 44) / 7.5))

    def _layout_controls(self) -> None:
        vw = self.bounds.width
        compact = vw < 320
        bh = 22 if compact else 26
        bw_step = 22 if compact else 26
        bw_pct = 40 if compact else 52
        bw_fit = 32 if compact else 42
        gap = 3 if compact else 4
        fs = 11 if compact else 12
        margin_r = 6 if compact else 8
        margin_b = 6 if compact else 8
        cy = self.bounds.bottom - bh - margin_b
        cx = self.bounds.right - margin_r - (bw_step * 2 + bw_pct + bw_fit + gap * 3)

        self.btn_zoom_out = Button(
            rect=pygame.Rect(cx, cy, bw_step, bh),
            text="-",
            on_click=lambda: self.zoom_by(1.0 / 1.18),
            font_size=fs + 2,
            radius=5,
        )
        self.zoom_badge_rect = pygame.Rect(cx + bw_step + gap, cy, bw_pct, bh)
        self.btn_zoom_in = Button(
            rect=pygame.Rect(self.zoom_badge_rect.right + gap, cy, bw_step, bh),
            text="+",
            on_click=lambda: self.zoom_by(1.18),
            font_size=fs + 1,
            radius=5,
        )
        self.btn_zoom_reset = Button(
            rect=pygame.Rect(self.btn_zoom_in.rect.right + gap, cy, bw_fit, bh),
            text="Fit",
            on_click=self.reset_camera,
            font_size=fs,
            radius=5,
        )
        self.zoom_buttons = [self.btn_zoom_out, self.btn_zoom_in, self.btn_zoom_reset]

        self.btn_expand = Button(
            rect=pygame.Rect(self.bounds.left + margin_r, cy, 82 if compact else 92, bh),
            text="Full Map",
            on_click=self._trigger_expand,
            font_size=fs,
            radius=6,
        )

        # Living-city toggle pills anchored top-right inside standard viewports (width >= 400)
        self.living_buttons = []
        self.btn_toggle_traffic = None
        self.btn_toggle_env = None
        self.btn_toggle_weather = None
        if vw >= 400:
            ty_p = self.bounds.top + 8
            self.btn_toggle_weather = Button(
                rect=pygame.Rect(self.bounds.right - 8 - 64, ty_p, 64, 22),
                text="Weather",
                on_click=self.toggle_weather,
                font_size=12,
                radius=5,
                active=self.weather_enabled,
            )
            self.btn_toggle_env = Button(
                rect=pygame.Rect(self.btn_toggle_weather.rect.left - 4 - 62, ty_p, 62, 22),
                text="Ambient",
                on_click=self.toggle_env_animation,
                font_size=12,
                radius=5,
                active=self.env_animation_enabled,
            )
            self.btn_toggle_traffic = Button(
                rect=pygame.Rect(self.btn_toggle_env.rect.left - 4 - 56, ty_p, 56, 22),
                text="Traffic",
                on_click=self.toggle_traffic,
                font_size=12,
                radius=5,
                active=self.traffic_enabled,
            )
            self.living_buttons = [
                self.btn_toggle_traffic,
                self.btn_toggle_env,
                self.btn_toggle_weather,
            ]

    def _trigger_expand(self) -> None:
        if self.on_expand is not None:
            self.on_expand()

    def set_on_expand(self, callback: Optional[object]) -> None:
        """Assign or clear the expand/Full Map callback without recreating the view."""
        self.on_expand = callback

    def set_controls_visible(
        self,
        *,
        zoom: Optional[bool] = None,
        living: Optional[bool] = None,
        expand: Optional[bool] = None,
    ) -> None:
        if zoom is not None:
            self.show_zoom_controls = bool(zoom)
        if living is not None:
            self.show_living_controls = bool(living)
        if expand is not None:
            self.show_expand_button = bool(expand)

    def set_bounds(
        self,
        origin_x: int,
        origin_y: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        """Resize/reposition the viewport dynamically (e.g. window resize or Full Map mode)."""
        self.origin_x = int(origin_x)
        self.origin_y = int(origin_y)
        vw = int(width) if width is not None else self.bounds.width
        vh = int(height) if height is not None else self.bounds.height
        self.bounds = pygame.Rect(self.origin_x, self.origin_y, max(120, vw), max(120, vh))
        self.base_tile_w = self._compute_base_tile_w(self.bounds.width, self.bounds.height)
        self._clamp_pan()
        self._layout_controls()

    @property
    def tile_w(self) -> float:
        return self.base_tile_w * self.zoom

    @property
    def tile_h(self) -> float:
        return self.tile_w * 0.5

    @property
    def grid_origin(self) -> tuple[float, float]:
        """Screen position of the top vertex (row=0, col=0) including pan & vertical framing."""
        iso_h = 15.0 * self.tile_h
        # Keep generous headroom (~55% of slack above top vertex) so tall towers fit nicely
        slack_y = max(28.0, (self.bounds.height - iso_h) * 0.54)
        ox = self.bounds.centerx + self.pan_x
        oy = self.bounds.y + slack_y + self.pan_y
        return (ox, oy)

    def project(self, row: float, col: float) -> tuple[float, float]:
        """Exact isometric projection:
        screen_x = origin_x + (col - row) * tile_width / 2
        screen_y = origin_y + (row + col) * tile_height / 2
        """
        ox, oy = self.grid_origin
        return (
            ox + (col - row) * (self.tile_w * 0.5),
            oy + (row + col) * (self.tile_h * 0.5),
        )

    def unproject(self, screen_x: float, screen_y: float) -> tuple[float, float]:
        """Closed-form inverse projection mapping screen pixels back to fractional (row, col)."""
        ox, oy = self.grid_origin
        dx = screen_x - ox
        dy = screen_y - oy
        hw = self.tile_w * 0.5
        hh = self.tile_h * 0.5
        rc_sum = dy / hh
        cr_diff = dx / hw
        col_f = 0.5 * (rc_sum + cr_diff)
        row_f = 0.5 * (rc_sum - cr_diff)
        return (row_f, col_f)

    def tile_diamond(self, row: int, col: int) -> list[tuple[float, float]]:
        """Return [top, right, bottom, left] ground polygon vertices for tile (row, col)."""
        return [
            self.project(float(row), float(col)),
            self.project(float(row), float(col + 1)),
            self.project(float(row + 1), float(col + 1)),
            self.project(float(row + 1), float(col)),
        ]

    def tile_rect(self, row: int, col: int) -> pygame.Rect:
        """Axis-aligned bounding rect enclosing diamond (row, col)."""
        tx, ty = self.project(float(row), float(col))
        hw = self.tile_w * 0.5
        return pygame.Rect(int(tx - hw), int(ty), int(self.tile_w), int(self.tile_h))

    def tile_at_pos(self, pos: tuple[int, int]) -> Optional[tuple[int, int]]:
        """Inverse-project screen point inside viewport back to an exact (row, col) tile."""
        if not self.bounds.collidepoint(pos):
            return None
        row_f, col_f = self.unproject(float(pos[0]), float(pos[1]))
        row = math.floor(row_f)
        col = math.floor(col_f)
        if 0 <= row < 15 and 0 <= col < 15:
            return (row, col)
        return None

    def set_zoom(self, new_zoom: float, anchor_pos: Optional[tuple[int, int]] = None) -> None:
        """Adjust camera zoom cleanly around `anchor_pos` (or viewport center)."""
        clamped = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(new_zoom)))
        if abs(clamped - self.zoom) < 1e-4:
            return
        anchor = anchor_pos if anchor_pos is not None else self.bounds.center
        row_f, col_f = self.unproject(float(anchor[0]), float(anchor[1]))
        self.zoom = clamped
        after_x, after_y = self.project(row_f, col_f)
        self.pan_x += anchor[0] - after_x
        self.pan_y += anchor[1] - after_y
        self._clamp_pan()

    def pan_by(self, dx: float, dy: float) -> None:
        """Pan camera offset cleanly within navigable bounds."""
        self.pan_x += dx
        self.pan_y += dy
        self._clamp_pan()

    def reset_camera(self) -> None:
        """Restore default 1.0x centered overview framing."""
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def focus_on_tile(self, row: int, col: int, zoom: Optional[float] = None) -> None:
        """Center camera directly on tile center (row+0.5, col+0.5) at optional zoom."""
        if zoom is not None:
            self.zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(zoom)))
        self.pan_x = 0.0
        self.pan_y = 0.0
        cx, cy = self.project(row + 0.5, col + 0.5)
        # Leave slight downward bias so tall rooftops fit comfortably inside viewport
        self.pan_x = self.bounds.centerx - cx
        self.pan_y = (self.bounds.centery + self.tile_h * 0.6) - cy
        self._clamp_pan()

    def zoom_by(self, factor: float, anchor_pos: Optional[tuple[int, int]] = None) -> None:
        """Scale zoom smoothly by `factor` around `anchor_pos` (or viewport center)."""
        self.set_zoom(self.zoom * float(factor), anchor_pos=anchor_pos)

    def _clamp_pan(self) -> None:
        # Keep the 15x15 city diamond reachable inside viewport without drifting off-screen
        half_w = 7.5 * self.tile_w
        half_h = 7.5 * self.tile_h
        max_px = max(60.0, half_w * 0.72 + self.bounds.width * 0.18)
        max_py = max(50.0, half_h * 0.72 + self.bounds.height * 0.16)
        if self.zoom <= 1.02:
            max_px = max(48.0, self.bounds.width * 0.15)
            max_py = max(40.0, self.bounds.height * 0.15)
        self.pan_x = max(-max_px, min(max_px, self.pan_x))
        self.pan_y = max(-max_py, min(max_py, self.pan_y))

    def _active_overlay_buttons(self) -> list[Button]:
        btns: list[Button] = []
        if self.show_zoom_controls:
            btns.extend(self.zoom_buttons)
        if self.show_living_controls:
            btns.extend(self.living_buttons)
        if self.btn_expand is not None and self.show_expand_button and self.on_expand is not None:
            btns.append(self.btn_expand)
        return btns

    def _is_in_zoom_controls(self, pos: tuple[int, int]) -> bool:
        if self.show_zoom_controls and self.zoom_badge_rect.collidepoint(pos):
            return True
        return any(btn.rect.collidepoint(pos) for btn in self._active_overlay_buttons())

    def toggle_district_labels(self) -> bool:
        """Toggle visibility of the district legend strip."""
        self.show_district_labels = not self.show_district_labels
        return self.show_district_labels

    def toggle_traffic(self) -> bool:
        """Toggle animated 2.5D city road traffic visibility/updates."""
        self.traffic_enabled = not self.traffic_enabled
        if self.btn_toggle_traffic is not None:
            self.btn_toggle_traffic.active = self.traffic_enabled
        return self.traffic_enabled

    def toggle_env_animation(self) -> bool:
        """Toggle subtle canal/park/tower environmental animations."""
        self.env_animation_enabled = not self.env_animation_enabled
        if self.btn_toggle_env is not None:
            self.btn_toggle_env.active = self.env_animation_enabled
        return self.env_animation_enabled

    def toggle_weather(self) -> bool:
        """Toggle visual monsoon weather effects."""
        self.weather_enabled = not self.weather_enabled
        if self.btn_toggle_weather is not None:
            self.btn_toggle_weather.active = self.weather_enabled
        return self.weather_enabled

    def pause_living_city(self, paused: bool) -> None:
        """Pause or resume animated traffic updates."""
        self.traffic_manager.paused = bool(paused)

    def toggle_grid(self) -> bool:
        self.show_grid = not self.show_grid
        return self.show_grid

    def handle_event(self, event: pygame.event.Event, city_state: CityState) -> Optional[tuple[int, int]]:
        """Handle zoom buttons, living-city pills, wheel, keys, drag pan, and tile click."""
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and getattr(event, "button", None) == 1:
            # Process overlay buttons BEFORE drag/tile selection so clicking never mutates selected_tile
            consumed = False
            for btn in self._active_overlay_buttons():
                if btn.handle_event(event):
                    consumed = True
            if consumed or self._is_in_zoom_controls(event.pos):
                if event.type == pygame.MOUSEBUTTONUP:
                    self._dragging = False
                    self._drag_moved = False
                return None

        if event.type == pygame.MOUSEMOTION:
            self.hovered_tile = None if self._is_in_zoom_controls(event.pos) else self.tile_at_pos(event.pos)
            if self._dragging:
                dx = event.pos[0] - self._last_drag_pos[0]
                dy = event.pos[1] - self._last_drag_pos[1]
                self._last_drag_pos = event.pos
                if math.hypot(event.pos[0] - self._drag_start_pos[0], event.pos[1] - self._drag_start_pos[1]) > 5.0:
                    self._drag_moved = True
                if self._drag_moved:
                    self.pan_by(dx, dy)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button in (1, 2, 3) and self.bounds.collidepoint(event.pos):
                self._dragging = True
                self._drag_moved = event.button != 1
                self._drag_start_pos = event.pos
                self._last_drag_pos = event.pos
            elif event.button == 4 and self.bounds.collidepoint(event.pos):
                self.zoom_by(1.15, anchor_pos=event.pos)
            elif event.button == 5 and self.bounds.collidepoint(event.pos):
                self.zoom_by(1.0 / 1.15, anchor_pos=event.pos)
        elif event.type == pygame.MOUSEBUTTONUP and event.button in (1, 2, 3):
            was_click = self._dragging and event.button == 1 and not self._drag_moved
            self._dragging = False
            self._drag_moved = False
            if was_click:
                clicked = self.tile_at_pos(event.pos)
                if clicked is not None:
                    city_state.selected_tile = clicked
                    return clicked
        elif event.type == pygame.MOUSEWHEEL:
            cursor = getattr(event, "pos", None) or pygame.mouse.get_pos()
            if self.bounds.collidepoint(cursor):
                dy = float(getattr(event, "precise_y", 0.0))
                if abs(dy) < 1e-6:
                    dy = float(getattr(event, "y", 0.0))
                if getattr(event, "flipped", False):
                    dy = -dy
                if abs(dy) > 1e-6:
                    clamped_dy = max(-3.0, min(3.0, dy))
                    self.zoom_by(1.15 ** clamped_dy, anchor_pos=cursor)
        elif event.type == pygame.KEYDOWN:
            ch = getattr(event, "unicode", "")
            cursor = pygame.mouse.get_pos()
            anchor = cursor if self.bounds.collidepoint(cursor) else self.bounds.center
            if event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS) or ch in ("+", "="):
                self.zoom_by(1.18, anchor_pos=anchor)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_UNDERSCORE) or ch in ("-", "_"):
                self.zoom_by(1.0 / 1.18, anchor_pos=anchor)
            elif event.key in (pygame.K_0, pygame.K_KP_0) or ch == "0":
                self.reset_camera()
            elif event.key == pygame.K_g:
                self.toggle_grid()
        return None

    def update(self, dt: float) -> None:
        self._anim_time += dt
        if self.traffic_enabled and not self.traffic_manager.paused and dt > 0.0:
            self._pending_traffic_dt = min(0.25, self._pending_traffic_dt + dt)
        mouse_pos = pygame.mouse.get_pos()
        if not self._dragging:
            self.hovered_tile = None if self._is_in_zoom_controls(mouse_pos) else self.tile_at_pos(mouse_pos)
        self.btn_zoom_in.enabled = self.zoom < self.MAX_ZOOM - 1e-3
        self.btn_zoom_out.enabled = self.zoom > self.MIN_ZOOM + 1e-3
        self.btn_zoom_reset.enabled = (
            abs(self.zoom - 1.0) > 1e-2 or abs(self.pan_x) > 1.0 or abs(self.pan_y) > 1.0
        )
        if self.btn_toggle_traffic is not None:
            self.btn_toggle_traffic.active = self.traffic_enabled
        if self.btn_toggle_env is not None:
            self.btn_toggle_env.active = self.env_animation_enabled
        if self.btn_toggle_weather is not None:
            self.btn_toggle_weather.active = self.weather_enabled
        for btn in self._active_overlay_buttons():
            btn.update(dt, mouse_pos)

    def _build_terrain_cache_key(self, city_state: CityState, target_tw: int) -> tuple:
        return (
            target_tw,
            self.show_grid,
            city_state.grid_size,
            tuple(
                (
                    t.tile_type,
                    t.district_id,
                    t.drain_clogged,
                    t.has_retention_pond,
                    t.road_raised,
                )
                for row in city_state.grid
                for t in row
            ),
        )

    def _ensure_cached_terrain(self, city_state: CityState) -> tuple[pygame.Surface, tuple[float, float], int]:
        """Render & cache isometric city slab, ground biomes, continuous roads, and canal bed."""
        target_tw = max(12, int(round(self.tile_w)))
        target_th = max(6, target_tw // 2)
        target_tw = target_th * 2  # Maintain exact 2:1 diamond symmetry in pixels
        key = self._build_terrain_cache_key(city_state, target_tw)
        if self._terrain_key == key and self._terrain_surface is not None:
            return self._terrain_surface, self._terrain_top_offset, target_tw

        n = city_state.grid_size
        grid = city_state.grid
        side_pad = 8
        top_pad = max(6, int(target_th * 0.35))
        slab_d = max(10, int(target_th * 0.55))

        surf_w = n * target_tw + 2 * side_pad
        surf_h = n * target_th + top_pad + slab_d
        top_x = surf_w * 0.5
        top_y = float(top_pad)
        hw = target_tw * 0.5
        hh = target_th * 0.5

        # Draw at 2x resolution for crisp anti-aliased sidewalks, road stripes, and curbs
        scale_ss = 2 if target_tw <= 76 else 1
        hi_w, hi_h = surf_w * scale_ss, surf_h * scale_ss
        hi = pygame.Surface((hi_w, hi_h), pygame.SRCALPHA)
        ox, oy = top_x * scale_ss, top_y * scale_ss
        hhw, hhh = hw * scale_ss, hh * scale_ss
        hslab = slab_d * scale_ss

        # 1. Isometric 3D Earth Cutaway Diorama Slab on front SW & SE edges
        p_left = _local_iso(ox, oy, hhw, hhh, n, 0)
        p_bottom = _local_iso(ox, oy, hhw, hhh, n, n)
        p_right = _local_iso(ox, oy, hhw, hhh, 0, n)
        pygame.draw.polygon(
            hi,
            (38, 48, 62),
            [p_left, p_bottom, (p_bottom[0], p_bottom[1] + hslab), (p_left[0], p_left[1] + hslab)],
        )
        pygame.draw.polygon(
            hi,
            (22, 30, 42),
            [p_bottom, p_right, (p_right[0], p_right[1] + hslab), (p_bottom[0], p_bottom[1] + hslab)],
        )

        # 2. Painter's-order 15x15 Ground Biomes, Canals, Yards, Plazas, & Roads
        canal_list: list[tuple[int, int, bool]] = []
        for diag in range(2 * n - 1):
            for r in range(max(0, diag - (n - 1)), min(n, diag + 1)):
                c = diag - r
                t = grid[r][c]
                self._draw_terrain_diamond(hi, ox, oy, hhw, hhh, grid, t)
                if t.tile_type == "water":
                    is_br, _ = _is_bridge_tile(grid, r, c)
                    canal_list.append((r, c, is_br))

        # 3. Roadways & inline storm grates drawn after terrain pads for clean curbed overlap
        for diag in range(2 * n - 1):
            for r in range(max(0, diag - (n - 1)), min(n, diag + 1)):
                c = diag - r
                t = grid[r][c]
                if t.tile_type == "road" and not t.has_retention_pond:
                    self._draw_iso_road(hi, ox, oy, hhw, hhh, grid, t, drain_inline=False)
                elif t.tile_type == "drainage" and not t.has_retention_pond:
                    ew = _neighbor_type(grid, r, c, 0, -1) == "road" and _neighbor_type(grid, r, c, 0, 1) == "road"
                    ns = _neighbor_type(grid, r, c, -1, 0) == "road" and _neighbor_type(grid, r, c, 1, 0) == "road"
                    if ew or ns:
                        self._draw_iso_road(hi, ox, oy, hhw, hhh, grid, t, drain_inline=True)
                    else:
                        self._draw_iso_drain_pad(hi, ox, oy, hhw, hhh, t)

        # 4. Optional subtle isometric editing grid
        if self.show_grid:
            grid_col = (226, 236, 248, 32)
            for k in range(n + 1):
                pygame.draw.line(hi, grid_col, _local_iso(ox, oy, hhw, hhh, k, 0), _local_iso(ox, oy, hhw, hhh, k, n), 1)
                pygame.draw.line(hi, grid_col, _local_iso(ox, oy, hhw, hhh, 0, k), _local_iso(ox, oy, hhw, hhh, n, k), 1)

        if scale_ss > 1:
            terrain = pygame.transform.smoothscale(hi, (surf_w, surf_h))
        else:
            terrain = hi
        if pygame.display.get_surface() is not None:
            terrain = terrain.convert_alpha()

        self._terrain_key = key
        self._terrain_surface = terrain
        self._terrain_top_offset = (top_x, top_y)
        self._canal_coords = canal_list
        self._water_renderer.invalidate()

        # Precompute ambient anchor locations once per geometry rebuild
        fountains: list[tuple[int, int]] = []
        lamps: list[tuple[int, int]] = []
        beacons: list[tuple[int, int, float]] = []
        trees: list[tuple[int, int]] = []
        for r in range(n):
            for c in range(n):
                t = grid[r][c]
                if t.tile_type == "park" and not t.has_retention_pond:
                    ph = cell_hash(r, c, 77)
                    if ph % 3 == 0:
                        fountains.append((r, c))
                    lamps.append((r, c))
                    trees.append((r, c))
                elif t.tile_type == "residential" and t.district_id == "CENTRAL":
                    ch = cell_hash(r, c, 77)
                    variant = (ch % 20) % 5
                    if variant == 0:
                        beacons.append((r, c, 146.0))
                    elif variant == 1:
                        beacons.append((r, c, 112.0))
        self._fountain_tiles = fountains
        self._lamp_tiles = lamps
        self._beacon_tiles = beacons
        self._tree_shimmer_tiles = trees
        return terrain, (top_x, top_y), target_tw

    def _draw_terrain_diamond(
        self,
        surf: pygame.Surface,
        ox: float,
        oy: float,
        hw: float,
        hh: float,
        grid: list[list[TileState]],
        tile: TileState,
    ) -> None:
        r, c = tile.row, tile.col
        h = cell_hash(r, c, 17)
        if tile.tile_type == "water":
            self._draw_iso_canal(surf, ox, oy, hw, hh, grid, tile)
            return

        if tile.district_id == "NORTH":
            col = (68, 108, 62) if (h % 3) else (76, 118, 68)
        elif tile.district_id == "CENTRAL":
            col = (76, 86, 98) if (h % 2) else (70, 80, 92)
        else:
            col = (62, 102, 72) if (h % 3) else (70, 110, 78)
        _draw_quad_grid(surf, ox, oy, hw, hh, r, c, r + 1, c + 1, col)

        # Floodable inner ground textures (yards, concrete aprons, park lawns, empty parcels)
        if tile.has_retention_pond:
            base_c = (64, 128, 76) if tile.tile_type == "park" else (106, 110, 88)
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.06, c + 0.06, r + 0.94, c + 0.94, base_c)
        elif tile.tile_type == "park":
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.05, c + 0.05, r + 0.95, c + 0.95, (56, 134, 72))
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.14, c + 0.14, r + 0.86, c + 0.86, (68, 152, 82))
            path_col = (182, 176, 162)
            if h % 2 == 0:
                pygame.draw.line(surf, path_col, _local_iso(ox, oy, hw, hh, r + 0.10, c + 0.50), _local_iso(ox, oy, hw, hh, r + 0.90, c + 0.50), max(2, int(hw * 0.08)))
            else:
                pygame.draw.line(surf, path_col, _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.10), _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.90), max(2, int(hw * 0.08)))
        elif tile.tile_type == "residential":
            if tile.district_id == "CENTRAL":
                _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.06, c + 0.06, r + 0.94, c + 0.94, (108, 116, 128))
            else:
                yard_c = (74, 120, 68) if tile.district_id == "NORTH" else (68, 114, 72)
                _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.08, c + 0.08, r + 0.92, c + 0.92, yard_c)
                _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.08, c + 0.08, r + 0.92, c + 0.92, (124, 120, 110), width=1)
        elif tile.tile_type == "empty":
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.08, c + 0.08, r + 0.92, c + 0.92, (124, 112, 92))
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.16, c + 0.16, r + 0.84, c + 0.84, (136, 124, 100))

    def _draw_iso_canal(
        self,
        surf: pygame.Surface,
        ox: float,
        oy: float,
        hw: float,
        hh: float,
        grid: list[list[TileState]],
        tile: TileState,
    ) -> None:
        r, c = tile.row, tile.col
        is_n = _neighbor_type(grid, r, c, -1, 0) == "water"
        is_s = _neighbor_type(grid, r, c, 1, 0) == "water"
        is_w = _neighbor_type(grid, r, c, 0, -1) == "water"
        is_e = _neighbor_type(grid, r, c, 0, 1) == "water"

        # Riparian grass promenade margins on dry land edges
        _draw_quad_grid(surf, ox, oy, hw, hh, r, c, r + 1, c + 1, (76, 112, 74))

        # Extend slightly past connected edges so adjacent water tiles weld without seams
        eps = 0.015
        r0 = r + (-eps if is_n else 0.14)
        r1 = r + 1.0 - (-eps if is_s else 0.14)
        c0 = c + (-eps if is_w else 0.14)
        c1 = c + 1.0 - (-eps if is_e else 0.14)

        # Shallow bank rim & recessed deep turquoise river channel (walls only on dry banks!)
        wall_d = max(2.0, hh * 0.22)
        _draw_quad_grid(surf, ox, oy, hw, hh, r0, c0, r1, c1, (26, 126, 168), z=-wall_d * 0.35)
        deep_pad = 0.08
        _draw_quad_grid(
            surf,
            ox,
            oy,
            hw,
            hh,
            r0 + (0.0 if is_n else deep_pad),
            c0 + (0.0 if is_w else deep_pad),
            r1 - (0.0 if is_s else deep_pad),
            c1 - (0.0 if is_e else deep_pad),
            (14, 84, 132),
            z=-wall_d * 0.38,
        )
        # Concrete retaining walls rendered strictly along exposed landward banks
        bank_w = max(2, int(hw * 0.06))
        if not is_n:
            pygame.draw.line(surf, (148, 158, 170), _local_iso(ox, oy, hw, hh, r0, c0), _local_iso(ox, oy, hw, hh, r0, c1), bank_w)
        if not is_w:
            pygame.draw.line(surf, (132, 144, 156), _local_iso(ox, oy, hw, hh, r0, c0), _local_iso(ox, oy, hw, hh, r1, c0), bank_w)
        if not is_s:
            pygame.draw.line(surf, (108, 120, 134), _local_iso(ox, oy, hw, hh, r1, c0), _local_iso(ox, oy, hw, hh, r1, c1), bank_w)
        if not is_e:
            pygame.draw.line(surf, (108, 120, 134), _local_iso(ox, oy, hw, hh, r0, c1), _local_iso(ox, oy, hw, hh, r1, c1), bank_w)

    def _draw_iso_road(
        self,
        surf: pygame.Surface,
        ox: float,
        oy: float,
        hw: float,
        hh: float,
        grid: list[list[TileState]],
        tile: TileState,
        *,
        drain_inline: bool,
    ) -> None:
        r, c = tile.row, tile.col
        n_conn = _is_road_connectable(grid, r, c, -1, 0)
        s_conn = _is_road_connectable(grid, r, c, 1, 0)
        w_conn = _is_road_connectable(grid, r, c, 0, -1)
        e_conn = _is_road_connectable(grid, r, c, 0, 1)
        if not (n_conn or s_conn or w_conn or e_conn):
            w_conn = e_conn = True

        z = max(2.5, hh * 0.28) if tile.road_raised else 0.0
        sw_col = (164, 178, 198) if tile.road_raised else (142, 150, 162)
        rd_col = (64, 78, 102) if tile.road_raised else (46, 52, 66)

        sw_lo, sw_hi = 0.13, 0.87
        rd_lo, rd_hi = 0.23, 0.77

        # Elevated viaduct side skirts beneath raised roadbeds
        if tile.road_raised:
            sk_r0, sk_r1 = (r if n_conn else r + sw_lo), (r + 1.0 if s_conn else r + sw_hi)
            sk_c0, sk_c1 = (c if w_conn else c + sw_lo), (c + 1.0 if e_conn else c + sw_hi)
            pts_sw = [
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c0, z),
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c1, z),
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c1, 0.0),
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c0, 0.0),
            ]
            pts_se = [
                _local_iso(ox, oy, hw, hh, sk_r0, sk_c1, z),
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c1, z),
                _local_iso(ox, oy, hw, hh, sk_r1, sk_c1, 0.0),
                _local_iso(ox, oy, hw, hh, sk_r0, sk_c1, 0.0),
            ]
            pygame.draw.polygon(surf, (118, 134, 154), pts_sw)
            pygame.draw.polygon(surf, (82, 96, 114), pts_se)

        # 1. Continuous sidewalk base
        _draw_quad_grid(surf, ox, oy, hw, hh, r + sw_lo, c + sw_lo, r + sw_hi, c + sw_hi, sw_col, z=z)
        if n_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r, c + sw_lo, r + 0.5, c + sw_hi, sw_col, z=z)
        if s_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.5, c + sw_lo, r + 1.0, c + sw_hi, sw_col, z=z)
        if w_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + sw_lo, c, r + sw_hi, c + 0.5, sw_col, z=z)
        if e_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + sw_lo, c + 0.5, r + sw_hi, c + 1.0, sw_col, z=z)

        # 2. Continuous asphalt carriageway
        _draw_quad_grid(surf, ox, oy, hw, hh, r + rd_lo, c + rd_lo, r + rd_hi, c + rd_hi, rd_col, z=z)
        if n_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r, c + rd_lo, r + 0.5, c + rd_hi, rd_col, z=z)
        if s_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.5, c + rd_lo, r + 1.0, c + rd_hi, rd_col, z=z)
        if w_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + rd_lo, c, r + rd_hi, c + 0.5, rd_col, z=z)
        if e_conn:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + rd_lo, c + 0.5, r + rd_hi, c + 1.0, rd_col, z=z)

        # 3. Lane markings & crosswalks
        arms = int(n_conn) + int(s_conn) + int(w_conn) + int(e_conn)
        lw = max(1, int(hw * 0.032))
        lane_col = (232, 194, 92)
        cross_col = (218, 226, 238)
        if arms >= 3:
            if n_conn:
                for ck in (0.30, 0.42, 0.58, 0.70):
                    pygame.draw.line(surf, cross_col, _local_iso(ox, oy, hw, hh, r + 0.14, c + ck, z), _local_iso(ox, oy, hw, hh, r + 0.24, c + ck, z), lw)
            if s_conn:
                for ck in (0.30, 0.42, 0.58, 0.70):
                    pygame.draw.line(surf, cross_col, _local_iso(ox, oy, hw, hh, r + 0.76, c + ck, z), _local_iso(ox, oy, hw, hh, r + 0.86, c + ck, z), lw)
            if w_conn:
                for rk in (0.30, 0.42, 0.58, 0.70):
                    pygame.draw.line(surf, cross_col, _local_iso(ox, oy, hw, hh, r + rk, c + 0.14, z), _local_iso(ox, oy, hw, hh, r + rk, c + 0.24, z), lw)
            if e_conn:
                for rk in (0.30, 0.42, 0.58, 0.70):
                    pygame.draw.line(surf, cross_col, _local_iso(ox, oy, hw, hh, r + rk, c + 0.76, z), _local_iso(ox, oy, hw, hh, r + rk, c + 0.86, z), lw)
        else:
            if w_conn and e_conn:
                pygame.draw.line(surf, lane_col, _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.12, z), _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.36, z), lw)
                pygame.draw.line(surf, lane_col, _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.64, z), _local_iso(ox, oy, hw, hh, r + 0.50, c + 0.88, z), lw)
            if n_conn and s_conn:
                pygame.draw.line(surf, lane_col, _local_iso(ox, oy, hw, hh, r + 0.12, c + 0.50, z), _local_iso(ox, oy, hw, hh, r + 0.36, c + 0.50, z), lw)
                pygame.draw.line(surf, lane_col, _local_iso(ox, oy, hw, hh, r + 0.64, c + 0.50, z), _local_iso(ox, oy, hw, hh, r + 0.88, c + 0.50, z), lw)

        if tile.road_raised:
            para = (56, 189, 248)
            pygame.draw.line(surf, para, _local_iso(ox, oy, hw, hh, r + sw_hi, c + sw_lo, z + 1), _local_iso(ox, oy, hw, hh, r + sw_hi, c + sw_hi, z + 1), max(1, lw))
            pygame.draw.line(surf, para, _local_iso(ox, oy, hw, hh, r + sw_lo, c + sw_hi, z + 1), _local_iso(ox, oy, hw, hh, r + sw_hi, c + sw_hi, z + 1), max(1, lw))

        if drain_inline:
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.64, c + 0.36, r + 0.78, c + 0.64, (28, 38, 52), z=z)
            slit_col = (245, 158, 11) if tile.drain_clogged else (56, 189, 248)
            _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.64, c + 0.36, r + 0.78, c + 0.64, slit_col, width=max(1, lw), z=z)

    def _draw_iso_drain_pad(
        self,
        surf: pygame.Surface,
        ox: float,
        oy: float,
        hw: float,
        hh: float,
        tile: TileState,
    ) -> None:
        r, c = tile.row, tile.col
        _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.14, c + 0.14, r + 0.86, c + 0.86, (118, 126, 138))
        _draw_quad_grid(surf, ox, oy, hw, hh, r + 0.28, c + 0.28, r + 0.72, c + 0.72, (34, 44, 56))
        slit_col = (245, 158, 11) if tile.drain_clogged else (56, 189, 248)
        for k in (0.36, 0.46, 0.56, 0.66):
            pygame.draw.line(surf, slit_col, _local_iso(ox, oy, hw, hh, r + k, c + 0.30), _local_iso(ox, oy, hw, hh, r + k, c + 0.70), 1)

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
        """Render the elevated 2.5D isometric city, continuous floodwater, and selection highlights."""
        frame = self.bounds.inflate(8, 8)
        pygame.draw.rect(surface, COLORS.BG_DEEP, frame, border_radius=10)
        pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, frame, width=2, border_radius=10)

        old_clip = surface.get_clip()
        surface.set_clip(self.bounds)
        surface.fill((11, 18, 33), self.bounds)

        terrain, (top_off_x, top_off_y), target_tw = self._ensure_cached_terrain(city_state)
        grid_ox, grid_oy = self.grid_origin
        terrain_x = int(round(grid_ox - top_off_x))
        terrain_y = int(round(grid_oy - top_off_y))

        # 1. Pre-rendered 2.5D terrain slab, roads, sidewalks, yards, and canal bed
        surface.blit(terrain, (terrain_x, terrain_y))

        # 2. Animated canal currents, reflection highlights, & shoreline glints along canal sections
        hw = target_tw * 0.5
        hh = hw * 0.5
        self._draw_canal_animations(surface, grid_ox, grid_oy, hw, hh, city_state, water_matrix)

        # Advance visual road traffic lazily on draw using pending dt and actual flood matrix
        if self.traffic_enabled:
            if self._pending_traffic_dt > 0.0:
                self.traffic_manager.update(self._pending_traffic_dt, city_state, water_matrix)
                self._pending_traffic_dt = 0.0
            else:
                self.traffic_manager.sync_city(city_state)
        vehicle_buckets = self.traffic_manager.vehicles_by_tile() if self.traffic_enabled else {}

        # 3. Optional AI Risk Heatmap Diamonds projected on the ground plane
        if heatmap_matrix is not None:
            risk_surf = self._ensure_cached_risk_surface(
                city_state,
                heatmap_matrix,
                terrain.get_width(),
                terrain.get_height(),
                top_off_x,
                top_off_y,
                hw,
                hh,
                target_tw,
            )
            surface.blit(risk_surf, (terrain_x, terrain_y))

        # 4. Continuous Isometric Floodwater Layer (ground plane: surrounds buildings & floods streets)
        if water_matrix is not None and self._terrain_key is not None:
            wdata = self._water_renderer.get_water_render_data(
                water_matrix,
                city_state,
                terrain.get_width(),
                terrain.get_height(),
                top_off_x,
                top_off_y,
                hw,
                hh,
                geometry_key=self._terrain_key,
            )
            if wdata is not None:
                surface.blit(wdata.surface, (terrain_x, terrain_y))
                self._draw_water_ripples(surface, terrain_x, terrain_y, hw, wdata.ripple_anchors)

        # 5. Subtle District Boundary Dividers on ground plane (beneath taller 3D towers!)
        n = city_state.grid_size
        for row_idx, d_id in ((5, "CENTRAL"), (10, "SOUTH")):
            accent = DISTRICT_ACCENTS.get(d_id, COLORS.ACCENT_BLUE)
            p_start = (grid_ox - row_idx * hw, grid_oy + row_idx * hh)
            p_end = (grid_ox + (n - row_idx) * hw, grid_oy + (row_idx + n) * hh)
            pygame.draw.line(surface, accent, p_start, p_end, 2)

        # 5b. Placement-mode ground highlighting (eligible targets glow; ineligible dim cleanly)
        if placement_eligibility is not None:
            place_ov = pygame.Surface(self.bounds.size, pygame.SRCALPHA)
            bx0, by0 = self.bounds.topleft
            pulse = 0.5 + 0.5 * math.sin(self._anim_time * 5.0)
            elig_fill = (24, 224, 152, int(85 + 42 * pulse))
            elig_edge = (110, 255, 200, 225)
            inelig_fill = (8, 12, 22, 115)
            for r in range(n):
                for c in range(n):
                    ok = bool(placement_eligibility.get((r, c), False))
                    d_pts = [
                        (grid_ox + (c - r) * hw - bx0, grid_oy + (r + c) * hh - by0),
                        (grid_ox + (c + 1 - r) * hw - bx0, grid_oy + (r + c + 1) * hh - by0),
                        (grid_ox + (c - r) * hw - bx0, grid_oy + (r + c + 2) * hh - by0),
                        (grid_ox + (c - 1 - r) * hw - bx0, grid_oy + (r + c + 1) * hh - by0),
                    ]
                    if ok:
                        pygame.draw.polygon(place_ov, elig_fill, d_pts)
                        pygame.draw.polygon(place_ov, elig_edge, d_pts, width=2)
                    else:
                        pygame.draw.polygon(place_ov, inelig_fill, d_pts)
            surface.blit(place_ov, self.bounds.topleft)

        # 6. Painter's-order 3D Structures (buildings, towers, parks, trees, bridges) & Vehicles
        grid = city_state.grid
        anc_x, anc_y = self._sprite_atlas.sprite_anchor_offset(target_tw)
        has_surface_water = water_matrix is not None and bool(np.any(np.asarray(water_matrix) >= DRY_DEPTH_THRESHOLD_M))
        headlights_on = self._inclement_weather or has_surface_water
        for diag in range(2 * n - 1):
            for r in range(max(0, diag - (n - 1)), min(n, diag + 1)):
                c = diag - r
                t = grid[r][c]
                is_br, br_orient = _is_bridge_tile(grid, r, c)
                sprite = self._sprite_atlas.get_tile_object_sprite(
                    t,
                    grid,
                    is_bridge=is_br,
                    bridge_orient=br_orient,
                    target_tile_w=target_tw,
                )
                if sprite is not None:
                    vx = grid_ox + (c - r) * hw
                    vy = grid_oy + (r + c) * hh
                    surface.blit(sprite, (int(round(vx - anc_x)), int(round(vy - anc_y))))

                    # Animated shoreline foam lapping against flooded building bases & retaining plinths
                    if water_matrix is not None and not is_br:
                        d_val = float(water_matrix[r, c])
                        if d_val >= DRY_DEPTH_THRESHOLD_M and t.tile_type in ("residential", "drainage", "park"):
                            self._draw_building_water_lap(surface, vx, vy, hw, hh, d_val)

                # Draw animated vehicles traveling through this tile in strict Painter's depth order
                if self.traffic_enabled:
                    tile_vehs = vehicle_buckets.get((r, c))
                    if tile_vehs:
                        self._draw_tile_vehicles(
                            surface,
                            tile_vehs,
                            grid,
                            grid_ox,
                            grid_oy,
                            hw,
                            hh,
                            target_tw,
                            headlights_on,
                        )

        # 6b. Subtle Environmental Animations (park fountains, lamp glow, canopy breeze, tower beacons)
        if self.env_animation_enabled:
            self._draw_environmental_animations(surface, grid_ox, grid_oy, hw, hh, target_tw, has_surface_water)

        # 7. Hover & Active Selection Diamond Highlight on Ground Tile
        if self.hovered_tile is not None and show_selection:
            hr, hc = self.hovered_tile
            h_pts = [
                (grid_ox + (hc - hr) * hw, grid_oy + (hr + hc) * hh),
                (grid_ox + (hc + 1 - hr) * hw, grid_oy + (hr + hc + 1) * hh),
                (grid_ox + (hc - hr) * hw, grid_oy + (hr + hc + 2) * hh),
                (grid_ox + (hc - 1 - hr) * hw, grid_oy + (hr + hc + 1) * hh),
            ]
            if placement_eligibility is not None:
                ok_hover = bool(placement_eligibility.get((hr, hc), False))
                hover_col = (110, 255, 190) if ok_hover else COLORS.DANGER
                pygame.draw.polygon(surface, hover_col, h_pts, width=3)
                if not ok_hover:
                    cx_h = grid_ox + (hc - hr) * hw
                    cy_h = grid_oy + (hr + hc + 1) * hh
                    pygame.draw.line(surface, COLORS.DANGER, (cx_h - 6, cy_h - 4), (cx_h + 6, cy_h + 4), 2)
                    pygame.draw.line(surface, COLORS.DANGER, (cx_h + 6, cy_h - 4), (cx_h - 6, cy_h + 4), 2)
            else:
                pygame.draw.polygon(surface, COLORS.ACCENT_BLUE, h_pts, width=2)

        if deployment_flash is not None:
            fr, fc, f_alpha = deployment_flash
            if 0.0 < f_alpha <= 1.0:
                f_pts = [
                    (grid_ox + (fc - fr) * hw, grid_oy + (fr + fc) * hh),
                    (grid_ox + (fc + 1 - fr) * hw, grid_oy + (fr + fc + 1) * hh),
                    (grid_ox + (fc - fr) * hw, grid_oy + (fr + fc + 2) * hh),
                    (grid_ox + (fc - 1 - fr) * hw, grid_oy + (fr + fc + 1) * hh),
                ]
                pygame.draw.polygon(surface, (110, 255, 196), f_pts, width=3)
                cx_f = int(round(grid_ox + (fc - fr) * hw))
                cy_f = int(round(grid_oy + (fr + fc + 1) * hh))
                pygame.draw.circle(surface, (110, 255, 196), (cx_f, cy_f), max(6, int(hw * (1.2 - 0.5 * f_alpha))), 2)

        if city_state.selected_tile is not None and show_selection:
            sr, sc = city_state.selected_tile
            pulse = int(195 + 60 * math.sin(self._anim_time * 5.0))
            sel_col = (52, min(255, pulse), 192)
            s_pts = [
                (grid_ox + (sc - sr) * hw, grid_oy + (sr + sc) * hh),
                (grid_ox + (sc + 1 - sr) * hw, grid_oy + (sr + sc + 1) * hh),
                (grid_ox + (sc - sr) * hw, grid_oy + (sr + sc + 2) * hh),
                (grid_ox + (sc - 1 - sr) * hw, grid_oy + (sr + sc + 1) * hh),
            ]
            pygame.draw.polygon(surface, sel_col, s_pts, width=2)
            bx, by = s_pts[2]
            pygame.draw.line(surface, (236, 253, 245), (bx, by), (bx, by - max(5, int(hh * 0.4))), 2)

        if comparison_markers:
            m_font = get_font(12, bold=True)
            for idx_m, (mr, mc) in enumerate(comparison_markers, start=1):
                is_best = best_marker is not None and (mr, mc) == tuple(best_marker)
                m_pts = [
                    (grid_ox + (mc - mr) * hw, grid_oy + (mr + mc) * hh),
                    (grid_ox + (mc + 1 - mr) * hw, grid_oy + (mr + mc + 1) * hh),
                    (grid_ox + (mc - mr) * hw, grid_oy + (mr + mc + 2) * hh),
                    (grid_ox + (mc - 1 - mr) * hw, grid_oy + (mr + mc + 1) * hh),
                ]
                ring_col = COLORS.ACCENT_GREEN_BRIGHT if is_best else COLORS.ACCENT_BLUE
                pygame.draw.polygon(surface, ring_col, m_pts, width=3)
                cx_m = int(round(grid_ox + (mc - mr) * hw))
                cy_m = int(round(grid_oy + (mr + mc + 1) * hh))
                badge_txt = f"#{idx_m} BEST" if is_best else f"#{idx_m}"
                ts = m_font.render(badge_txt, True, COLORS.WHITE)
                pill = pygame.Rect(cx_m - ts.get_width() // 2 - 6, cy_m - 10, ts.get_width() + 12, 20)
                pygame.draw.rect(surface, (14, 52, 42) if is_best else (16, 36, 68), pill, border_radius=5)
                pygame.draw.rect(surface, ring_col, pill, width=2, border_radius=5)
                surface.blit(ts, (pill.x + 6, pill.y + 3))

        # Clean top-left District Legend Strip (skip on compact mini-maps)
        if self.show_district_labels and self.bounds.width >= 320:
            tag_font = get_font(12, bold=True)
            dx_pill = self.bounds.left + 8
            dy_pill = self.bounds.top + 8
            for d in city_state.districts:
                accent = DISTRICT_ACCENTS.get(d.id, COLORS.ACCENT_BLUE)
                ts = tag_font.render(d.id, True, COLORS.WHITE)
                pill = pygame.Rect(dx_pill, dy_pill, ts.get_width() + 14, 20)
                pygame.draw.rect(surface, (10, 18, 34), pill, border_radius=5)
                pygame.draw.rect(surface, accent, pill, width=1, border_radius=5)
                surface.blit(ts, (pill.x + 7, pill.y + 3))
                dx_pill += pill.width + 6

        # Visible clickable zoom toolbar (+ / - / % / Fit) clipped safely inside viewport
        self._draw_zoom_controls(surface)
        surface.set_clip(old_clip)

    def _draw_zoom_controls(self, surface: pygame.Surface) -> None:
        if self.show_living_controls:
            for btn in self.living_buttons:
                btn.draw(surface)
        if self.show_zoom_controls:
            pct_text = f"{int(round(self.zoom * 100))}%"
            pygame.draw.rect(surface, (14, 24, 44), self.zoom_badge_rect, border_radius=5)
            pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, self.zoom_badge_rect, width=1, border_radius=5)
            pct_font = get_font(11 if self.bounds.width < 320 else 12, bold=True)
            pct_surf = pct_font.render(pct_text, True, COLORS.ACCENT_BLUE)
            surface.blit(
                pct_surf,
                (
                    self.zoom_badge_rect.centerx - pct_surf.get_width() // 2,
                    self.zoom_badge_rect.centery - pct_surf.get_height() // 2,
                ),
            )
            for btn in self.zoom_buttons:
                btn.draw(surface)
        if self.btn_expand is not None and self.show_expand_button and self.on_expand is not None:
            self.btn_expand.draw(surface)

    def _draw_canal_animations(
        self,
        surface: pygame.Surface,
        grid_ox: float,
        grid_oy: float,
        hw: float,
        hh: float,
        city_state: CityState,
        water_matrix: Optional[np.ndarray],
    ) -> None:
        """Render lightweight directional canal currents, reflections, and bank glints."""
        n = city_state.grid_size
        grid = city_state.grid
        speed = 0.52 if water_matrix is None else 0.72
        for r, c, is_br in self._canal_coords:
            if is_br:
                continue
            # Flowing downstream along +r
            shift_1 = ((self._anim_time * speed + r * 0.21 + c * 0.13) % 0.72) + 0.14
            shift_2 = ((self._anim_time * (speed * 0.72) + r * 0.37 + 0.45) % 0.72) + 0.14
            p0 = _local_iso(grid_ox, grid_oy, hw, hh, r + shift_1, c + 0.26)
            p1 = _local_iso(grid_ox, grid_oy, hw, hh, r + shift_1, c + 0.68)
            pygame.draw.line(surface, (98, 212, 252), p0, p1, 1)
            q0 = _local_iso(grid_ox, grid_oy, hw, hh, r + shift_2, c + 0.36)
            q1 = _local_iso(grid_ox, grid_oy, hw, hh, r + shift_2, c + 0.78)
            pygame.draw.line(surface, (62, 182, 232), q0, q1, 1)

            if self.env_animation_enabled and water_matrix is not None:
                # Subtle animated overflow ripple along banks where neighbor actually floods
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and grid[nr][nc].tile_type != "water":
                        if float(water_matrix[nr, nc]) >= DRY_DEPTH_THRESHOLD_M:
                            wobble = 0.03 * math.sin(self._anim_time * 3.2 + r + c)
                            if dr != 0:
                                br_pos = r + (0.96 + wobble if dr > 0 else 0.04 + wobble)
                                e0 = _local_iso(grid_ox, grid_oy, hw, hh, br_pos, c + 0.20)
                                e1 = _local_iso(grid_ox, grid_oy, hw, hh, br_pos, c + 0.80)
                            else:
                                bc_pos = c + (0.96 + wobble if dc > 0 else 0.04 + wobble)
                                e0 = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.20, bc_pos)
                                e1 = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.80, bc_pos)
                            pygame.draw.line(surface, (186, 230, 253), e0, e1, 1)

    def _draw_tile_vehicles(
        self,
        surface: pygame.Surface,
        vehicles: list,
        grid: list[list[TileState]],
        grid_ox: float,
        grid_oy: float,
        hw: float,
        hh: float,
        target_tw: int,
        headlights_on: bool,
    ) -> None:
        v_anc_x, v_anc_y = self.traffic_manager.sprite_atlas.anchor_offset(target_tw)
        scale = max(0.22, target_tw / float(CANON_TILE_W))
        n = len(grid)
        for v in vehicles:
            rf, cf = v.current_grid_pos()
            dr, dc = v.current_heading()
            # Right-hand lane lateral offset perpendicular to travel vector
            lat_r = dc * 0.13
            lat_c = -dr * 0.13
            r_center = rf + 0.5 + lat_r
            c_center = cf + 0.5 + lat_c

            tr = max(0, min(n - 1, int(round(rf))))
            tc = max(0, min(n - 1, int(round(cf))))
            t = grid[tr][tc]
            is_br, _ = _is_bridge_tile(grid, tr, tc)
            if is_br:
                z_lift = 13.0 * scale
            elif t.road_raised:
                z_lift = max(2.5, hh * 0.28)
            else:
                z_lift = 0.0

            vx = grid_ox + (c_center - r_center) * hw
            vy = grid_oy + (r_center + c_center) * hh - z_lift
            spr = self.traffic_manager.sprite_atlas.get_sprite(
                v.kind,
                v.color_idx,
                (dr, dc),
                headlights_on or v.slowed_for_flood,
                target_tw,
            )
            surface.blit(spr, (int(round(vx - v_anc_x)), int(round(vy - v_anc_y))))
            if v.stopped_for_flood:
                # Subtle brake/hazard indicator when stopped before unsafe flooded street
                pygame.draw.circle(surface, (245, 158, 11), (int(round(vx)), int(round(vy - 8 * scale))), max(2, int(round(2.5 * scale))))

    def _draw_environmental_animations(
        self,
        surface: pygame.Surface,
        grid_ox: float,
        grid_oy: float,
        hw: float,
        hh: float,
        target_tw: int,
        inclement: bool,
    ) -> None:
        t = self._anim_time
        scale = target_tw / float(CANON_TILE_W)

        # 1. Animated park fountains (gentle concentric water ring & droplet sparkle)
        for r, c in self._fountain_tiles:
            fx, fy = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.50, c + 0.50)
            pulse = (t * 1.4 + r * 0.3) % 1.0
            rx = max(2, int(round((3.0 + 7.5 * pulse) * scale)))
            ry = max(1, rx // 2)
            pygame.draw.ellipse(surface, (186, 230, 253), (int(fx - rx), int(fy - ry), rx * 2, ry * 2), 1)
            jet_h = int(round((3.0 + 2.5 * abs(math.sin(t * 4.5 + c))) * scale))
            pygame.draw.line(surface, (224, 242, 254), (int(fx), int(fy)), (int(fx), int(fy - jet_h)), 1)

        # 2. Park lamp warm glow shimmer
        for r, c in self._lamp_tiles:
            lx, ly = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.42, c + 0.58)
            glow_y = int(round(ly - 13.0 * scale))
            rad = max(2, int(round((3.0 if not inclement else 4.2) * scale)))
            if int((t * 3.0 + r + c) % 4) != 0 or inclement:
                pygame.draw.circle(surface, (254, 240, 138), (int(round(lx)), glow_y), max(1, rad // 2))

        # 3. Tree canopy sunlit breeze leaf glint
        for r, c in self._tree_shimmer_tiles:
            sway = math.sin(t * 1.8 + r * 0.7 + c * 0.5) * 1.6 * scale
            tx, ty = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.24, c + 0.24)
            pygame.draw.circle(
                surface,
                (134, 239, 172),
                (int(round(tx + sway)), int(round(ty - 14.0 * scale))),
                max(1, int(round(2.0 * scale))),
            )

        # 4. Tall Central tower blinking aviation beacons & HVAC motion
        blink_on = math.sin(t * 3.4) > 0.15
        if blink_on:
            for r, c, z_canon in self._beacon_tiles:
                bx, by = _local_iso(grid_ox, grid_oy, hw, hh, r + 0.48, c + 0.48, z=z_canon * scale)
                pygame.draw.circle(surface, (248, 113, 113), (int(round(bx)), int(round(by))), max(2, int(round(2.4 * scale))))

    def _ensure_cached_risk_surface(
        self,
        city_state: CityState,
        heatmap_matrix: np.ndarray,
        surf_w: int,
        surf_h: int,
        top_x: float,
        top_y: float,
        hw: float,
        hh: float,
        target_tw: int,
    ) -> pygame.Surface:
        arr = np.ascontiguousarray(heatmap_matrix, dtype=np.float32)
        h_sig = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
        rkey = (surf_w, surf_h, target_tw, h_sig)
        if self._risk_cache_key == rkey and self._risk_surface is not None:
            return self._risk_surface

        rsurf = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
        n = city_state.grid_size
        for r in range(n):
            for c in range(n):
                risk = float(arr[r, c])
                if risk < -0.5 or math.isnan(risk):
                    continue
                if city_state.grid[r][c].tile_type == "water" and risk <= 0.01:
                    continue
                risk = max(0.0, min(1.0, risk))
                if risk < 0.35:
                    fill_col = (16, 185, 129, int(58 + risk * 76))
                    edge_col = (16, 185, 129, 195)
                    ew = 1
                elif risk < 0.65:
                    fill_col = (245, 158, 11, int(98 + risk * 86))
                    edge_col = (245, 158, 11, 220)
                    ew = 2
                else:
                    fill_col = (239, 68, 68, int(132 + risk * 92))
                    edge_col = (248, 113, 113, 240)
                    ew = 2
                pts = [
                    (top_x + (c - r) * hw, top_y + (r + c) * hh),
                    (top_x + (c + 1 - r) * hw, top_y + (r + c + 1) * hh),
                    (top_x + (c - r) * hw, top_y + (r + c + 2) * hh),
                    (top_x + (c - 1 - r) * hw, top_y + (r + c + 1) * hh),
                ]
                pygame.draw.polygon(rsurf, fill_col, pts)
                pygame.draw.polygon(rsurf, edge_col, pts, width=ew)

        if pygame.display.get_surface() is not None:
            rsurf = rsurf.convert_alpha()
        self._risk_cache_key = rkey
        self._risk_surface = rsurf
        return rsurf

    def _draw_iso_risk_diamond(
        self,
        surface: pygame.Surface,
        ox: float,
        oy: float,
        hw: float,
        hh: float,
        r: int,
        c: int,
        risk: float,
    ) -> None:
        risk = max(0.0, min(1.0, risk))
        pts = [
            (ox + (c - r) * hw, oy + (r + c) * hh),
            (ox + (c + 1 - r) * hw, oy + (r + c + 1) * hh),
            (ox + (c - r) * hw, oy + (r + c + 2) * hh),
            (ox + (c - 1 - r) * hw, oy + (r + c + 1) * hh),
        ]
        if risk < 0.35:
            col = (16, 185, 129)
        elif risk < 0.65:
            col = (245, 158, 11)
        else:
            col = (239, 68, 68)
        pygame.draw.polygon(surface, col, pts, width=2)

    def _draw_water_ripples(
        self,
        surface: pygame.Surface,
        terrain_x: int,
        terrain_y: int,
        hw: float,
        anchors: list[tuple[int, int, float, float]],
    ) -> None:
        if not anchors:
            return
        t = self._anim_time
        span = max(3, int(hw * 0.15))
        for ax, ay, depth, phase in anchors:
            speed = 2.6 if depth >= DEEP_FLOOD_THRESHOLD_M else 2.1
            drift = int(round(math.sin(t * speed + phase) * 2.4))
            bob = int(round(math.cos(t * 1.7 + phase) * 1.2))
            col = (192, 232, 255) if depth >= DEEP_FLOOD_THRESHOLD_M else (160, 216, 250)
            px = terrain_x + ax + drift
            py = terrain_y + ay + bob
            pygame.draw.lines(surface, col, False, [(px - span, py + 1), (px, py), (px + span, py - 1)], 1)

    def _draw_building_water_lap(
        self,
        surface: pygame.Surface,
        vx: float,
        vy: float,
        hw: float,
        hh: float,
        depth: float,
    ) -> None:
        """Draw crisp animated isometric shoreline foam hugging flooded building foundations."""
        wave = 0.015 * math.sin(self._anim_time * 3.0 + vx * 0.1)
        foam = (222, 245, 255) if depth < DEEP_FLOOD_THRESHOLD_M else (156, 206, 254)
        p_sw0 = (vx + (0.16 - (0.84 + wave)) * hw, vy + ((0.84 + wave) + 0.16) * hh)
        p_bot = (vx + ((0.84 + wave) - (0.84 + wave)) * hw, vy + ((0.84 + wave) + (0.84 + wave)) * hh)
        p_se0 = (vx + ((0.84 + wave) - 0.16) * hw, vy + (0.16 + (0.84 + wave)) * hh)
        pygame.draw.lines(surface, foam, False, [p_sw0, p_bot, p_se0], 1)
