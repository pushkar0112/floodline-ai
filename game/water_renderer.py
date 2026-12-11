"""Continuous vectorized floodwater surface renderer for FLOODLINE AI.

Transforms the simulator's discrete 15x15 `water_matrix` (metres) into a smooth,
physically grounded top-down floodwater layer for visual presentation only.
Interpolation is never used for flood metrics, resilience scores, or household
impact calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Optional
import numpy as np
import pygame

from game.game_state import CityState
from simulation.flood_engine import (
    DEEP_FLOOD_THRESHOLD_M,
    DRY_DEPTH_THRESHOLD_M,
    MODERATE_FLOOD_THRESHOLD_M,
)

# Continuous depth->RGBA lookup stops aligned with authoritative thresholds:
# Dry (<0.12 m), Shallow (0.12 m+), Moderate (0.45 m+), Deep (0.90 m+).
_DEPTH_STOPS = np.array([0.0, 0.118, 0.120, 0.250, 0.450, 0.700, 0.900, 1.350], dtype=np.float32)
_RED_STOPS = np.array([96, 118, 108, 60, 24, 18, 14, 10], dtype=np.float32)
_GREEN_STOPS = np.array([196, 212, 202, 168, 132, 94, 60, 40], dtype=np.float32)
_BLUE_STOPS = np.array([248, 252, 248, 234, 218, 194, 168, 134], dtype=np.float32)
_ALPHA_STOPS = np.array([0, 0, 58, 104, 142, 178, 206, 232], dtype=np.float32)


@dataclass
class WaterRenderData:
    """Cached continuous floodwater surface and lightweight animation metadata."""

    surface: pygame.Surface
    deep_mask_surface: Optional[pygame.Surface]
    ripple_anchors: list[tuple[int, int, float, float]]  # (x, y, depth_m, phase)


def _dilate_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Binary morphological dilation via shifted NumPy slices (axis order [y, x])."""
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            if dy * dy + dx * dx > radius * radius + 1:
                continue
            y_src = slice(max(0, -dy), h - max(0, dy))
            y_dst = slice(max(0, dy), h - max(0, -dy))
            x_src = slice(max(0, -dx), w - max(0, dx))
            x_dst = slice(max(0, dx), w - max(0, -dx))
            out[y_dst, x_dst] |= mask[y_src, x_src]
    return out


def _erode_edge(mask: np.ndarray) -> np.ndarray:
    """Return True on foreground pixels touching at least one background pixel."""
    edge = np.zeros_like(mask, dtype=bool)
    edge[1:, :] |= mask[1:, :] & (~mask[:-1, :])
    edge[:-1, :] |= mask[:-1, :] & (~mask[1:, :])
    edge[:, 1:] |= mask[:, 1:] & (~mask[:, :-1])
    edge[:, :-1] |= mask[:, :-1] & (~mask[:, 1:])
    return edge


def prepare_visual_depth_grid(
    water_matrix: np.ndarray,
    city_state: CityState,
) -> np.ndarray:
    """Build a non-mutating visual node grid coupling canal edges to flooded land banks.

    Canal tiles drain out to ~0 m in the numerical solver, which would otherwise
    pull interpolated bank depths down to zero right along flooded streets.
    Strictly where an adjacent land tile is flooded (>= 0.12 m), the visual
    canal node adopts its flooded neighbor depth so overflow bridges continuously
    over the embankment. Dry canal stretches remain at 0.0 m.
    """
    n = city_state.grid_size
    raw = np.asarray(water_matrix, dtype=np.float32)
    if raw.shape != (n, n):
        return np.zeros((n, n), dtype=np.float32)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    raw = np.maximum(raw, 0.0)
    vis = raw.copy()

    grid = city_state.grid
    for r in range(n):
        for c in range(n):
            if grid[r][c].tile_type != "water":
                continue
            adj_max = 0.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and grid[nr][nc].tile_type != "water":
                    adj_max = max(adj_max, float(raw[nr, nc]))
            vis[r, c] = adj_max if adj_max >= DRY_DEPTH_THRESHOLD_M else 0.0
    return vis


class ContinuousWaterRenderer:
    """Builds and caches smooth continuous floodwater surfaces from `water_matrix`."""

    def __init__(self) -> None:
        self._coord_cache_key: Optional[tuple[int, int, int]] = None
        self._interp_arrays: Optional[tuple[np.ndarray, ...]] = None
        self._refl_wave: Optional[np.ndarray] = None

        self._cached_key: Optional[tuple] = None
        self._cached_result: Optional[WaterRenderData] = None

    @property
    def cached_surface(self) -> Optional[pygame.Surface]:
        """Return currently cached water Surface, or None when dry / cleared."""
        return self._cached_result.surface if self._cached_result is not None else None

    def invalidate(self) -> None:
        """Drop any cached floodwater surface."""
        self._cached_key = None
        self._cached_result = None

    def _ensure_coord_tables(self, n: int, grid_px: int, tile_size: int) -> None:
        ckey = (n, grid_px, tile_size)
        if self._coord_cache_key == ckey and self._interp_arrays is not None:
            return

        u = (np.arange(grid_px, dtype=np.float32) + 0.5) / float(tile_size) - 0.5
        u = np.clip(u, 0.0, float(n - 1))
        i0 = np.floor(u).astype(np.int32)
        t = (u - i0).astype(np.float32)

        # Clamped 4-tap Mitchell-Netravali (B=1/3, C=1/3) bicubic weights remove bilinear diamond facets
        def _mitchell(x: np.ndarray) -> np.ndarray:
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

        im1 = np.clip(i0 - 1, 0, n - 1)
        ip1 = np.clip(i0 + 1, 0, n - 1)
        ip2 = np.clip(i0 + 2, 0, n - 1)
        wm1 = _mitchell(t + 1.0)
        w0 = _mitchell(t)
        wp1 = _mitchell(t - 1.0)
        wp2 = _mitchell(t - 2.0)

        yy, xx = np.mgrid[0:grid_px, 0:grid_px].astype(np.float32)
        refl = 0.5 * np.sin(0.11 * xx + 0.07 * yy) + 0.5 * np.cos(0.06 * xx - 0.10 * yy)

        self._coord_cache_key = ckey
        self._interp_arrays = (im1, i0, ip1, ip2, wm1, w0, wp1, wp2, t)
        self._refl_wave = refl.astype(np.float32)

    def get_water_render_data(
        self,
        water_matrix: Optional[np.ndarray],
        city_state: CityState,
        grid_px: int,
        tile_size: int,
        *,
        geometry_key: tuple,
        protrusion_mask: Optional[np.ndarray] = None,
        bridge_mask: Optional[np.ndarray] = None,
        canal_mask: Optional[np.ndarray] = None,
        raised_road_mask: Optional[np.ndarray] = None,
        wall_foam_ring: Optional[np.ndarray] = None,
    ) -> Optional[WaterRenderData]:
        """Return cached continuous water surface data, rebuilding only on change."""
        if water_matrix is None:
            return None

        raw_arr = np.ascontiguousarray(water_matrix, dtype=np.float32)
        n = city_state.grid_size
        if raw_arr.shape != (n, n):
            return None

        # Zero-allocation check for dry scenarios
        if not np.any(raw_arr >= DRY_DEPTH_THRESHOLD_M):
            self._cached_key = None
            self._cached_result = None
            return None

        matrix_sig = hashlib.blake2b(raw_arr.tobytes(), digest_size=16).digest()
        cache_key = (grid_px, tile_size, geometry_key, matrix_sig)
        if self._cached_key == cache_key:
            return self._cached_result

        vis_nodes = prepare_visual_depth_grid(raw_arr, city_state)
        self._ensure_coord_tables(n, grid_px, tile_size)
        assert self._interp_arrays is not None and self._refl_wave is not None
        im1, i0, ip1, ip2, wm1, w0, wp1, wp2, t = self._interp_arrays

        # 1. Separable Mitchell-Netravali bicubic upsampling (smooth isotropic puddles)
        # First interpolate along rows [n, grid_px], then along cols [grid_px, grid_px]
        horiz = (
            vis_nodes[:, im1] * wm1[None, :]
            + vis_nodes[:, i0] * w0[None, :]
            + vis_nodes[:, ip1] * wp1[None, :]
            + vis_nodes[:, ip2] * wp2[None, :]
        )
        d_cubic = (
            horiz[im1, :] * wm1[:, None]
            + horiz[i0, :] * w0[:, None]
            + horiz[ip1, :] * wp1[:, None]
            + horiz[ip2, :] * wp2[:, None]
        )
        # Clamp strictly non-negative and zero out far dry tails using bilinear reference
        d_bilin = (
            vis_nodes[i0[:, None], i0[None, :]] * ((1.0 - t)[:, None] * (1.0 - t)[None, :])
            + vis_nodes[i0[:, None], ip1[None, :]] * ((1.0 - t)[:, None] * t[None, :])
            + vis_nodes[ip1[:, None], i0[None, :]] * (t[:, None] * (1.0 - t)[None, :])
            + vis_nodes[ip1[:, None], ip1[None, :]] * (t[:, None] * t[None, :])
        )
        d_px = np.where(d_bilin < 0.035, 0.0, np.maximum(0.0, d_cubic)).astype(np.float32)

        # 2. Vectorized RGBA LUT matching Dry / Shallow (0.12) / Moderate (0.45) / Deep (0.90)
        red = np.interp(d_px, _DEPTH_STOPS, _RED_STOPS)
        green = np.interp(d_px, _DEPTH_STOPS, _GREEN_STOPS)
        blue = np.interp(d_px, _DEPTH_STOPS, _BLUE_STOPS)
        alpha = np.interp(d_px, _DEPTH_STOPS, _ALPHA_STOPS)

        # Subsurface sky/wave reflections in continuous pools
        refl_weight = np.clip((d_px - 0.16) / 0.28, 0.0, 1.0)
        refl_delta = self._refl_wave * 9.0 * refl_weight
        red = red + refl_delta
        green = green + refl_delta * 1.15
        blue = blue + refl_delta * 0.9

        flooded = d_px >= DRY_DEPTH_THRESHOLD_M

        # 3. Organic shoreline foam contour along the outer water boundary
        shore_edge = _erode_edge(flooded)
        shore_band = flooded & (d_px < 0.165)
        foam_mask = shore_edge | (shore_band & _dilate_mask(shore_edge, radius=1))
        if np.any(foam_mask):
            foam_mix = np.where(shore_edge, 0.72, 0.36)
            red = np.where(foam_mask, red * (1.0 - foam_mix) + 214.0 * foam_mix, red)
            green = np.where(foam_mask, green * (1.0 - foam_mix) + 242.0 * foam_mix, green)
            blue = np.where(foam_mask, blue * (1.0 - foam_mix) + 255.0 * foam_mix, blue)
            alpha = np.where(foam_mask, np.maximum(alpha, 128.0), alpha)

        # 4. Shoreline foam lapping around building walls & bridge abutments
        if wall_foam_ring is not None:
            wall_wet = flooded & wall_foam_ring
            if np.any(wall_wet):
                red = np.where(wall_wet, 210.0, red)
                green = np.where(wall_wet, 240.0, green)
                blue = np.where(wall_wet, 255.0, blue)
                alpha = np.where(wall_wet, np.maximum(alpha, 148.0), alpha)

        # 5. Canal interior handling: continuous soft blend over deep channel without sharp seams
        if canal_mask is not None:
            alpha = np.where(canal_mask, alpha * 0.56, alpha)

        # 6. Bridges stay dry above canal overflow (unless depth >= DEEP_FLOOD_THRESHOLD_M)
        if bridge_mask is not None:
            bridge_dry = bridge_mask & (d_px < DEEP_FLOOD_THRESHOLD_M + 0.15)
            alpha = np.where(bridge_dry, 0.0, alpha)

        # Raised roads shed shallow water cleanly until surge reaches deep threshold (0.90 m)
        if raised_road_mask is not None:
            raised_clear = raised_road_mask & (d_px < DEEP_FLOOD_THRESHOLD_M)
            alpha = np.where(raised_clear, alpha * 0.35, alpha)

        rgba = np.empty((grid_px, grid_px, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(red, 0.0, 255.0).astype(np.uint8)
        rgba[..., 1] = np.clip(green, 0.0, 255.0).astype(np.uint8)
        rgba[..., 2] = np.clip(blue, 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(alpha, 0.0, 255.0).astype(np.uint8)

        water_surf = pygame.image.frombuffer(rgba.tobytes(), (grid_px, grid_px), "RGBA")
        if pygame.display.get_surface() is not None:
            water_surf = water_surf.convert_alpha()

        # Optional subtle surge glaze for roofs/trees under catastrophic >= 0.90 m flooding
        deep_mask_surface: Optional[pygame.Surface] = None
        if protrusion_mask is not None:
            deep_roofs = protrusion_mask & (d_px >= DEEP_FLOOD_THRESHOLD_M)
            if bridge_mask is not None:
                deep_roofs = deep_roofs & (~bridge_mask)
            if np.any(deep_roofs):
                deep_rgba = np.zeros((grid_px, grid_px, 4), dtype=np.uint8)
                deep_rgba[deep_roofs, 0] = 16
                deep_rgba[deep_roofs, 1] = 68
                deep_rgba[deep_roofs, 2] = 164
                deep_rgba[deep_roofs, 3] = 74
                deep_mask_surface = pygame.image.frombuffer(deep_rgba.tobytes(), (grid_px, grid_px), "RGBA")
                if pygame.display.get_surface() is not None:
                    deep_mask_surface = deep_mask_surface.convert_alpha()

        # 7. Sample sparse ripple crest anchors strictly in open flooded areas
        step = max(16, int(tile_size * 0.62))
        anchors: list[tuple[int, int, float, float]] = []
        for py in range(step // 2, grid_px - 6, step):
            for px in range(step // 2, grid_px - 6, step):
                d_val = float(d_px[py, px])
                if d_val < 0.24:
                    continue
                if canal_mask is not None and canal_mask[py, px]:
                    continue
                if protrusion_mask is not None and protrusion_mask[py, px]:
                    continue
                if bridge_mask is not None and bridge_mask[py, px]:
                    continue
                phase = (py * 0.19 + px * 0.13) % (2.0 * math.pi)
                anchors.append((px, py, d_val, phase))

        res = WaterRenderData(
            surface=water_surf,
            deep_mask_surface=deep_mask_surface,
            ripple_anchors=anchors,
        )
        self._cached_key = cache_key
        self._cached_result = res
        return res
