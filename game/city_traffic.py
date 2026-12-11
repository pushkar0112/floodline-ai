"""Phase 4.4 Animated 2.5D Isometric City Traffic for FLOODLINE AI.

Visual-only traffic simulation over Navapur's 15x15 road, inline-drain, and bridge
corridors:
- Deterministic routes validated strictly against connected drivable tiles.
- Right-hand lane offsets and raised-road / bridge elevation lifting.
- Three procedural 2.5D vehicle classes (car, bus, delivery van) with cached sprites.
- Flood-aware speed & safety stopping using the simulator `water_matrix`:
  - Dry (< 0.12 m): full cruise speed.
  - Shallow (0.12 m <= depth < 0.45 m): slowed cautious speed + headlights active.
  - Unsafe flooded (>= 0.45 m): vehicles brake cleanly before flooded road cells and
    resume automatically once road depths fall back below the unsafe threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional
import numpy as np
import pygame

from game.game_state import CityState, TileState
from game.isometric_sprites import CANON_HW, CANON_HH, CANON_TILE_W, _tint, iso_pt
from simulation.flood_engine import DRY_DEPTH_THRESHOLD_M, FLOOD_THRESHOLD_M

# Vehicle-specific visual safety thresholds aligned with flood_engine
TRAFFIC_SLOW_DEPTH_M = DRY_DEPTH_THRESHOLD_M   # 0.12 m
TRAFFIC_STOP_DEPTH_M = FLOOD_THRESHOLD_M       # 0.45 m

MAX_ACTIVE_VEHICLES = 12

# Heading index mapping: (dr, dc) -> angle slot
# 0: +col (East / bottom-right SE), 1: -col (West / top-left NW)
# 2: +row (South / bottom-left SW), 3: -row (North / top-right NE)
HEADINGS: tuple[tuple[int, int], ...] = ((0, 1), (0, -1), (1, 0), (-1, 0))


def is_drivable_tile(grid: list[list[TileState]], r: int, c: int) -> bool:
    """Return True strictly for roads, inline road drains, and canal road bridges."""
    n = len(grid)
    if not (0 <= r < n and 0 <= c < n):
        return False
    t = grid[r][c]
    if t.has_retention_pond:
        return False
    if t.tile_type == "road":
        return True
    if t.tile_type == "water":
        ew = c > 0 and c + 1 < n and grid[r][c - 1].tile_type == "road" and grid[r][c + 1].tile_type == "road"
        ns = r > 0 and r + 1 < n and grid[r - 1][c].tile_type == "road" and grid[r + 1][c].tile_type == "road"
        return ew or ns
    if t.tile_type == "drainage":
        ew = c > 0 and c + 1 < n and grid[r][c - 1].tile_type == "road" and grid[r][c + 1].tile_type == "road"
        ns = r > 0 and r + 1 < n and grid[r - 1][c].tile_type == "road" and grid[r + 1][c].tile_type == "road"
        return ew or ns
    return False


def _validate_route(grid: list[list[TileState]], waypoints: list[tuple[int, int]], closed: bool) -> list[tuple[int, int]]:
    """Verify every waypoint and orthogonal step lies on connected drivable tiles."""
    if len(waypoints) < 2:
        return []
    for r, c in waypoints:
        if not is_drivable_tile(grid, r, c):
            return []
    count = len(waypoints)
    limit = count if closed else count - 1
    for i in range(limit):
        r0, c0 = waypoints[i]
        r1, c1 = waypoints[(i + 1) % count]
        if abs(r1 - r0) + abs(c1 - c0) != 1:
            return []
    return list(waypoints)


def extract_deterministic_routes(grid: list[list[TileState]]) -> list[tuple[list[tuple[int, int]], bool]]:
    """Build deterministic curated routes along Navapur's verified drivable arteries."""
    candidate_specs: list[tuple[list[tuple[int, int]], bool]] = [
        # 1. North West 12-tile Closed Neighborhood Loop
        (
            [
                (0, 0), (0, 1), (0, 2), (0, 3),
                (1, 3), (2, 3), (3, 3), (3, 2),
                (3, 1), (3, 0), (2, 0), (1, 0),
            ],
            True,
        ),
        # 2. North Main Boulevard crossing Bridge (3, 6)
        ([(3, c) for c in range(15)], False),
        # 3. North-East Avenue corridor
        (
            [
                (0, 10), (1, 10), (2, 10), (3, 10),
                (3, 11), (3, 12), (3, 13), (3, 14),
                (2, 14), (1, 14), (0, 14),
            ],
            False,
        ),
        # 4. Central-South Grand Closed Loop crossing all 3 central/south bridges ((6,7), (10,9), (11,8))
        (
            [
                (6, 3), (6, 4), (6, 5), (6, 6), (6, 7), (6, 8), (6, 9), (6, 10),
                (7, 10), (8, 10), (9, 10), (9, 9), (10, 9), (11, 9),
                (11, 8), (11, 7), (11, 6), (11, 5), (11, 4), (11, 3),
                (10, 3), (9, 3), (8, 3), (7, 3),
            ],
            True,
        ),
        # 5. Central Civic Spine E-W Boulevard via Bridge (6, 7)
        ([(6, c) for c in range(15)], False),
        # 6. South District E-W Artery via Bridge (11, 8)
        ([(11, c) for c in range(15)], False),
        # 7. Central West Ring (ping-pong loop segment)
        (
            [(6, 0), (6, 1), (6, 2), (6, 3), (7, 3), (8, 3), (9, 3), (9, 2), (9, 1), (9, 0)],
            False,
        ),
    ]

    valid: list[tuple[list[tuple[int, int]], bool]] = []
    for pts, closed in candidate_specs:
        checked = _validate_route(grid, pts, closed)
        if checked:
            valid.append((checked, closed))
        elif not closed:
            # Find longest contiguous valid slice if layout stops were altered
            best_seg: list[tuple[int, int]] = []
            cur_seg: list[tuple[int, int]] = []
            for p in pts:
                if is_drivable_tile(grid, p[0], p[1]) and (
                    not cur_seg or abs(p[0] - cur_seg[-1][0]) + abs(p[1] - cur_seg[-1][1]) == 1
                ):
                    cur_seg.append(p)
                else:
                    if len(cur_seg) > len(best_seg):
                        best_seg = cur_seg
                    cur_seg = [p] if is_drivable_tile(grid, p[0], p[1]) else []
            if len(cur_seg) > len(best_seg):
                best_seg = cur_seg
            if len(best_seg) >= 2:
                valid.append((best_seg, False))
    return valid


class VehicleSpriteAtlas:
    """Renders & caches lightweight 2.5D isometric sprites for cars, buses, and vans."""

    CANON_W = 56
    CANON_H = 44
    AX = 28.0
    AY = 29.0

    # Vehicle color palettes
    CAR_COLORS = [
        (220, 68, 68),    # Crimson sedan
        (56, 162, 232),   # Sky-blue hatchback
        (234, 179, 8),    # Yellow taxi cab
        (226, 232, 240),  # Silver saloon
        (20, 184, 166),   # Teal compact
    ]
    BUS_COLORS = [
        (234, 142, 42),   # Navapur saffron transit bus
        (37, 132, 212),   # City express coach
    ]
    DELIVERY_COLORS = [
        (241, 245, 249),  # White parcel van
        (99, 102, 241),   # Indigo courier truck
    ]

    def __init__(self) -> None:
        self._canon: dict[tuple, pygame.Surface] = {}
        self._scaled_tw: Optional[int] = None
        self._scaled: dict[tuple, pygame.Surface] = {}

    def get_sprite(
        self,
        kind: str,
        color_idx: int,
        heading: tuple[int, int],
        headlights: bool,
        target_tw: int,
    ) -> pygame.Surface:
        if self._scaled_tw != target_tw:
            self._scaled_tw = target_tw
            self._scaled.clear()

        h_idx = HEADINGS.index(heading) if heading in HEADINGS else 0
        key = (kind, color_idx, h_idx, bool(headlights))
        cached = self._scaled.get(key)
        if cached is not None:
            return cached

        canon = self._canon.get(key)
        if canon is None:
            canon = self._build_canonical(kind, color_idx, heading, headlights)
            self._canon[key] = canon

        # Scale linearly with isometric tile width (canonical tile width = 128)
        scale = max(0.22, target_tw / float(CANON_TILE_W))
        sw = max(10, int(round(self.CANON_W * scale)))
        sh = max(8, int(round(self.CANON_H * scale)))
        surf = pygame.transform.smoothscale(canon, (sw, sh))
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        self._scaled[key] = surf
        return surf

    @staticmethod
    def anchor_offset(target_tw: int) -> tuple[float, float]:
        scale = max(0.22, target_tw / float(CANON_TILE_W))
        return (VehicleSpriteAtlas.AX * scale, VehicleSpriteAtlas.AY * scale)

    def _vpt(self, du: float, dv: float, dz: float = 0.0) -> tuple[float, float]:
        # du, dv are offsets around tile-center (0, 0) using canonical half-tile axes
        return iso_pt(
            du,
            dv,
            dz,
            ax=self.AX,
            ay=self.AY,
            hw=CANON_HW,
            hh=CANON_HH,
        )

    def _draw_box(
        self,
        surf: pygame.Surface,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        z0: float,
        z1: float,
        top_col: tuple[int, int, int],
    ) -> None:
        left_c = _tint(top_col, 0.86, (4, 2, -2))
        right_c = _tint(top_col, 0.64, (-4, 0, 10))
        pygame.draw.polygon(
            surf,
            left_c,
            [self._vpt(u1, v0, z1), self._vpt(u1, v1, z1), self._vpt(u1, v1, z0), self._vpt(u1, v0, z0)],
        )
        pygame.draw.polygon(
            surf,
            right_c,
            [self._vpt(u0, v1, z1), self._vpt(u1, v1, z1), self._vpt(u1, v1, z0), self._vpt(u0, v1, z0)],
        )
        pygame.draw.polygon(
            surf,
            top_col,
            [self._vpt(u0, v0, z1), self._vpt(u0, v1, z1), self._vpt(u1, v1, z1), self._vpt(u1, v0, z1)],
        )

    def _build_canonical(
        self,
        kind: str,
        color_idx: int,
        heading: tuple[int, int],
        headlights: bool,
    ) -> pygame.Surface:
        surf = pygame.Surface((self.CANON_W, self.CANON_H), pygame.SRCALPHA)
        dr, dc = heading
        along_col = abs(dc) > 0  # traveling along v axis (East/West) vs u axis (South/North)

        if kind == "bus":
            body_col = self.BUS_COLORS[color_idx % len(self.BUS_COLORS)]
            half_len, half_wid, h_body, h_cab = 0.145, 0.052, 8.5, 1.5
        elif kind == "delivery":
            body_col = self.DELIVERY_COLORS[color_idx % len(self.DELIVERY_COLORS)]
            half_len, half_wid, h_body, h_cab = 0.118, 0.048, 7.2, 1.2
        else:
            body_col = self.CAR_COLORS[color_idx % len(self.CAR_COLORS)]
            half_len, half_wid, h_body, h_cab = 0.088, 0.042, 4.2, 2.8

        if along_col:
            u0, u1 = -half_wid, half_wid
            v0, v1 = -half_len, half_len
        else:
            u0, u1 = -half_len, half_len
            v0, v1 = -half_wid, half_wid

        # Drop shadow on asphalt beneath tires
        sh_pts = [
            self._vpt(u0 + 0.015, v0 + 0.02, 0.0),
            self._vpt(u0 + 0.015, v1 + 0.02, 0.0),
            self._vpt(u1 + 0.015, v1 + 0.02, 0.0),
            self._vpt(u1 + 0.015, v0 + 0.02, 0.0),
        ]
        pygame.draw.polygon(surf, (10, 14, 24, 92), sh_pts)

        # Headlight warm cone glow ahead during storm/rainy weather
        if headlights:
            fu = dr * (half_len + 0.01)
            fv = dc * (half_len + 0.01)
            cu = dr * (half_len + 0.14)
            cv = dc * (half_len + 0.14)
            spread = 0.055
            if along_col:
                cone = [self._vpt(0.0, fv, 1.5), self._vpt(-spread, cv, 0.5), self._vpt(spread, cv, 0.5)]
            else:
                cone = [self._vpt(fu, 0.0, 1.5), self._vpt(cu, -spread, 0.5), self._vpt(cu, spread, 0.5)]
            pygame.draw.polygon(surf, (254, 240, 138, 120), cone)

        # Lower chassis / bus body
        self._draw_box(surf, u0, v0, u1, v1, 1.2, 1.2 + h_body, body_col)

        # Glass cabin / cargo detail
        if kind == "car":
            cu0, cu1 = (u0 * 0.72, u1 * 0.72) if along_col else (u0 * 0.52, u1 * 0.52)
            cv0, cv1 = (v0 * 0.52, v1 * 0.52) if along_col else (v0 * 0.72, v1 * 0.72)
            self._draw_box(surf, cu0, cv0, cu1, cv1, 1.2 + h_body, 1.2 + h_body + h_cab, (206, 228, 244))
        elif kind == "delivery":
            # Distinct cab vs cargo roof stripe
            if along_col:
                c0, c1 = (v1 * 0.35, v1) if dc > 0 else (v0, v0 * 0.35)
                self._draw_box(surf, u0 * 0.88, c0, u1 * 0.88, c1, 1.2 + h_body, 1.2 + h_body + 1.4, (74, 96, 122))
            else:
                c0, c1 = (u1 * 0.35, u1) if dr > 0 else (u0, u0 * 0.35)
                self._draw_box(surf, c0, v0 * 0.88, c1, v1 * 0.88, 1.2 + h_body, 1.2 + h_body + 1.4, (74, 96, 122))
        else:
            # Bus roof AC pods + side passenger window strip
            self._draw_box(surf, u0 * 0.55, v0 * 0.55, u1 * 0.55, v1 * 0.55, 1.2 + h_body, 1.2 + h_body + 1.6, (226, 232, 240))
            win_c = (156, 214, 246)
            pygame.draw.line(surf, win_c, self._vpt(u1 + 0.002, v0 * 0.78, 5.5), self._vpt(u1 + 0.002, v1 * 0.78, 5.5), 2)
            pygame.draw.line(surf, (92, 152, 198), self._vpt(u0 * 0.78, v1 + 0.002, 5.5), self._vpt(u1 * 0.78, v1 + 0.002, 5.5), 2)

        return surf


@dataclass
class Vehicle:
    """Single animated vehicle following a deterministic road corridor."""

    route_idx: int
    route: list[tuple[int, int]]
    closed: bool
    seg_idx: int
    seg_t: float
    direction: int        # +1 forward, -1 reverse (for open ping-pong corridors)
    base_speed: float     # tiles per second
    kind: str             # "car" | "bus" | "delivery"
    color_idx: int
    current_speed: float = 0.0
    stopped_for_flood: bool = False
    slowed_for_flood: bool = False

    def current_heading(self) -> tuple[int, int]:
        n = len(self.route)
        r0, c0 = self.route[self.seg_idx]
        nxt_idx = (self.seg_idx + self.direction) % n if self.closed else max(0, min(n - 1, self.seg_idx + self.direction))
        r1, c1 = self.route[nxt_idx]
        dr = max(-1, min(1, r1 - r0))
        dc = max(-1, min(1, c1 - c0))
        if dr == 0 and dc == 0:
            return (0, 1)
        return (dr, dc)

    def current_grid_pos(self) -> tuple[float, float]:
        n = len(self.route)
        r0, c0 = self.route[self.seg_idx]
        nxt_idx = (self.seg_idx + self.direction) % n if self.closed else max(0, min(n - 1, self.seg_idx + self.direction))
        r1, c1 = self.route[nxt_idx]
        r_f = r0 + (r1 - r0) * self.seg_t
        c_f = c0 + (c1 - c0) * self.seg_t
        return (r_f, c_f)

    def current_tile(self) -> tuple[int, int]:
        rf, cf = self.current_grid_pos()
        return (int(round(rf)), int(round(cf)))

    def next_tile(self) -> tuple[int, int]:
        n = len(self.route)
        nxt_idx = (self.seg_idx + self.direction) % n if self.closed else max(0, min(n - 1, self.seg_idx + self.direction))
        return self.route[nxt_idx]


class CityTrafficManager:
    """Manages deterministic 2.5D city vehicles with rate-independent flood awareness."""

    def __init__(self, city_state: Optional[CityState] = None) -> None:
        self.routes: list[tuple[list[tuple[int, int]], bool]] = []
        self.vehicles: list[Vehicle] = []
        self.paused: bool = False
        self.sprite_atlas = VehicleSpriteAtlas()
        self._grid_sig: Optional[tuple] = None
        if city_state is not None:
            self.sync_city(city_state)

    def _compute_road_sig(self, city_state: CityState) -> tuple:
        return tuple(
            (t.tile_type, t.has_retention_pond)
            for row in city_state.grid
            for t in row
        )

    def sync_city(self, city_state: CityState) -> None:
        """Rebuild deterministic routes cleanly if underlying road topology changed."""
        sig = self._compute_road_sig(city_state)
        if self._grid_sig == sig and self.vehicles:
            return
        self._grid_sig = sig
        self.routes = extract_deterministic_routes(city_state.grid)
        self.vehicles.clear()
        if not self.routes:
            return

        # Deterministic curated fleet capped <= MAX_ACTIVE_VEHICLES (12 vehicles)
        fleet_blueprint = [
            (0, 0, +1, 1.35, "car", 0),
            (0, 6, +1, 1.10, "bus", 0),
            (1, 2, +1, 1.50, "car", 1),
            (1, 11, -1, 1.25, "delivery", 0),
            (2, 3, +1, 1.30, "car", 2),
            (3, 1, +1, 1.45, "bus", 1),
            (3, 9, +1, 1.55, "car", 3),
            (3, 17, +1, 1.20, "delivery", 1),
            (4, 3, +1, 1.50, "car", 4),
            (5, 2, +1, 1.40, "car", 0),
            (5, 11, -1, 1.15, "bus", 0),
            (6, 4, +1, 1.30, "delivery", 0),
        ]
        for r_idx, seg, direction, speed, kind, col_i in fleet_blueprint[:MAX_ACTIVE_VEHICLES]:
            if r_idx >= len(self.routes):
                continue
            pts, closed = self.routes[r_idx]
            if len(pts) < 2:
                continue
            s_i = seg % len(pts)
            if not closed and ((s_i == len(pts) - 1 and direction > 0) or (s_i == 0 and direction < 0)):
                direction = 1 if s_i < len(pts) - 1 else -1
            self.vehicles.append(
                Vehicle(
                    route_idx=r_idx,
                    route=pts,
                    closed=closed,
                    seg_idx=s_i,
                    seg_t=0.15,
                    direction=direction,
                    base_speed=speed,
                    kind=kind,
                    color_idx=col_i,
                    current_speed=speed,
                )
            )

    def update(
        self,
        dt: float,
        city_state: CityState,
        water_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """Advance vehicles along routes using delta-time and read-only flood depth."""
        self.sync_city(city_state)
        if self.paused or dt <= 0.0:
            return

        # Clamp huge frame spikes while preserving pure dt proportionality on normal steps
        step_dt = min(float(dt), 0.15)
        n = city_state.grid_size
        w_arr: Optional[np.ndarray] = None
        if water_matrix is not None:
            cand = np.asarray(water_matrix, dtype=np.float32)
            if cand.shape == (n, n):
                w_arr = cand

        for v in self.vehicles:
            cur_r, cur_c = v.current_tile()
            nxt_r, nxt_c = v.next_tile()

            max_depth = 0.0
            if w_arr is not None:
                d_cur = float(w_arr[max(0, min(n - 1, cur_r)), max(0, min(n - 1, cur_c))])
                d_nxt = float(w_arr[max(0, min(n - 1, nxt_r)), max(0, min(n - 1, nxt_c))])
                # Raised roads elevate the carriageway cleanly; still respect reported matrix depth
                max_depth = max(d_cur, d_nxt)

            if max_depth >= TRAFFIC_STOP_DEPTH_M:
                v.stopped_for_flood = True
                v.slowed_for_flood = False
                v.current_speed = 0.0
                continue

            v.stopped_for_flood = False
            if max_depth >= TRAFFIC_SLOW_DEPTH_M:
                v.slowed_for_flood = True
                v.current_speed = v.base_speed * 0.42
            else:
                v.slowed_for_flood = False
                v.current_speed = v.base_speed

            dist = v.current_speed * step_dt
            v.seg_t += dist
            route_len = len(v.route)
            while v.seg_t >= 1.0:
                v.seg_t -= 1.0
                if v.closed:
                    v.seg_idx = (v.seg_idx + v.direction) % route_len
                else:
                    nxt = v.seg_idx + v.direction
                    if nxt >= route_len - 1:
                        v.seg_idx = route_len - 1
                        v.direction = -1
                    elif nxt <= 0:
                        v.seg_idx = 0
                        v.direction = 1
                    else:
                        v.seg_idx = nxt

    def vehicles_by_tile(self) -> dict[tuple[int, int], list[Vehicle]]:
        """Group active vehicles by their Painter-order ground tile."""
        buckets: dict[tuple[int, int], list[Vehicle]] = {}
        for v in self.vehicles:
            rf, cf = v.current_grid_pos()
            key = (int(math.floor(rf + 0.5)), int(math.floor(cf + 0.5)))
            buckets.setdefault(key, []).append(v)
        return buckets
