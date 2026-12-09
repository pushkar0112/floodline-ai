"""Procedural 3D city built from the simulation grid.

The simulation keeps its 15 x 15 tiles.  The renderer never draws squares:
terrain is one continuous height field, roads are ribbons with footpaths and
lane markings, buildings sit on graded pads with varied footprints, and parks,
trees, street lights and drains fill the leftover space.
"""

from __future__ import annotations

import math
import random

import numpy as np
from panda3d.core import NodePath

from game import settings

from .geo import SIZE, TILE, SPAN, TerrainField, tile_center
from .mesh import MeshBuilder, texture

# --------------------------------------------------------------------------- #
COL_ASPHALT = (0.50, 0.51, 0.54)
COL_ASPHALT_WET = (0.30, 0.32, 0.35)
COL_MARK = (0.94, 0.94, 0.88)
COL_MARK_YELLOW = (0.95, 0.80, 0.35)
COL_FOOTPATH = (0.86, 0.85, 0.82)
COL_CURB = (0.72, 0.72, 0.70)
COL_CONCRETE = (0.80, 0.81, 0.83)
COL_PLINTH = (0.58, 0.58, 0.58)
COL_ROOF_FLAT = (0.62, 0.64, 0.66)
COL_TRUNK = (0.42, 0.33, 0.24)
COL_METAL = (0.42, 0.45, 0.48)
COL_GRATE = (0.30, 0.33, 0.35)
COL_STEEL = (0.66, 0.72, 0.76)
COL_STONE = (0.55, 0.55, 0.53)
COL_SOIL = (0.52, 0.44, 0.34)

WALL_COLORS = [
    (0.93, 0.89, 0.81), (0.88, 0.82, 0.71), (0.80, 0.72, 0.60),
    (0.95, 0.92, 0.86), (0.84, 0.74, 0.63), (0.72, 0.68, 0.63),
    (0.90, 0.83, 0.72), (0.78, 0.75, 0.70),
]
ROOF_COLORS = [
    (0.66, 0.28, 0.22), (0.55, 0.24, 0.20), (0.72, 0.36, 0.26),
    (0.42, 0.30, 0.28), (0.50, 0.34, 0.30),
]
TREE_GREENS = [
    (0.24, 0.44, 0.24), (0.28, 0.50, 0.27), (0.20, 0.38, 0.22),
    (0.33, 0.52, 0.30), (0.26, 0.47, 0.32),
]
GLASS_TINTS = [
    (0.60, 0.74, 0.84), (0.52, 0.66, 0.78), (0.70, 0.80, 0.86),
    (0.44, 0.60, 0.72), (0.66, 0.78, 0.88),
]
LIT_WINDOW = (1.0, 0.86, 0.60)

TILE_COLORS = {
    settings.TILE_ROAD: (0.40, 0.41, 0.43),
    settings.TILE_HOUSE: (0.60, 0.57, 0.50),
    settings.TILE_COMMERCIAL: (0.58, 0.58, 0.58),
    settings.TILE_PARK: (0.32, 0.50, 0.28),
    settings.TILE_EMPTY: (0.50, 0.44, 0.35),
    settings.TILE_LAKE: (0.30, 0.36, 0.33),
    settings.TILE_DRAIN: (0.60, 0.60, 0.58),
}


SUN_AZIMUTH_DEG = 34.0
SUN_ELEVATION_DEG = 54.0


def _convex_hull(points):
    """Monotone-chain hull for a handful of 2-D points."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


class CityScene:
    """Owns every visible part of the city except water and rain."""

    def __init__(self, parent: NodePath, city, terrain: TerrainField,
                 wet: bool = False) -> None:
        self.parent = parent
        self.city = city
        self.terrain = terrain
        self.wet = wet
        self.root: NodePath | None = None
        self.b_shadow: MeshBuilder | None = None
        self.build()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _tile(self, x: int, y: int):
        if 0 <= x < SIZE and 0 <= y < SIZE:
            return self.city.tiles[y][x]
        return None

    def _is(self, x: int, y: int, kind: str) -> bool:
        tile = self._tile(x, y)
        return tile is not None and tile.tile_type == kind

    def _p(self, fx: float, fy: float, lift: float = 0.0) -> tuple[float, float, float]:
        wx, wy = tile_center(fx, fy)
        return (wx, wy, self.terrain.height_grid(fx, fy) + lift)

    def _pad(self, x: int, y: int) -> float:
        corners = [
            self.terrain.height_grid(x + dx, y + dy)
            for dx, dy in ((-0.48, -0.48), (0.48, -0.48), (0.48, 0.48), (-0.48, 0.48))
        ]
        return max(corners)

    # ------------------------------------------------------------------ #
    def build(self) -> None:
        if self.root is not None:
            self.root.removeNode()
        self.root = self.parent.attachNewNode("city")

        b_ground = MeshBuilder()
        b_asphalt = MeshBuilder()
        b_pave = MeshBuilder()
        b_mark = MeshBuilder()
        b_wall = MeshBuilder()
        b_concrete = MeshBuilder()
        b_roof_flat = MeshBuilder()
        b_roof_tile = MeshBuilder()
        b_glass = MeshBuilder()
        b_foliage = MeshBuilder()
        b_bark = MeshBuilder()
        b_metal = MeshBuilder()
        b_steel = MeshBuilder()
        b_soil = MeshBuilder()
        b_shadow = MeshBuilder()
        self.b_shadow = b_shadow

        self._build_terrain(b_ground)
        self._build_base_slab(b_concrete)

        for y in range(SIZE):
            for x in range(SIZE):
                tile = self.city.tiles[y][x]
                rng = random.Random((self.city.seed * 7919 + y * 137 + x * 31) & 0x7FFFFFFF)
                if tile.tile_type == settings.TILE_ROAD:
                    self._build_road(x, y, b_asphalt, b_pave, b_mark, b_steel)
                elif tile.tile_type == settings.TILE_LAKE:
                    self._build_shore(x, y, b_soil, b_foliage, rng)
                elif tile.tile_type == settings.TILE_PARK:
                    self._build_park(x, y, b_foliage, b_bark, b_pave, rng)
                elif tile.tile_type == settings.TILE_DRAIN:
                    self._build_drain(x, y, b_concrete, b_metal, b_steel)
                elif tile.tile_type == settings.TILE_COMMERCIAL:
                    self._build_commercial(x, y, rng, b_wall, b_concrete, b_roof_flat,
                                           b_glass, b_metal, b_pave, b_foliage, b_bark)
                elif tile.tile_type == settings.TILE_HOUSE:
                    self._build_residential(x, y, rng, b_wall, b_concrete, b_roof_flat,
                                            b_roof_tile, b_glass, b_metal, b_pave,
                                            b_foliage, b_bark)
                else:
                    self._build_empty(x, y, rng, b_soil, b_concrete, b_metal, b_foliage, b_bark)

                self._build_street_furniture(x, y, rng, b_metal, b_steel, b_foliage, b_bark)
                self._build_intervention_marker(x, y, b_steel, b_glass, b_concrete)

        specs = [
            ("ground", b_ground, "ground"),
            ("asphalt", b_asphalt, "asphalt"),
            ("pavement", b_pave, "pavement"),
            ("markings", b_mark, None),
            ("walls", b_wall, "plaster"),
            ("concrete", b_concrete, "concrete"),
            ("roof_flat", b_roof_flat, "roof_metal"),
            ("roof_tile", b_roof_tile, "roof_tile"),
            ("glass", b_glass, "glass"),
            ("foliage", b_foliage, "grass"),
            ("bark", b_bark, "soil"),
            ("metal", b_metal, None),
            ("steel", b_steel, None),
            ("soil", b_soil, "soil"),
        ]
        for name, builder, tex in specs:
            if builder.is_empty():
                continue
            node = builder.finish(name, texture(tex) if tex else None)
            node.reparentTo(self.root)
            if tex is None and name == "markings":
                node.setLightOff()
        if not b_shadow.is_empty():
            from panda3d.core import TransparencyAttrib

            shadow = b_shadow.finish("sun-shadows")
            shadow.reparentTo(self.root)
            shadow.setLightOff()
            shadow.setTransparency(TransparencyAttrib.MAlpha)
            shadow.setBin("transparent", 5)
            shadow.setDepthWrite(False)
        self.b_shadow = None

    # ------------------------------------------------------------------ #
    def _shadow_rect(self, x0, x1, y0, y1, height: float) -> None:
        """Project a footprint rectangle along the sun direction onto the ground."""
        if self.b_shadow is None or height <= 0.05:
            return
        run = height / math.tan(math.radians(SUN_ELEVATION_DEG))
        az = math.radians(SUN_AZIMUTH_DEG)
        dx = -math.sin(az) * run
        dy = -math.cos(az) * run
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        pts = corners + [(x + dx, y + dy) for x, y in corners]
        hull = _convex_hull(pts)
        if len(hull) < 3:
            return
        colour = (0.02, 0.03, 0.05, 0.30)

        def ground(wx, wy):
            return (wx, wy, self.terrain.height_world(wx, wy) + 0.05)

        base = ground(hull[0][0], hull[0][1])
        for i in range(1, len(hull) - 1):
            b = ground(hull[i][0], hull[i][1])
            c = ground(hull[i + 1][0], hull[i + 1][1])
            self.b_shadow.tri(base, b, c, colour)

    # ------------------------------------------------------------------ #
    def _build_terrain(self, b: MeshBuilder) -> None:
        step = 0.25
        count = int(round(SIZE / step))
        colors = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
        for y in range(SIZE):
            for x in range(SIZE):
                tile = self.city.tiles[y][x]
                base = TILE_COLORS.get(tile.tile_type, (0.5, 0.5, 0.5))
                jitter = (((x * 37 + y * 71) % 11) - 5) * 0.006
                colors[y, x] = [c + jitter for c in base]

        heights = {}
        for gy in range(count + 1):
            for gx in range(count + 1):
                fx = -0.5 + gx * step
                fy = -0.5 + gy * step
                heights[(gx, gy)] = self._p(fx, fy)

        def color_at(fx: float, fy: float):
            gx = min(SIZE - 1.001, max(0.0, fx + 0.5))
            gy = min(SIZE - 1.001, max(0.0, fy + 0.5))
            x0, y0 = int(gx), int(gy)
            tx, ty = gx - x0, gy - y0
            x1, y1 = min(x0 + 1, SIZE - 1), min(y0 + 1, SIZE - 1)
            top = colors[y0, x0] * (1 - tx) + colors[y0, x1] * tx
            bottom = colors[y1, x0] * (1 - tx) + colors[y1, x1] * tx
            c = top * (1 - ty) + bottom * ty
            return (float(c[0]), float(c[1]), float(c[2]), 1.0)

        for gy in range(count):
            for gx in range(count):
                p00 = heights[(gx, gy)]
                p10 = heights[(gx + 1, gy)]
                p11 = heights[(gx + 1, gy + 1)]
                p01 = heights[(gx, gy + 1)]
                fx0 = -0.5 + gx * step
                fy0 = -0.5 + gy * step
                c00 = color_at(fx0, fy0)
                c10 = color_at(fx0 + step, fy0)
                c11 = color_at(fx0 + step, fy0 + step)
                c01 = color_at(fx0, fy0 + step)
                b.quad(p00, p10, p11, p01, [c00, c10, c11, c01],
                       ((p00[0], p00[1]), (p10[0], p10[1]),
                        (p11[0], p11[1]), (p01[0], p01[1])),
                       normal=(0, 0, 1))

    def _build_base_slab(self, b: MeshBuilder) -> None:
        """Diorama plinth under the city so the edge looks deliberate."""
        half = SPAN * 0.5
        z = -1.9
        b.box_bounds(-half - 1.4, half + 1.4, -half - 1.4, half + 1.4, z, z + 1.55,
                     (0.20, 0.22, 0.25), uv_scale=0.12, faces="nswe")
        b.quad((-half - 1.4, -half - 1.4, z + 1.55), (half + 1.4, -half - 1.4, z + 1.55),
               (half + 1.4, half + 1.4, z + 1.55), (-half - 1.4, half + 1.4, z + 1.55),
               (0.30, 0.32, 0.34), normal=(0, 0, 1))

    # ------------------------------------------------------------------ #
    def _build_road(self, x, y, b_asphalt, b_pave, b_mark, b_steel) -> None:
        tile = self.city.tiles[y][x]
        lift = 0.075 if tile.intervention == settings.INTERVENTION_RAISE_ROAD else 0.02
        nx0, ny0 = x - 0.5, y - 0.5
        nx1, ny1 = x + 0.5, y + 0.5
        p00 = self._p(nx0, ny0, lift)
        p10 = self._p(nx1, ny0, lift)
        p11 = self._p(nx1, ny1, lift)
        p01 = self._p(nx0, ny1, lift)
        wet = (0.55, 0.57, 0.62) if not self.wet else COL_ASPHALT_WET
        b_asphalt.quad(p00, p10, p11, p01, (wet[0], wet[1], wet[2], 1.0),
                       ((p00[0] * 0.25, p00[1] * 0.25), (p10[0] * 0.25, p10[1] * 0.25),
                        (p11[0] * 0.25, p11[1] * 0.25), (p01[0] * 0.25, p01[1] * 0.25)),
                       normal=(0, 0, 1))

        foot = 0.28
        pave_col = (COL_FOOTPATH[0], COL_FOOTPATH[1], COL_FOOTPATH[2], 1.0)
        curb_col = (COL_CURB[0], COL_CURB[1], COL_CURB[2], 1.0)

        def strip(gx0, gx1, gy0, gy1, lift_z, color):
            a = self._p(gx0, gy0, lift_z)
            b = self._p(gx1, gy0, lift_z)
            c = self._p(gx1, gy1, lift_z)
            d = self._p(gx0, gy1, lift_z)
            b_pave.quad(a, b, c, d, color,
                        ((a[0] * 0.55, a[1] * 0.55), (b[0] * 0.55, b[1] * 0.55),
                         (c[0] * 0.55, c[1] * 0.55), (d[0] * 0.55, d[1] * 0.55)),
                        normal=(0, 0, 1))

        if not self._is(x, y - 1, settings.TILE_ROAD):
            strip(nx0, nx1, ny0, ny0 + foot, 0.14, pave_col)
            strip(nx0, nx1, ny0, ny0 + 0.05, 0.19, curb_col)
        if not self._is(x, y + 1, settings.TILE_ROAD):
            strip(nx0, nx1, ny1 - foot, ny1, 0.14, pave_col)
            strip(nx0, nx1, ny1 - 0.05, ny1, 0.19, curb_col)
        if not self._is(x - 1, y, settings.TILE_ROAD):
            strip(nx0, nx0 + foot, ny0, ny1, 0.14, pave_col)
            strip(nx0, nx0 + 0.05, ny0, ny1, 0.19, curb_col)
        if not self._is(x + 1, y, settings.TILE_ROAD):
            strip(nx1 - foot, nx1, ny0, ny1, 0.14, pave_col)
            strip(nx1 - 0.05, nx1, ny0, ny1, 0.19, curb_col)

        h_conn = self._is(x - 1, y, settings.TILE_ROAD) or self._is(x + 1, y, settings.TILE_ROAD)
        v_conn = self._is(x, y - 1, settings.TILE_ROAD) or self._is(x, y + 1, settings.TILE_ROAD)

        def stripe(cx0, cy0, cx1, cy1, width, color):
            ax0, ay0 = cx0 * TILE - SPAN / 2, cy0 * TILE - SPAN / 2
            ax1, ay1 = cx1 * TILE - SPAN / 2, cy1 * TILE - SPAN / 2
            if abs(ax1 - ax0) > abs(ay1 - ay0):
                oy = width * 0.5
                quad = [(ax0, ay0 - oy), (ax1, ay1 - oy), (ax1, ay1 + oy), (ax0, ay0 + oy)]
            else:
                ox = width * 0.5
                quad = [(ax0 - ox, ay0), (ax1 - ox, ay1), (ax1 + ox, ay1), (ax0 + ox, ay0)]
            pts = []
            for wx, wy in quad:
                fx = (wx + SPAN / 2) / TILE - 0.5
                fy = (wy + SPAN / 2) / TILE - 0.5
                pts.append(self._p(fx, fy, lift + 0.012))
            b_mark.quad(pts[0], pts[1], pts[2], pts[3], color, normal=(0, 0, 1))

        if h_conn and not v_conn:
            stripe(x - 0.22, y, x + 0.22, y, 0.07, (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))
        elif v_conn and not h_conn:
            stripe(x, y - 0.22, x, y + 0.22, 0.07, (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))
        elif h_conn and v_conn:
            for i in range(4):
                off = -0.15 + i * 0.10
                stripe(x + off, y - 0.46, x + off, y - 0.30, 0.045,
                       (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))
                stripe(x + off, y + 0.30, x + off, y + 0.46, 0.045,
                       (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))
                stripe(x - 0.46, y + off, x - 0.30, y + off, 0.045,
                       (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))
                stripe(x + 0.30, y + off, x + 0.46, y + off, 0.045,
                       (COL_MARK[0], COL_MARK[1], COL_MARK[2], 1))

        if tile.intervention == settings.INTERVENTION_RAISE_ROAD:
            # New elevated deck with a visible edge kerb.
            z = self._pad(x, y) + 0.075
            for sx0, sx1, sy0, sy1 in (
                (x - 0.5, x + 0.5, y - 0.5, y - 0.44),
                (x - 0.5, x + 0.5, y + 0.44, y + 0.5),
            ):
                a = self._p(sx0, sy0, 0.26)
                b = self._p(sx1, sy0, 0.26)
                c = self._p(sx1, sy1, 0.26)
                d = self._p(sx0, sy1, 0.26)
                b_steel.quad(a, b, c, d, (0.95, 0.78, 0.35, 1.0), normal=(0, 0, 1))
            _ = z

    # ------------------------------------------------------------------ #
    def _build_park(self, x, y, b_foliage, b_bark, b_pave, rng) -> None:
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        # winding park path
        if rng.random() < 0.6:
            a = self._p(x - 0.45, y - 0.35, 0.05)
            b = self._p(x + 0.45, y + 0.30, 0.05)
            width = 0.16
            b_pave.quad((a[0], a[1] - width, a[2]), (b[0], b[1] - width, b[2]),
                        (b[0], b[1] + width, b[2]), (a[0], a[1] + width, a[2]),
                        (0.80, 0.76, 0.68, 1.0), normal=(0, 0, 1))
        for _ in range(rng.randint(2, 4)):
            px = cx + rng.uniform(-0.72, 0.72)
            py = cy + rng.uniform(-0.72, 0.72)
            self._tree(px, py, pad, rng, b_foliage, b_bark, scale=rng.uniform(0.85, 1.35))
        if rng.random() < 0.4:
            # bench
            b_foliage.box_bounds(cx - 0.22, cx + 0.22, cy - 0.08, cy + 0.08,
                                 pad + 0.10, pad + 0.16, (0.40, 0.30, 0.22, 1.0))
            b_foliage.box_bounds(cx - 0.22, cx + 0.22, cy + 0.06, cy + 0.10,
                                 pad + 0.16, pad + 0.26, (0.40, 0.30, 0.22, 1.0))

    def _tree(self, wx, wy, base_z, rng, b_foliage, b_bark, scale: float = 1.0) -> None:
        height = 0.42 * scale
        b_bark.cylinder(wx, wy, base_z, base_z + height, 0.045 * scale,
                        (COL_TRUNK[0], COL_TRUNK[1], COL_TRUNK[2], 1.0), segments=7)
        green = rng.choice(TREE_GREENS)
        for i in range(2):
            r = rng.uniform(0.26, 0.36) * scale
            h = base_z + height + i * 0.20 * scale
            b_foliage.sphere(wx + rng.uniform(-0.05, 0.05), wy + rng.uniform(-0.05, 0.05),
                             h, r, (green[0], green[1], green[2], 1.0),
                             rings=5, segments=8, squash=0.95)

    # ------------------------------------------------------------------ #
    def _build_shore(self, x, y, b_soil, b_foliage, rng) -> None:
        cx, cy = tile_center(x, y)
        pad = self._pad(x, y)
        if rng.random() < 0.55:
            for _ in range(2):
                b_soil.sphere(cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.7, 0.7),
                              pad - 0.05, rng.uniform(0.10, 0.19),
                              (COL_STONE[0], COL_STONE[1], COL_STONE[2], 1.0),
                              rings=3, segments=6, squash=0.7)
        if rng.random() < 0.4:
            self._tree(cx + rng.uniform(-0.6, 0.6), cy + rng.uniform(-0.6, 0.6),
                       pad, rng, b_foliage, b_soil, scale=0.8)

    # ------------------------------------------------------------------ #
    def _build_drain(self, x, y, b_concrete, b_metal, b_steel) -> None:
        tile = self.city.tiles[y][x]
        cx, cy = tile_center(x, y)
        pad = self._pad(x, y)
        cleaned = tile.intervention == settings.INTERVENTION_CLEAN_DRAIN
        b_concrete.box_bounds(cx - 0.62, cx + 0.62, cy - 0.52, cy + 0.52,
                              pad + 0.02, pad + 0.12, (0.70, 0.70, 0.68, 1.0), uv_scale=0.5)
        grate_col = COL_STEEL if cleaned else COL_GRATE
        b_metal.box_bounds(cx - 0.42, cx + 0.42, cy - 0.28, cy + 0.28,
                           pad + 0.12, pad + 0.16,
                           (grate_col[0], grate_col[1], grate_col[2], 1.0))
        for i in range(5):
            gx = cx - 0.36 + i * 0.18
            b_steel.box_bounds(gx - 0.025, gx + 0.025, cy - 0.26, cy + 0.26,
                               pad + 0.16, pad + 0.19,
                               (0.72, 0.77, 0.80, 1.0))
        # culvert mouth toward the road side
        b_concrete.box_bounds(cx - 0.18, cx + 0.18, cy + 0.52, cy + 0.52 + 0.34,
                              pad + 0.02, pad + 0.42, (0.56, 0.56, 0.55, 1.0))

    # ------------------------------------------------------------------ #
    def _windows(self, b_glass, rng, face: str, x0, x1, y0, y1, z, cols: int,
                 rows: int, win_h: float, win_w: float, lit_chance: float,
                 tint, inset: float = 0.012) -> None:
        for row in range(rows):
            if rows == 1:
                zz = z + 0.30
            else:
                zz = z + 0.28 + row * (win_h + 0.16)
            for col in range(cols):
                if cols == 1:
                    centre = (x0 + x1) * 0.5
                else:
                    span = (x1 - x0) - 0.30
                    centre = x0 + 0.15 + span * (col + 0.5) / cols
                colour = LIT_WINDOW if rng.random() < lit_chance else tint
                c = (colour[0], colour[1], colour[2], 1.0)
                if face in ("s", "n"):
                    yy = y0 - inset if face == "s" else y1 + inset
                    b_glass.quad((centre - win_w / 2, yy, zz), (centre + win_w / 2, yy, zz),
                                 (centre + win_w / 2, yy, zz + win_h),
                                 (centre - win_w / 2, yy, zz + win_h), c,
                                 normal=(0, -1 if face == "s" else 1, 0))
                else:
                    xx = x0 - inset if face == "w" else x1 + inset
                    cy = (y0 + y1) * 0.5
                    b_glass.quad((xx, cy - win_w / 2, zz), (xx, cy + win_w / 2, zz),
                                 (xx, cy + win_w / 2, zz + win_h),
                                 (xx, cy - win_w / 2, zz + win_h), c,
                                 normal=(-1 if face == "w" else 1, 0, 0))

    def _build_residential(self, x, y, rng, b_wall, b_concrete, b_roof_flat,
                           b_roof_tile, b_glass, b_metal, b_pave, b_foliage, b_bark) -> None:
        tile = self.city.tiles[y][x]
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        jx, jy = rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)
        wall = rng.choice(WALL_COLORS)
        tint = rng.choice(GLASS_TINTS)
        apartment = rng.random() < 0.38 and tile.district == settings.DISTRICT_RESIDENTIAL_NAME

        if apartment:
            w = rng.uniform(1.16, 1.44)
            d = rng.uniform(0.92, 1.12)
            floors = rng.randint(3, 4)
            fh = 0.86
            h = floors * fh
            x0, x1 = cx + jx - w / 2, cx + jx + w / 2
            y0, y1 = cy + jy - d / 2, cy + jy + d / 2
            b_concrete.box_bounds(x0 - 0.05, x1 + 0.05, y0 - 0.05, y1 + 0.05,
                                  pad - 0.30, pad + 0.14, (0.62, 0.62, 0.60, 1.0))
            b_wall.box_bounds(x0, x1, y0, y1, pad + 0.14, pad + 0.14 + h,
                              (wall[0], wall[1], wall[2], 1.0), uv_scale=0.4)
            for floor in range(floors):
                z = pad + 0.14 + floor * fh
                b_concrete.box_bounds(x0 - 0.16, x0 - 0.02, y0 + 0.14, y1 - 0.14,
                                      z + 0.10, z + 0.16, (0.78, 0.78, 0.76, 1.0))
                b_concrete.box_bounds(x0 - 0.16, x0 - 0.14, y0 + 0.14, y1 - 0.14,
                                      z + 0.16, z + 0.44, (0.74, 0.76, 0.78, 1.0))
            self._windows(b_glass, rng, "s", x0, x1, y0, y1, pad + 0.20, cols=3, rows=floors,
                          win_h=0.42, win_w=0.20, lit_chance=0.22, tint=tint)
            self._windows(b_glass, rng, "e", x0, x1, y0, y1, pad + 0.20, cols=2, rows=floors,
                          win_h=0.42, win_w=0.26, lit_chance=0.18, tint=tint)
            # parapet + stair head + tanks
            ztop = pad + 0.14 + h
            b_concrete.box_bounds(x0, x1, y0, y0 + 0.09, ztop, ztop + 0.16,
                                  (0.80, 0.80, 0.78, 1.0))
            b_concrete.box_bounds(x0, x1, y1 - 0.09, y1, ztop, ztop + 0.16,
                                  (0.80, 0.80, 0.78, 1.0))
            b_concrete.box_bounds(x0, x0 + 0.09, y0, y1, ztop, ztop + 0.16,
                                  (0.78, 0.78, 0.76, 1.0))
            b_concrete.box_bounds(x1 - 0.09, x1, y0, y1, ztop, ztop + 0.16,
                                  (0.78, 0.78, 0.76, 1.0))
            b_concrete.box_bounds(cx - 0.20, cx + 0.20, y1 - 0.55, y1 - 0.15,
                                  ztop, ztop + 0.34, (0.72, 0.72, 0.70, 1.0))
            b_metal.cylinder(cx - 0.35, cy + 0.1, ztop, ztop + 0.28, 0.14,
                             (0.16, 0.18, 0.20, 1.0), segments=8)
            self._shadow_rect(x0, x1, y0, y1, h + 0.4)
        else:
            w = rng.uniform(0.86, 1.20)
            d = rng.uniform(0.86, 1.18)
            floors = 1 if rng.random() < 0.6 else 2
            fh = 0.92
            h = floors * fh
            x0, x1 = cx + jx - w / 2, cx + jx + w / 2
            y0, y1 = cy + jy - d / 2, cy + jy + d / 2
            b_concrete.box_bounds(x0 - 0.06, x1 + 0.06, y0 - 0.06, y1 + 0.06,
                                  pad - 0.28, pad + 0.12, (0.60, 0.60, 0.58, 1.0))
            b_wall.box_bounds(x0, x1, y0, y1, pad + 0.12, pad + 0.12 + h,
                              (wall[0], wall[1], wall[2], 1.0), uv_scale=0.45)
            roof = rng.choice(ROOF_COLORS)
            axis = "x" if w >= d else "y"
            b_roof_tile.gable_roof(x0, x1, y0, y1, pad + 0.12 + h, rng.uniform(0.24, 0.36),
                                   (roof[0], roof[1], roof[2], 1.0), axis=axis,
                                   overhang=0.09)
            self._windows(b_glass, rng, "s", x0, x1, y0, y1, pad + 0.18,
                          cols=rng.randint(1, 2), rows=floors, win_h=0.34, win_w=0.20,
                          lit_chance=0.20, tint=tint)
            self._windows(b_glass, rng, "e", x0, x1, y0, y1, pad + 0.18,
                          cols=1, rows=floors, win_h=0.34, win_w=0.20,
                          lit_chance=0.15, tint=tint)
            # door
            dx = cx + jx + rng.uniform(-0.2, 0.2)
            b_metal.quad((dx - 0.12, y0 - 0.016, pad + 0.12),
                         (dx + 0.12, y0 - 0.016, pad + 0.12),
                         (dx + 0.12, y0 - 0.016, pad + 0.58),
                         (dx - 0.12, y0 - 0.016, pad + 0.58),
                         (0.24, 0.18, 0.15, 1.0), normal=(0, -1, 0))
            if rng.random() < 0.5:
                b_metal.cylinder(x1 - 0.22, y1 - 0.22, pad + 0.12 + h,
                                 pad + 0.12 + h + 0.26, 0.13, (0.14, 0.15, 0.17, 1.0),
                                 segments=8)
            self._shadow_rect(x0, x1, y0, y1, h + 0.36)
            if rng.random() < 0.55:
                b_foliage.box_bounds(x0, x1, y0 - 0.16, y0 - 0.06, pad + 0.02, pad + 0.30,
                                     (0.26, 0.42, 0.24, 1.0))
                if rng.random() < 0.6:
                    self._tree(cx + rng.uniform(-0.75, 0.75), cy + rng.uniform(0.55, 0.8),
                               pad, rng, b_foliage, b_bark, scale=0.72)
        if tile.intervention == settings.INTERVENTION_RELOCATE:
            b_pave.box_bounds(cx - 0.4, cx + 0.4, cy - 0.4, cy + 0.4,
                              pad - 0.1, pad + 0.03, (0.55, 0.55, 0.52, 1.0))

    # ------------------------------------------------------------------ #
    def _build_commercial(self, x, y, rng, b_wall, b_concrete, b_roof_flat,
                          b_glass, b_metal, b_pave, b_foliage, b_bark) -> None:
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        tint = rng.choice(GLASS_TINTS)
        wall = rng.choice(WALL_COLORS)
        if rng.random() < 0.26:
            self._build_shops(x, y, rng, b_wall, b_concrete, b_glass, b_metal, b_pave)
            return
        w = rng.uniform(1.10, 1.42)
        d = rng.uniform(0.98, 1.28)
        floors = rng.randint(3, 5)
        fh = 0.72
        x0, x1 = cx - w / 2, cx + w / 2
        y0, y1 = cy - d / 2, cy + d / 2
        b_concrete.box_bounds(x0 - 0.08, x1 + 0.08, y0 - 0.08, y1 + 0.08,
                              pad - 0.32, pad + 0.20, (0.56, 0.56, 0.56, 1.0))
        # podium
        b_wall.box_bounds(x0, x1, y0, y1, pad + 0.20, pad + 1.02,
                          (wall[0] * 0.92, wall[1] * 0.92, wall[2] * 0.92, 1.0),
                          uv_scale=0.4)
        b_glass.quad((x0 + 0.16, y0 - 0.015, pad + 0.30), (x1 - 0.16, y0 - 0.015, pad + 0.30),
                     (x1 - 0.16, y0 - 0.015, pad + 0.88), (x0 + 0.16, y0 - 0.015, pad + 0.88),
                     (tint[0], tint[1], tint[2], 1.0), normal=(0, -1, 0))
        # canopy
        b_metal.box_bounds(x0 + 0.20, x1 - 0.20, y0 - 0.30, y0, pad + 0.96, pad + 1.02,
                           (0.30, 0.33, 0.36, 1.0))
        inset = 0.10
        for floor in range(floors):
            z = pad + 1.02 + floor * fh
            bx0, bx1, by0, by1 = x0 + inset, x1 - inset, y0 + inset, y1 - inset
            b_concrete.box_bounds(bx0, bx1, by0, by1, z, z + 0.22,
                                  (0.72, 0.73, 0.75, 1.0), uv_scale=0.5, faces="nswe")
            gz0 = z + 0.22
            gz1 = z + fh - 0.05
            b_glass.box_bounds(bx0 + 0.004, bx1 - 0.004, by0 + 0.004, by1 - 0.004,
                               gz0, gz1, (tint[0], tint[1], tint[2], 1.0), faces="nswe")
            # mullions on the south face
            count = max(2, int((bx1 - bx0) / 0.32))
            for i in range(count + 1):
                mx = bx0 + (bx1 - bx0) * i / count
                b_concrete.box_bounds(mx - 0.012, mx + 0.012, by0 - 0.012, by0 + 0.004,
                                      gz0, gz1, (0.60, 0.62, 0.65, 1.0))
        ztop = pad + 1.02 + floors * fh
        b_concrete.box_bounds(x0, x1, y0, y1, ztop, ztop + 0.12,
                              (0.68, 0.69, 0.71, 1.0), uv_scale=0.5)
        for i in range(2):
            ax = cx + rng.uniform(-0.45, 0.45)
            ay = cy + rng.uniform(-0.35, 0.35)
            b_metal.box_bounds(ax - 0.16, ax + 0.16, ay - 0.12, ay + 0.12,
                               ztop + 0.12, ztop + 0.32, (0.52, 0.55, 0.58, 1.0))
        b_metal.cylinder(x1 - 0.22, y1 - 0.22, ztop + 0.12, ztop + 0.85, 0.022,
                         (0.70, 0.72, 0.74, 1.0), segments=6)
        self._shadow_rect(x0, x1, y0, y1, 1.02 + floors * fh)
        if rng.random() < 0.5:
            for _ in range(2):
                self._tree(cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.7, 0.7),
                           pad, rng, b_foliage, b_bark, scale=0.8)
        if rng.random() < 0.4:
            b_pave.box_bounds(x0 + 0.2, x1 - 0.2, y0 - 0.42, y0 - 0.10,
                              pad + 0.02, pad + 0.05, (0.66, 0.66, 0.64, 1.0))

    # ------------------------------------------------------------------ #
    def _build_shops(self, x, y, rng, b_wall, b_concrete, b_glass, b_metal, b_pave) -> None:
        """Low retail parade with awnings, a sign band and a small plant room."""
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        wall = rng.choice(WALL_COLORS)
        tint = rng.choice(GLASS_TINTS)
        w = rng.uniform(1.45, 1.70)
        d = rng.uniform(1.05, 1.25)
        x0, x1 = cx - w / 2, cx + w / 2
        y0, y1 = cy - d / 2, cy + d / 2
        b_concrete.box_bounds(x0 - 0.05, x1 + 0.05, y0 - 0.05, y1 + 0.05,
                              pad - 0.25, pad + 0.10, (0.58, 0.58, 0.56, 1.0))
        b_wall.box_bounds(x0, x1, y0, y1, pad + 0.10, pad + 0.20, (0.55, 0.53, 0.50, 1.0),
                          uv_scale=0.6)
        # shopfront glass along the street side
        b_glass.quad((x0 + 0.10, y0 - 0.012, pad + 0.22), (x1 - 0.10, y0 - 0.012, pad + 0.22),
                     (x1 - 0.10, y0 - 0.012, pad + 0.78), (x0 + 0.10, y0 - 0.012, pad + 0.78),
                     (tint[0], tint[1], tint[2], 1.0), normal=(0, -1, 0))
        b_wall.box_bounds(x0, x1, y0, y1, pad + 0.78, pad + 1.28,
                          (wall[0], wall[1], wall[2], 1.0), uv_scale=0.45)
        # awning over the shopfront
        b_metal.box_bounds(x0 + 0.06, x1 - 0.06, y0 - 0.34, y0 - 0.02,
                           pad + 0.80, pad + 0.86, (0.62, 0.30, 0.26, 1.0))
        # sign band
        b_metal.box_bounds(x0 + 0.12, x1 - 0.12, y0 - 0.03, y0 + 0.01,
                           pad + 1.08, pad + 1.24, (0.20, 0.38, 0.48, 1.0))
        # roof plant
        b_metal.box_bounds(cx - 0.22, cx + 0.10, cy + 0.10, cy + 0.34,
                           pad + 1.28, pad + 1.48, (0.50, 0.53, 0.56, 1.0))
        b_pave.box_bounds(x0 - 0.02, x1 + 0.02, y0 - 0.30, y0,
                          pad + 0.02, pad + 0.06, (0.68, 0.68, 0.66, 1.0))
        self._shadow_rect(x0, x1, y0, y1, 1.3)

    # ------------------------------------------------------------------ #
    def _build_empty(self, x, y, rng, b_soil, b_concrete, b_metal, b_foliage, b_bark) -> None:
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        b_soil.box_bounds(cx - 0.62, cx + 0.62, cy - 0.62, cy + 0.62,
                          pad - 0.02, pad + 0.035, (COL_SOIL[0], COL_SOIL[1], COL_SOIL[2], 1.0),
                          uv_scale=0.8)
        if rng.random() < 0.5:
            b_concrete.box_bounds(cx - 0.34, cx + 0.10, cy - 0.34, cy + 0.10,
                                  pad + 0.03, pad + 0.22, (0.74, 0.74, 0.72, 1.0))
            b_metal.box_bounds(cx + 0.16, cx + 0.44, cy + 0.18, cy + 0.42,
                               pad + 0.03, pad + 0.16, (0.46, 0.40, 0.30, 1.0))
        if rng.random() < 0.45:
            for _ in range(2):
                self._tree(cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.7, 0.7),
                           pad, rng, b_foliage, b_bark, scale=rng.uniform(0.6, 0.9))

    # ------------------------------------------------------------------ #
    def _build_street_furniture(self, x, y, rng, b_metal, b_steel, b_foliage, b_bark) -> None:
        tile = self.city.tiles[y][x]
        cx, cy = tile_center(x, y)
        pad = self._pad(x, y)
        if tile.tile_type == settings.TILE_ROAD:
            if (x + y) % 4 == 0:
                side = -1 if y % 2 else 1
                lx, ly = cx + 0.78 * side, cy - 0.78
                b_metal.cylinder(lx, ly, pad + 0.14, pad + 1.30, 0.032,
                                 (0.36, 0.38, 0.40, 1.0), segments=6)
                b_metal.box_bounds(lx - 0.14 * side, lx, ly - 0.03, ly + 0.03,
                                   pad + 1.26, pad + 1.30, (0.42, 0.44, 0.46, 1.0))
                b_steel.box_bounds(lx - 0.16 * side, lx - 0.02 * side, ly - 0.05, ly + 0.05,
                                   pad + 1.20, pad + 1.27, (1.0, 0.92, 0.70, 1.0))
        elif tile.tile_type in (settings.TILE_HOUSE, settings.TILE_COMMERCIAL):
            if rng.random() < 0.22:
                sx = cx + rng.choice((-0.86, 0.86))
                self._tree(sx, cy + rng.uniform(-0.5, 0.5), pad, rng,
                           b_foliage, b_bark, scale=0.65)

    def _build_intervention_marker(self, x, y, b_steel, b_glass, b_concrete) -> None:
        tile = self.city.tiles[y][x]
        if not tile.has_intervention:
            return
        pad = self._pad(x, y)
        cx, cy = tile_center(x, y)
        colours = {
            settings.INTERVENTION_CLEAN_DRAIN: (0.30, 0.95, 0.75),
            settings.INTERVENTION_RETENTION_POND: (0.30, 0.65, 0.95),
            settings.INTERVENTION_RAISE_ROAD: (1.0, 0.72, 0.35),
            settings.INTERVENTION_RELOCATE: (1.0, 0.42, 0.45),
        }
        colour = colours.get(tile.intervention, (0.8, 0.8, 0.8))
        px, py = cx - 0.78, cy - 0.78
        b_steel.cylinder(px, py, pad, pad + 0.62, 0.022, (0.85, 0.88, 0.90, 1.0), segments=5)
        b_glass.sphere(px, py, pad + 0.68, 0.075, (colour[0], colour[1], colour[2], 1.0),
                       rings=4, segments=6)
        if tile.intervention == settings.INTERVENTION_RETENTION_POND:
            b_concrete.cylinder(cx, cy, pad - 0.02, pad + 0.10, 0.52,
                                (0.62, 0.62, 0.60, 1.0), segments=14, cap=False)
            b_glass.cylinder(cx, cy, pad + 0.02, pad + 0.07, 0.46,
                             (0.28, 0.55, 0.85, 1.0), segments=14)


# --------------------------------------------------------------------------- #
class SelectionMarker:
    """Cyan outline and hover quad drawn on the ground."""

    def __init__(self, parent: NodePath, terrain: TerrainField) -> None:
        self.terrain = terrain
        self.root = parent.attachNewNode("selection")
        self.root.hide()
        self.node = None

    def move(self, x: int | None, y: int | None, color=(0.30, 0.90, 1.0)) -> None:
        if self.node is not None:
            self.node.removeNode()
            self.node = None
        if x is None or y is None:
            self.root.hide()
            return
        self.root.show()
        b = MeshBuilder()
        cx, cy = tile_center(x, y)
        h = 0.5
        z = self.terrain.height_grid(x, y) + 0.16
        for pts in (
            ((cx - h, cy - h), (cx + h, cy - h)),
            ((cx + h, cy - h), (cx + h, cy + h)),
            ((cx + h, cy + h), (cx - h, cy + h)),
            ((cx - h, cy + h), (cx - h, cy - h)),
        ):
            (ax, ay), (bx, by) = pts
            w = 0.035
            if abs(ax - bx) > abs(ay - by):
                b.quad((ax, ay - w, z), (bx, by - w, z), (bx, by + w, z), (ax, ay + w, z),
                       (color[0], color[1], color[2], 1.0), normal=(0, 0, 1))
            else:
                b.quad((ax - w, ay, z), (bx - w, by, z), (bx + w, by, z), (ax + w, ay, z),
                       (color[0], color[1], color[2], 1.0), normal=(0, 0, 1))
        self.node = b.finish("highlight")
        self.node.reparentTo(self.root)
        self.node.setLightOff()
