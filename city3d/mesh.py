"""Low-level mesh builder and procedural building materials.

All city geometry is merged into a handful of :class:`GeomNode` objects so the
Intel integrated GPU draws the whole city in very few draw calls.
"""

from __future__ import annotations

import math
import random

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    PNMImage,
    SamplerState,
    Texture,
    Vec3,
)

TEX_SIZE = 128


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else high if value > high else value


class MeshBuilder:
    """Accumulates triangles with per-vertex colour, normal and UV."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.norms: list[tuple[float, float, float]] = []
        self.cols: list[tuple[float, float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.idx: list[tuple[int, int, int]] = []

    # ------------------------------------------------------------------ #
    def _add(self, p, n, uv, c) -> int:
        if len(c) == 3:
            c = (c[0], c[1], c[2], 1.0)
        self.verts.append(p)
        self.norms.append(n)
        self.cols.append(c)
        self.uvs.append(uv)
        return len(self.verts) - 1

    def tri(self, a, b, c, color=(1.0, 1.0, 1.0, 1.0), uv=((0, 0), (1, 0), (1, 1))) -> None:
        u = Vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = Vec3(c[0] - a[0], c[1] - a[1], c[2] - a[2])
        n = u.cross(v)
        if n.length() < 1e-9:
            return
        n.normalize()
        nn = (n.x, n.y, n.z)
        i0 = self._add(a, nn, uv[0], color)
        i1 = self._add(b, nn, uv[1], color)
        i2 = self._add(c, nn, uv[2], color)
        self.idx.append((i0, i1, i2))

    def quad(self, a, b, c, d, color=(1.0, 1.0, 1.0, 1.0),
             uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), normal=None) -> None:
        u = Vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = Vec3(d[0] - a[0], d[1] - a[1], d[2] - a[2])
        if normal is None:
            n = u.cross(v)
            if n.length() < 1e-9:
                return
            n.normalize()
            normal = (n.x, n.y, n.z)
        colors = list(color) if isinstance(color[0], (list, tuple)) else [color] * 4
        i0 = self._add(a, normal, uv[0], colors[0])
        i1 = self._add(b, normal, uv[1], colors[1])
        i2 = self._add(c, normal, uv[2], colors[2])
        i3 = self._add(d, normal, uv[3], colors[3])
        self.idx.append((i0, i1, i2))
        self.idx.append((i0, i2, i3))

    # ------------------------------------------------------------------ #
    def box_bounds(self, x0, x1, y0, y1, z0, z1, color=(1, 1, 1, 1),
                   uv_scale: float = 0.35, top_color=None, bottom: bool = False,
                   faces: str = "tnsbew") -> None:
        """Axis-aligned box from bounds.  Faces: t top, n north, s south,
        e east, w west, b bottom."""
        # top
        if "t" in faces:
            self.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                      top_color or color,
                      ((x0 * uv_scale, y0 * uv_scale), (x1 * uv_scale, y0 * uv_scale),
                       (x1 * uv_scale, y1 * uv_scale), (x0 * uv_scale, y1 * uv_scale)),
                      normal=(0, 0, 1))
        if "b" in faces or bottom:
            self.quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0),
                      color, normal=(0, 0, -1))
        # south (-Y)
        if "s" in faces:
            self.quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
                      color,
                      ((x0 * uv_scale, z0 * uv_scale), (x1 * uv_scale, z0 * uv_scale),
                       (x1 * uv_scale, z1 * uv_scale), (x0 * uv_scale, z1 * uv_scale)),
                      normal=(0, -1, 0))
        # north (+Y)
        if "n" in faces:
            self.quad((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1),
                      color,
                      ((x1 * uv_scale, z0 * uv_scale), (x0 * uv_scale, z0 * uv_scale),
                       (x0 * uv_scale, z1 * uv_scale), (x1 * uv_scale, z1 * uv_scale)),
                      normal=(0, 1, 0))
        # west (-X)
        if "w" in faces:
            self.quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1),
                      color,
                      ((y1 * uv_scale, z0 * uv_scale), (y0 * uv_scale, z0 * uv_scale),
                       (y0 * uv_scale, z1 * uv_scale), (y1 * uv_scale, z1 * uv_scale)),
                      normal=(-1, 0, 0))
        # east (+X)
        if "e" in faces:
            self.quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1),
                      color,
                      ((y0 * uv_scale, z0 * uv_scale), (y1 * uv_scale, z0 * uv_scale),
                       (y1 * uv_scale, z1 * uv_scale), (y0 * uv_scale, z1 * uv_scale)),
                      normal=(1, 0, 0))

    def cylinder(self, cx, cy, z0, z1, radius, color=(1, 1, 1, 1), segments: int = 10,
                 cap: bool = True, radius_top: float | None = None) -> None:
        rt = radius if radius_top is None else radius_top
        ring_bottom = []
        ring_top = []
        for i in range(segments):
            a = 2 * math.pi * i / segments
            ring_bottom.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius, z0))
            ring_top.append((cx + math.cos(a) * rt, cy + math.sin(a) * rt, z1))
        for i in range(segments):
            j = (i + 1) % segments
            self.quad(ring_bottom[i], ring_bottom[j], ring_top[j], ring_top[i], color,
                      ((i / segments, 0), ((i + 1) / segments, 0),
                       ((i + 1) / segments, 1), (i / segments, 1)))
        if cap:
            centre = (cx, cy, z1)
            for i in range(segments):
                j = (i + 1) % segments
                self.tri(centre, ring_top[j], ring_top[i], color)

    def sphere(self, cx, cy, cz, radius, color=(1, 1, 1, 1), rings: int = 6,
               segments: int = 9, squash: float = 1.0) -> None:
        points = []
        for r in range(rings + 1):
            phi = math.pi * r / rings
            row = []
            for s in range(segments):
                theta = 2 * math.pi * s / segments
                row.append((
                    cx + math.sin(phi) * math.cos(theta) * radius,
                    cy + math.sin(phi) * math.sin(theta) * radius,
                    cz + math.cos(phi) * radius * squash,
                ))
            points.append(row)
        for r in range(rings):
            for s in range(segments):
                s2 = (s + 1) % segments
                a = points[r][s]
                b = points[r][s2]
                c = points[r + 1][s2]
                d = points[r + 1][s]
                self.quad(a, b, c, d, color, ((0, 0), (1, 0), (1, 1), (0, 1)))

    def gable_roof(self, x0, x1, y0, y1, z, height, color, axis: str = "x",
                   overhang: float = 0.0) -> None:
        """Two-slope roof; ridge runs along ``axis``."""
        x0 -= overhang
        x1 += overhang
        y0 -= overhang
        y1 += overhang
        if axis == "x":
            yc = (y0 + y1) * 0.5
            ridge_a = (x0, yc, z + height)
            ridge_b = (x1, yc, z + height)
            # south slope
            self.quad((x0, y0, z), (x1, y0, z), ridge_b, ridge_a, color,
                      ((x0 * 0.4, 0), (x1 * 0.4, 0), (x1 * 0.4, 1), (x0 * 0.4, 1)))
            # north slope
            self.quad((x1, y1, z), (x0, y1, z), ridge_a, ridge_b, color,
                      ((x1 * 0.4, 0), (x0 * 0.4, 0), (x0 * 0.4, 1), (x1 * 0.4, 1)))
            self.tri((x0, y1, z), (x0, y0, z), ridge_a, color)
            self.tri((x1, y0, z), (x1, y1, z), ridge_b, color)
        else:
            xc = (x0 + x1) * 0.5
            ridge_a = (xc, y0, z + height)
            ridge_b = (xc, y1, z + height)
            self.quad((x0, y1, z), (x0, y0, z), ridge_a, ridge_b, color,
                      ((y1 * 0.4, 0), (y0 * 0.4, 0), (y0 * 0.4, 1), (y1 * 0.4, 1)))
            self.quad((x1, y0, z), (x1, y1, z), ridge_b, ridge_a, color,
                      ((y0 * 0.4, 0), (y1 * 0.4, 0), (y1 * 0.4, 1), (y0 * 0.4, 1)))
            self.tri((x1, y0, z), (x0, y0, z), ridge_a, color)
            self.tri((x0, y1, z), (x1, y1, z), ridge_b, color)

    # ------------------------------------------------------------------ #
    def is_empty(self) -> bool:
        return not self.idx

    def finish(self, name: str, texture: Texture | None = None,
               two_sided: bool = False) -> NodePath:
        fmt = GeomVertexFormat.getV3n3c4t2()
        data = GeomVertexData(name, fmt, Geom.UHStatic)
        data.setNumRows(len(self.verts))
        vw = GeomVertexWriter(data, "vertex")
        nw = GeomVertexWriter(data, "normal")
        cw = GeomVertexWriter(data, "color")
        tw = GeomVertexWriter(data, "texcoord")
        for p, n, c, t in zip(self.verts, self.norms, self.cols, self.uvs):
            vw.addData3(*p)
            nw.addData3(*n)
            cw.addData4(*c)
            tw.addData2(*t)
        prim = GeomTriangles(Geom.UHStatic)
        for a, b, c in self.idx:
            prim.addVertices(a, b, c)
            prim.closePrimitive()
        geom = Geom(data)
        geom.addPrimitive(prim)
        node = GeomNode(name)
        node.addGeom(geom)
        np = NodePath(node)
        if texture is not None:
            np.setTexture(texture, 1)
        if two_sided:
            np.setTwoSided(True)
        return np


# --------------------------------------------------------------------------- #
# Procedural materials (built in memory: no external image files needed)
# --------------------------------------------------------------------------- #
def _seed(name: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name))


def _paint_asphalt(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.20 + rng.uniform(-0.025, 0.025)
            if rng.random() < 0.01:
                v += 0.06
            pnm.setXel(x, y, v, v * 1.02, v * 1.06)


def _paint_pavement(pnm, n, rng):
    slab = 16
    for y in range(n):
        for x in range(n):
            v = 0.60 + rng.uniform(-0.035, 0.035)
            if x % slab == 0 or y % slab == 0:
                v *= 0.74
            pnm.setXel(x, y, v, v * 0.99, v * 0.95)


def _paint_plaster(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.9 + rng.uniform(-0.03, 0.03)
            v -= 0.02 * math.sin(x * 0.3) * math.cos(y * 0.11)
            pnm.setXel(x, y, v, v * 0.975, v * 0.93)


def _paint_concrete(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.72 + rng.uniform(-0.04, 0.04)
            if y % 21 == 0:
                v *= 0.86
            pnm.setXel(x, y, v, v * 1.01, v * 1.04)


def _paint_roof_tile(pnm, n, rng):
    course = 10
    for y in range(n):
        for x in range(n):
            v = 0.85 + rng.uniform(-0.06, 0.06)
            if y % course == 0:
                v *= 0.72
            if (x + (y // course) * 5) % 10 == 0:
                v *= 0.82
            pnm.setXel(x, y, v, v * 0.86, v * 0.80)


def _paint_roof_metal(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.80 + rng.uniform(-0.03, 0.03)
            if x % 8 == 0:
                v *= 0.72
            elif x % 8 == 1:
                v *= 1.06
            pnm.setXel(x, y, v, v * 1.02, v * 1.06)


def _paint_glass(pnm, n, rng):
    for y in range(n):
        t = y / max(1, n - 1)
        for x in range(n):
            streak = 0.10 * math.sin(x * 0.19 + y * 0.05)
            v = 0.34 + 0.42 * t + streak + rng.uniform(-0.015, 0.015)
            pnm.setXel(x, y, v * 0.86, v, v * 1.06)


def _paint_grass(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.85 + rng.uniform(-0.13, 0.13)
            if rng.random() < 0.06:
                v += 0.10
            pnm.setXel(x, y, v * 0.86, v, v * 0.74)


def _paint_ground(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.92 + rng.uniform(-0.06, 0.06)
            pnm.setXel(x, y, v, v, v)


def _paint_soil(pnm, n, rng):
    for y in range(n):
        for x in range(n):
            v = 0.86 + rng.uniform(-0.10, 0.10)
            pnm.setXel(x, y, v, v * 0.94, v * 0.84)


_TEXTURES: dict[str, Texture] = {}

_PAINTERS = {
    "asphalt": _paint_asphalt,
    "pavement": _paint_pavement,
    "plaster": _paint_plaster,
    "concrete": _paint_concrete,
    "roof_tile": _paint_roof_tile,
    "roof_metal": _paint_roof_metal,
    "glass": _paint_glass,
    "grass": _paint_grass,
    "ground": _paint_ground,
    "soil": _paint_soil,
}


def texture(name: str) -> Texture:
    if name not in _TEXTURES:
        pnm = PNMImage(TEX_SIZE, TEX_SIZE)
        _PAINTERS[name](pnm, TEX_SIZE, random.Random(_seed(name)))
        tex = Texture(name)
        tex.load(pnm)
        tex.setWrapU(Texture.WM_repeat)
        tex.setWrapV(Texture.WM_repeat)
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setAnisotropicDegree(8)
        _TEXTURES[name] = tex
    return _TEXTURES[name]
