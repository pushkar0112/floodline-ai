"""Flood water, lakes, rain and storm lighting.

Water surfaces are driven only by real depth grids: the OpenVINO prediction or
the numerical simulator's own frames.  Nothing here invents a depth value.
"""

from __future__ import annotations

import math
import random

import numpy as np
from panda3d.core import (
    AmbientLight,
    Fog,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    NodePath,
    Shader,
    TransparencyAttrib,
    Vec4,
)

from .geo import DEPTH_SCALE, SIZE, TerrainField, tile_center

WATER_VERT = """
#version 120
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform float os_time;
attribute vec4 p3d_Vertex;
attribute vec4 p3d_Color;
varying vec4 v_color;
varying vec3 v_view;
varying float v_wave;
void main() {
    vec4 p = p3d_Vertex;
    float w = sin(p.x * 1.7 + os_time * 1.6) * sin(p.y * 2.3 - os_time * 1.05);
    p.z += w * 0.017;
    v_wave = w;
    v_color = p3d_Color;
    vec4 mv = p3d_ModelViewMatrix * p;
    v_view = -mv.xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * p;
}
"""

WATER_FRAG = """
#version 120
uniform float os_time;
varying vec4 v_color;
varying vec3 v_view;
varying float v_wave;
void main() {
    vec3 v = normalize(v_view);
    vec3 n = normalize(vec3(
        sin(v_view.x * 0.75 + os_time * 1.4) * 0.06,
        sin(v_view.z * 0.55 - os_time * 0.9) * 0.05,
        1.0));
    float fres = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.2);
    vec3 deep = vec3(0.015, 0.13, 0.24);
    vec3 shallow = vec3(0.10, 0.44, 0.62);
    vec3 col = mix(deep, shallow, clamp(v_color.r, 0.0, 1.0));
    col += fres * vec3(0.38, 0.60, 0.74);
    col += v_wave * 0.020;
    float a = v_color.a * (0.78 + fres * 0.22);
    gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
}
"""

_shader = None


def water_shader() -> Shader:
    global _shader
    if _shader is None:
        _shader = Shader.make(Shader.SL_GLSL, WATER_VERT, WATER_FRAG)
    return _shader


def _depth_color(depth: float) -> tuple[float, float, float, float]:
    """Return (depth_norm, unused, unused, alpha) for the water shader."""
    if depth < 0.012:
        return (0.0, 0.5, 0.8, 0.0)
    norm = min(1.0, depth / 0.9)
    if depth < 0.04:
        alpha = 0.12 * (depth / 0.04)
    elif depth < 0.15:
        alpha = 0.12 + 0.16 * ((depth - 0.04) / 0.11)
    elif depth < 0.40:
        alpha = 0.28 + 0.22 * ((depth - 0.15) / 0.25)
    else:
        alpha = 0.50 + 0.28 * min(1.0, (depth - 0.40) / 0.50)
    return (norm, 0.5, 0.8, min(alpha, 0.80))


class FloodSurface:
    """Sub-tile water mesh over the whole city, driven by a 15x15 depth grid."""

    def __init__(self, parent: NodePath, terrain: TerrainField, subdiv: int = 3) -> None:
        self.terrain = terrain
        self.subdiv = subdiv
        self.count = SIZE * subdiv + 1
        self.root = parent.attachNewNode("flood_water")
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.root.setDepthWrite(False)
        self.root.setBin("transparent", 30)
        self.root.setLightOff()
        self.root.setShader(water_shader(), 60)
        self.root.setShaderInput("os_time", 0.0)
        self.depth = np.zeros((SIZE, SIZE), dtype=np.float64)
        self._build_geometry()

    def _build_geometry(self) -> None:
        n = self.count
        fmt = GeomVertexFormat.getV3c4()
        self.data = GeomVertexData("flood", fmt, Geom.UHDynamic)
        self.data.setNumRows(n * n)
        prim = GeomTriangles(Geom.UHDynamic)
        for gy in range(n - 1):
            for gx in range(n - 1):
                i0 = gy * n + gx
                i1 = i0 + 1
                i2 = i0 + n + 1
                i3 = i0 + n
                prim.addVertices(i0, i1, i2)
                prim.closePrimitive()
                prim.addVertices(i0, i2, i3)
                prim.closePrimitive()
        geom = Geom(self.data)
        geom.addPrimitive(prim)
        node = GeomNode("flood-geom")
        node.addGeom(geom)
        self.node = self.root.attachNewNode(node)
        self.node.setTwoSided(True)
        self.write()

    def _sample(self, fx: float, fy: float) -> float:
        fx = max(-0.499, min(SIZE - 0.501, fx))
        fy = max(-0.499, min(SIZE - 0.501, fy))
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        tx, ty = fx - x0, fy - y0
        x1 = min(x0 + 1, SIZE - 1)
        y1 = min(y0 + 1, SIZE - 1)
        a = self.depth[y0, x0] * (1 - tx) + self.depth[y0, x1] * tx
        b = self.depth[y1, x0] * (1 - tx) + self.depth[y1, x1] * tx
        return float(a * (1 - ty) + b * ty)

    def set_depth(self, grid) -> None:
        self.depth = np.asarray(grid, dtype=np.float64)
        self.write()

    def write(self) -> None:
        vw = GeomVertexWriter(self.data, "vertex")
        cw = GeomVertexWriter(self.data, "color")
        step = 1.0 / self.subdiv
        for gy in range(self.count):
            fy = -0.5 + gy * step
            for gx in range(self.count):
                fx = -0.5 + gx * step
                depth = self._sample(fx, fy)
                z = self.terrain.height_grid(fx, fy) + depth * DEPTH_SCALE + 0.035
                wx, wy = tile_center(fx, fy)
                c = _depth_color(depth)
                row = gy * self.count + gx
                vw.setRow(row)
                vw.addData3(wx, wy, z)
                cw.setRow(row)
                cw.addData4(c[0], c[1], c[2], c[3])

    def set_time(self, t: float) -> None:
        self.root.setShaderInput("os_time", t)


class LakeSurface:
    """Standing lake water with an organic alpha edge."""

    def __init__(self, parent: NodePath, city, terrain: TerrainField) -> None:
        from .mesh import MeshBuilder

        self.root = parent.attachNewNode("lakes")
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.root.setDepthWrite(False)
        self.root.setBin("transparent", 20)
        self.root.setLightOff()
        self.root.setShader(water_shader(), 55)
        self.root.setShaderInput("os_time", 0.0)
        self.lake_mask = np.array(
            [[1.0 if t.tile_type == "lake" else 0.0 for t in row] for row in city.tiles]
        )
        level = terrain.lake_level
        builder = MeshBuilder()
        sub = 4
        n = SIZE * sub
        for gy in range(n):
            for gx in range(n):
                fx0 = -0.5 + gx / sub
                fy0 = -0.5 + gy / sub
                fx1 = fx0 + 1.0 / sub
                fy1 = fy0 + 1.0 / sub
                m00 = self._mask(fx0, fy0)
                m10 = self._mask(fx1, fy0)
                m11 = self._mask(fx1, fy1)
                m01 = self._mask(fx0, fy1)
                if max(m00, m10, m11, m01) < 0.08:
                    continue
                pts = [tile_center(fx0, fy0), tile_center(fx1, fy0),
                       tile_center(fx1, fy1), tile_center(fx0, fy1)]
                masks = [m00, m10, m11, m01]
                colours = []
                for m in masks:
                    alpha = 0.92 * min(1.0, m * 1.6)
                    colours.append((0.30, 0.5, 0.8, alpha))
                builder.quad(
                    (pts[0][0], pts[0][1], level), (pts[1][0], pts[1][1], level),
                    (pts[2][0], pts[2][1], level), (pts[3][0], pts[3][1], level),
                    colours, normal=(0, 0, 1),
                )
        self.node = builder.finish("lake-water")
        if self.node is not None:
            self.node.reparentTo(self.root)
            self.node.setTwoSided(True)

    def _mask(self, fx: float, fy: float) -> float:
        fx = max(-0.499, min(SIZE - 0.501, fx))
        fy = max(-0.499, min(SIZE - 0.501, fy))
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        tx, ty = fx - x0, fy - y0
        x1 = min(x0 + 1, SIZE - 1)
        y1 = min(y0 + 1, SIZE - 1)
        a = self.lake_mask[y0, x0] * (1 - tx) + self.lake_mask[y0, x1] * tx
        b = self.lake_mask[y1, x0] * (1 - tx) + self.lake_mask[y1, x1] * tx
        return float(a * (1 - ty) + b * ty)

    def set_time(self, t: float) -> None:
        self.root.setShaderInput("os_time", t)


class RainField:
    """Two scrolling blocks of rain streaks."""

    def __init__(self, parent: NodePath, count: int = 850, height: float = 26.0,
                 radius: float = 27.0) -> None:
        self.height = height
        self.radius = radius
        self.root = parent.attachNewNode("rain")
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.root.setLightOff()
        self.root.setBin("transparent", 40)
        rng = random.Random(7)
        self.blocks = []
        for _ in range(2):
            segs = LineSegs("rain-streaks")
            segs.setThickness(1.0)
            segs.setColor(0.74, 0.84, 0.94, 0.42)
            for _ in range(count):
                x = rng.uniform(-radius, radius)
                y = rng.uniform(-radius, radius)
                z = rng.uniform(0, height)
                segs.moveTo(x, y, z)
                segs.drawTo(x + 0.14, y + 0.04, z - 0.70)
            node = self.root.attachNewNode(segs.create())
            node.setTransparency(TransparencyAttrib.MAlpha)
            node.setLightOff()
            self.blocks.append(node)
        self.offset = 0.0
        self.intensity = 0.0
        self.speed = 22.0
        self.root.hide()

    def set_intensity(self, value: float) -> None:
        self.intensity = max(0.0, min(1.0, value))
        if self.intensity <= 0.01:
            self.root.hide()
        else:
            self.root.show()
            self.root.setColorScale(1, 1, 1, 0.35 + 0.65 * self.intensity)
            self.root.setAlphaScale(0.4 + 0.6 * self.intensity)
            self.speed = 14.0 + 18.0 * self.intensity

    def update(self, dt: float) -> None:
        if self.intensity <= 0.01:
            return
        self.offset = (self.offset - self.speed * dt) % self.height
        for i, block in enumerate(self.blocks):
            block.setZ(self.offset - i * self.height)


class Storm:
    """Lighting and fog that follow the rainfall intensity."""

    def __init__(self, sun, ambient: AmbientLight, sun_np, fog: Fog, sky: NodePath) -> None:
        self.sun = sun
        self.ambient = ambient
        self.sun_np = sun_np
        self.fog = fog
        self.sky = sky
        self.level = 0.0
        self.flash = 0.0
        self._base_ambient = Vec4(0.36, 0.41, 0.50, 1.0)
        self._next_flash = 6.0
        self._rng = random.Random(11)

    def set_level(self, level: float) -> None:
        self.level = max(0.0, min(1.0, level))
        t = self.level
        sun_col = Vec4(
            0.95 - 0.45 * t,
            0.86 - 0.38 * t,
            0.74 - 0.30 * t,
            1.0,
        )
        self.sun.setColor(sun_col)
        amb = 0.42 - 0.16 * t
        self._base_ambient = Vec4(amb * 0.75, amb * 0.86, amb * 1.05, 1.0)
        self.ambient.setColor(self._base_ambient)
        fog_col = Vec4(
            0.42 - 0.32 * t,
            0.50 - 0.36 * t,
            0.58 - 0.38 * t,
            1.0,
        )
        self.fog.setColor(fog_col)
        self.sky.setColorScale(0.98 - 0.42 * t, 0.98 - 0.40 * t, 1.0 - 0.34 * t, 1.0)
        self.fog.setExpDensity(0.0011 + 0.0055 * t)

    def update(self, dt: float) -> None:
        self._next_flash -= dt
        if self._next_flash <= 0.0:
            self._next_flash = self._rng.uniform(5.0, 13.0)
            if self.level > 0.45:
                self.flash = 0.11
        if self.flash > 0.0:
            self.flash -= dt
            boost = max(0.0, min(1.0, self.flash / 0.11))
            base = self._base_ambient
            self.ambient.setColor(Vec4(base.x + boost * 0.9, base.y + boost * 0.9,
                                       base.z + boost * 0.9, 1.0))
            if self.flash <= 0.0:
                self.ambient.setColor(base)


def make_fog() -> Fog:
    fog = Fog("storm-fog")
    fog.setColor(0.36, 0.44, 0.52)
    fog.setExpDensity(0.0011)
    return fog


def build_horizon(parent: NodePath, size: float = 560.0, z: float = -2.15) -> NodePath:
    """Large haze plane under the city; gives the night scene a horizon."""
    from .mesh import MeshBuilder

    b = MeshBuilder()
    half = size * 0.5
    b.quad((-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z),
           (0.17, 0.19, 0.22, 1.0), normal=(0, 0, 1))
    node = b.finish("horizon")
    node.reparentTo(parent)
    return node
