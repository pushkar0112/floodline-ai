"""Orbit camera with rotation, zoom and pan."""

from __future__ import annotations

import math

from panda3d.core import Point3, Vec3


class OrbitCamera:
    def __init__(self, cam, target=(0.0, 0.0, 0.6), distance: float = 38.0,
                 yaw: float = -34.0, pitch: float = 30.0) -> None:
        self.cam = cam
        self._target = Vec3(*target)
        self._dist_target = distance
        self._yaw_target = yaw
        self._pitch_target = pitch
        self.target = Vec3(*target)
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
        self.home = (Vec3(*target), distance, yaw, pitch)
        self.min_distance = 10.0
        self.max_distance = 72.0
        self.apply()

    # ------------------------------------------------------------------ #
    def orbit(self, dx: float, dy: float) -> None:
        self._yaw_target -= dx * 160.0
        self._pitch_target = max(6.0, min(84.0, self._pitch_target + dy * 120.0))

    def zoom(self, steps: float) -> None:
        self._dist_target = max(self.min_distance,
                                min(self.max_distance, self._dist_target * (0.88 ** steps)))

    def pan(self, dx: float, dy: float) -> None:
        yaw = math.radians(self.yaw)
        right = Vec3(math.cos(yaw), math.sin(yaw), 0.0)
        forward = Vec3(-math.sin(yaw), math.cos(yaw), 0.0)
        speed = self.distance * 0.0016
        self._target -= right * (dx * speed * 900.0)
        self._target += forward * (dy * speed * 900.0)
        limit = 30.0
        self._target.x = max(-limit, min(limit, self._target.x))
        self._target.y = max(-limit, min(limit, self._target.y))

    PRESETS = {
        "overview": ((0.0, 0.0, 1.4), 42.0, -40.0, 36.0),
        "street": ((0.0, 0.0, 0.6), 16.0, -20.0, 18.0),
        "close": ((0.0, 0.0, 0.6), 22.0, -60.0, 28.0),
    }

    def preset(self, name: str) -> None:
        if name not in self.PRESETS:
            return
        target, distance, yaw, pitch = self.PRESETS[name]
        self.home = (Vec3(*target), distance, yaw, pitch)
        self._target = Vec3(*target)
        self._dist_target = distance
        self._yaw_target = yaw
        self._pitch_target = pitch

    def reset(self) -> None:
        target, distance, yaw, pitch = self.home
        self._target = Vec3(target)
        self._dist_target = distance
        self._yaw_target = yaw
        self._pitch_target = pitch

    def rotate_keys(self, yaw_delta: float, pitch_delta: float) -> None:
        self._yaw_target += yaw_delta
        self._pitch_target = max(6.0, min(84.0, self._pitch_target + pitch_delta))

    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        k = min(1.0, dt * 10.0)
        self.yaw += (self._yaw_target - self.yaw) * k
        self.pitch += (self._pitch_target - self.pitch) * k
        self.distance += (self._dist_target - self.distance) * k
        self.target += (self._target - self.target) * k
        self.apply()

    def apply(self) -> None:
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        horiz = math.cos(pitch) * self.distance
        pos = Point3(
            self.target.x + math.cos(yaw) * horiz,
            self.target.y + math.sin(yaw) * horiz,
            self.target.z + math.sin(pitch) * self.distance,
        )
        self.cam.setPos(pos)
        self.cam.lookAt(self.target)
