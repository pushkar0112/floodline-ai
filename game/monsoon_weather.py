"""Phase 4.4 Dynamic Monsoon Weather Overlay for FLOODLINE AI.

Renders severity-calibrated rainfall, wind slant, atmospheric squall tint, and
occasional extreme-storm lightning flashes strictly over the city map viewport
without modifying simulation inputs, CityState, or numerical outputs.
"""

from __future__ import annotations

import math
from typing import Optional
import pygame


class MonsoonWeatherOverlay:
    """Visual monsoon rain, wind-gust slant, and storm-tier lightning overlay."""

    def __init__(self, drop_count: int = 180) -> None:
        self.enabled: bool = True
        self._time: float = 0.0
        self._layer_surface: Optional[pygame.Surface] = None
        # Deterministic drop seeds: (x_seed, y_seed, speed, layer_depth)
        self._drops: list[tuple[int, int, float, int]] = [
            ((i * 79) % 1024, (i * 151) % 768, 290.0 + (i % 7) * 52.0, i % 3)
            for i in range(drop_count)
        ]

    def update(self, dt: float, *, paused: bool = False) -> None:
        """Advance weather animation time unless paused or disabled."""
        if not self.enabled or paused or dt <= 0.0:
            return
        self._time += min(dt, 0.15)

    def _get_surface(self, width: int, height: int) -> pygame.Surface:
        if self._layer_surface is None or self._layer_surface.get_size() != (width, height):
            self._layer_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        return self._layer_surface

    def draw(
        self,
        surface: pygame.Surface,
        viewport: pygame.Rect,
        *,
        rainfall_mm: float,
        progress: float = 1.0,
        active: bool = True,
    ) -> None:
        """Render weather effects clipped inside `viewport` while keeping city legible."""
        if not self.enabled or not active or viewport.width <= 0 or viewport.height <= 0:
            return

        rain_norm = max(0.0, min(1.0, float(rainfall_mm) / 600.0))
        prog = max(0.0, min(1.0, float(progress)))
        severity = min(1.0, 0.25 + 0.55 * rain_norm + 0.25 * prog)

        layer = self._get_surface(viewport.width, viewport.height)
        layer.fill((0, 0, 0, 0))

        # Subtle overcast squall tint keeping streets & rooftops crisp
        overcast_alpha = int(10 + 26 * rain_norm * (0.4 + 0.6 * prog))
        layer.fill((10, 20, 42, overcast_alpha))

        # Occasional lightning flash in Extreme / Catastrophic storms (>= 375 mm)
        if rainfall_mm >= 375.0 and prog >= 0.22:
            cycle = self._time % 3.6
            if 0.0 <= cycle <= 0.18:
                flash_strength = math.sin((cycle / 0.18) * math.pi)
                flash_alpha = int(48 * flash_strength * min(1.0, rainfall_mm / 550.0))
                if flash_alpha > 0:
                    layer.fill((214, 232, 255, flash_alpha))

        # Multi-depth wind-slanted rain streaks scaled by rainfall severity
        active_cnt = max(28, int(34 + (len(self._drops) - 34) * severity))
        wind_slant = -4.0 - 5.5 * rain_norm - math.sin(self._time * 0.9) * 1.4
        streak_len = 11.0 + 9.0 * rain_norm
        spd_mult = 0.72 + 0.68 * severity
        w, h = viewport.width, viewport.height

        for x0, y0, spd, depth in self._drops[:active_cnt]:
            scale = 0.75 + 0.20 * depth
            dx_total = self._time * spd * spd_mult * (-wind_slant / streak_len) * scale
            dy_total = self._time * spd * spd_mult * scale
            rx = int((x0 + dx_total) % w)
            ry = int((y0 + dy_total) % h)
            alpha = int(68 + 26 * depth + 55 * severity)
            alpha = min(215, alpha)
            ex = int(round(rx + wind_slant * scale))
            ey = int(round(ry + streak_len * scale))
            pygame.draw.line(layer, (166, 214, 254, alpha), (rx, ry), (ex, ey), 1)

        surface.blit(layer, viewport.topleft)
