"""Shared city map renderer selector for FLOODLINE AI (Phase 4.2).

Supports two reversible map presentation backends selected via:
    FLOODLINE_MAP_RENDERER=isometric|orthographic

Both `IsometricCityMapView` and `CityMapView` expose an identical rendering and
picking interface (`bounds`, `tile_at_pos`, `tile_rect`, `show_grid`, `toggle_grid`,
`handle_event`, `update`, `draw`) and read `CityState` / `water_matrix` strictly
read-only without altering simulation, AI inference, or mission saves.
"""

from __future__ import annotations

import os
from typing import Optional, Union

from game.city_map import CityMapView
from game.isometric_city_map import IsometricCityMapView

MAP_RENDERER_ORTHOGRAPHIC = "orthographic"
MAP_RENDERER_ISOMETRIC = "isometric"
VALID_MAP_RENDERERS = (MAP_RENDERER_ORTHOGRAPHIC, MAP_RENDERER_ISOMETRIC)
DEFAULT_MAP_RENDERER = MAP_RENDERER_ISOMETRIC

MapView = Union[IsometricCityMapView, CityMapView]


def validate_map_renderer_mode(mode: Optional[str]) -> str:
    """Validate requested map renderer mode, raising ValueError on unsupported values."""
    normalized = (mode or DEFAULT_MAP_RENDERER).strip().lower()
    if normalized not in VALID_MAP_RENDERERS:
        raise ValueError(
            f"Unsupported map renderer mode {mode!r}; expected one of {VALID_MAP_RENDERERS}"
        )
    return normalized


def get_configured_map_renderer(default: Optional[str] = None) -> str:
    """Resolve active map renderer from env var or saved preferences with safe fallback."""
    raw = os.environ.get("FLOODLINE_MAP_RENDERER", "").strip().lower()
    if raw in VALID_MAP_RENDERERS:
        return raw
    if default is not None:
        return validate_map_renderer_mode(default)
    try:
        from game.preferences import UserPreferences

        prefs = UserPreferences.load()
        if prefs.map_renderer in VALID_MAP_RENDERERS:
            return prefs.map_renderer
    except Exception:
        pass
    return DEFAULT_MAP_RENDERER


def create_map_view(
    origin_x: int,
    origin_y: int,
    tile_size: int = 36,
    *,
    mode: Optional[str] = None,
    show_grid: bool = True,
    width: Optional[int] = None,
    height: Optional[int] = None,
    on_expand: Optional[object] = None,
) -> MapView:
    """Instantiate either IsometricCityMapView or orthographic CityMapView."""
    resolved = validate_map_renderer_mode(mode) if mode is not None else get_configured_map_renderer()
    if resolved == MAP_RENDERER_ISOMETRIC:
        view: MapView = IsometricCityMapView(
            origin_x=origin_x,
            origin_y=origin_y,
            tile_size=tile_size,
            width=width,
            height=height,
            on_expand=on_expand,
        )
        view.show_grid = show_grid
        return view
    view = CityMapView(
        origin_x=origin_x,
        origin_y=origin_y,
        tile_size=tile_size,
        width=width,
        height=height,
        on_expand=on_expand,
    )
    view.show_grid = show_grid
    return view
