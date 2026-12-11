"""Regression tests for Phase 4.0 Isometric 2.5D city-builder renderer."""

from __future__ import annotations

from copy import deepcopy
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from ai.inference import predict_flood_depth
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.isometric_city_map import IsometricCityMapView
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from simulation.flood_engine import run_flood_simulation


def test_isometric_projection_inverse_mapping_across_zoom_and_pan() -> None:
    pygame.init()
    clear_font_cache()
    try:
        cs = CityState()
        mv = IsometricCityMapView(origin_x=12, origin_y=12, width=1000, height=676)

        # Verify exact projection formula matches documented spec at zoom 1.0
        ox, oy = mv.grid_origin
        for r in range(15):
            for c in range(15):
                px, py = mv.project(r + 0.5, c + 0.5)
                exp_x = ox + ((c + 0.5) - (r + 0.5)) * mv.tile_w / 2.0
                exp_y = oy + ((r + 0.5) + (c + 0.5)) * mv.tile_h / 2.0
                assert px == pytest.approx(exp_x)
                assert py == pytest.approx(exp_y)
                assert mv.tile_at_pos((int(round(px)), int(round(py)))) == (r, c)

        # Outside viewport returns None
        assert mv.tile_at_pos((2, 2)) is None

        # Inverse mapping holds after zooming in & panning onto central spire
        mv.focus_on_tile(7, 5, zoom=2.1)
        cx, cy = mv.project(7.5, 5.5)
        assert mv.tile_at_pos((int(round(cx)), int(round(cy)))) == (7, 5)
        # Adjacent tiles still map cleanly while visible
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = mv.project(7.5 + dr, 5.5 + dc)
            if mv.bounds.collidepoint((int(round(nx)), int(round(ny)))):
                assert mv.tile_at_pos((int(round(nx)), int(round(ny)))) == (7 + dr, 5 + dc)

        # Anchor-preserving zoom keeps fractional grid coordinate stationary under anchor
        anchor = (mv.bounds.x + 360, mv.bounds.y + 280)
        r_before, c_before = mv.unproject(*anchor)
        mv.set_zoom(2.6, anchor_pos=anchor)
        r_after, c_after = mv.unproject(*anchor)
        assert r_after == pytest.approx(r_before, abs=0.08)
        assert c_after == pytest.approx(c_before, abs=0.08)

        # Zoom clamping & reset
        mv.set_zoom(10.0)
        assert mv.zoom == pytest.approx(mv.MAX_ZOOM)
        mv.set_zoom(0.1)
        assert mv.zoom == pytest.approx(mv.MIN_ZOOM)
        mv.reset_camera()
        assert mv.zoom == pytest.approx(1.0)
        assert mv.pan_x == pytest.approx(0.0)
        assert mv.pan_y == pytest.approx(0.0)
    finally:
        clear_font_cache()
        pygame.quit()


def test_isometric_mouse_selection_drag_pan_and_shortcuts() -> None:
    pygame.init()
    clear_font_cache()
    try:
        cs = CityState()
        mv = IsometricCityMapView(origin_x=12, origin_y=12, width=1000, height=676)

        # Short left click selects exact underlying tile without moving camera
        tx, ty = mv.project(3.5, 9.5)
        pos = (int(round(tx)), int(round(ty)))
        mv.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}), cs)
        mv.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}), cs)
        assert cs.selected_tile == (3, 9)

        # Left-drag > 5px pans camera WITHOUT overriding selected tile
        p0 = mv.bounds.center
        p1 = (p0[0] + 45, p0[1] - 25)
        mv.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": p0}), cs)
        mv.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": p1, "rel": (45, -25), "buttons": (1, 0, 0)}), cs)
        mv.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": p1}), cs)
        assert cs.selected_tile == (3, 9)
        assert mv.pan_x == pytest.approx(45.0)
        assert mv.pan_y == pytest.approx(-25.0)

        # Keyboard zoom & grid shortcuts
        mv.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_EQUALS}), cs)
        assert mv.zoom > 1.0
        mv.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_0}), cs)
        assert mv.zoom == pytest.approx(1.0)
        init_grid = mv.show_grid
        mv.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g}), cs)
        assert mv.show_grid is (not init_grid)
    finally:
        clear_font_cache()
        pygame.quit()


def test_isometric_surface_caching_flood_rendering_and_non_mutation() -> None:
    pygame.init()
    clear_font_cache()
    surf = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        before_types = [[t.tile_type for t in row] for row in cs.grid]
        mv = IsometricCityMapView(origin_x=24, origin_y=78, tile_size=36)

        # Sentinel border pixels outside viewport must remain untouched even when zoomed/flooded
        surf.fill((123, 45, 67))
        mv.focus_on_tile(6, 7, zoom=2.4)
        mv.draw(surf, cs)
        assert surf.get_at((2, 2))[:3] == (123, 45, 67)
        assert surf.get_at((1200, 700))[:3] == (123, 45, 67)

        t_surf_1 = mv._terrain_surface
        assert t_surf_1 is not None
        assert mv._water_renderer.cached_surface is None

        # Steady second frame reuses terrain cache
        mv.update(0.05)
        mv.draw(surf, cs)
        assert mv._terrain_surface is t_surf_1

        # Dry sub-threshold matrix (< 0.12 m) caches None water surface
        mv.draw(surf, cs, water_matrix=np.full((15, 15), 0.08, dtype=np.float32))
        assert mv._water_renderer.cached_surface is None

        # Flooded 450 mm matrix builds continuous iso water surface without mutating inputs
        mv.reset_camera()
        sim_450 = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
        depth_450 = np.asarray(sim_450["final_depth_grid_m"], dtype=np.float32)
        depth_copy = depth_450.copy()
        mv.draw(surf, cs, water_matrix=depth_450)
        w_surf_1 = mv._water_renderer.cached_surface
        assert w_surf_1 is not None
        assert np.array_equal(depth_450, depth_copy)

        # Steady frame reuses water surface cache
        mv.update(0.05)
        mv.draw(surf, cs, water_matrix=depth_450)
        assert mv._water_renderer.cached_surface is w_surf_1

        # Deploying intervention updates terrain cache without corrupting simulation semantics
        specs = {s.id: s for s in load_interventions_config()}
        pond_plot = next(t for row in cs.grid[5:] for t in row if t.tile_type == "empty")
        assert apply_tile_intervention(cs, pond_plot.row, pond_plot.col, specs["build_retention_pond"])[0]
        pred = predict_flood_depth(cs, 450.0)
        mv.draw(surf, cs, heatmap_matrix=pred["risk_grid"], water_matrix=depth_450)
        assert mv._terrain_surface is not t_surf_1

        # Underlying Navapur simulation tile types untouched
        after_types = [[t.tile_type for t in row] for row in cs.grid]
        assert after_types == before_types
        assert sim_450["summary"]["flooded_tiles"] == 56
    finally:
        clear_font_cache()
        pygame.quit()
