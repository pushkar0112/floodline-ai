"""Visual transformation regression tests for top-down orthographic CityMapView."""

from __future__ import annotations

from copy import deepcopy
import pygame

from game.city_map import (
    DISTRICT_ACCENTS,
    TILE_BASE_COLORS,
    CityMapView,
    _is_bridge_tile,
)
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from simulation.flood_engine import run_flood_simulation


def test_city_map_hitboxes_grid_toggle_and_bridge_topology() -> None:
    pygame.init()
    clear_font_cache()
    try:
        cs = CityState()
        for tile_sz in (36, 34, 17):
            mv = CityMapView(origin_x=24, origin_y=78, tile_size=tile_sz)
            for r in range(15):
                for c in range(15):
                    center = mv.tile_rect(r, c).center
                    assert mv.tile_at_pos(center) == (r, c)
            assert mv.tile_at_pos((20, 70)) is None

        # Bridges only exist where actual roads cross water, never between drains
        assert _is_bridge_tile(cs.grid, 3, 6) == (True, "ew")
        assert _is_bridge_tile(cs.grid, 6, 7) == (True, "ew")
        assert _is_bridge_tile(cs.grid, 11, 8) == (True, "ew")
        assert _is_bridge_tile(cs.grid, 7, 7)[0] is False
        assert _is_bridge_tile(cs.grid, 5, 8)[0] is False

        assert set(TILE_BASE_COLORS.keys()) == {"residential", "road", "park", "drainage", "empty", "water"}
        assert set(DISTRICT_ACCENTS.keys()) == {"NORTH", "CENTRAL", "SOUTH"}
    finally:
        clear_font_cache()
        pygame.quit()


def test_cached_city_surface_reuse_invalidation_and_non_mutation() -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        before_grid = deepcopy(cs.grid)
        mv = CityMapView(origin_x=24, origin_y=78, tile_size=36)

        mv.draw(surface, cs)
        cached_1 = mv._cached_base_surface
        assert cached_1 is not None

        # Steady second frame reuses the exact cached Surface without re-rendering city terrain
        mv.draw(surface, cs)
        assert mv._cached_base_surface is cached_1

        # Deploying an intervention invalidates and rebuilds cache immediately
        specs = {s.id: s for s in load_interventions_config()}
        empty = next(t for row in cs.grid[5:] for t in row if t.tile_type == "empty")
        assert apply_tile_intervention(cs, empty.row, empty.col, specs["build_retention_pond"])[0]
        mv.draw(surface, cs)
        assert mv._cached_base_surface is not cached_1

        # Rendering simulator water overlay never mutates CityState tile types
        pre_types = [[t.tile_type for t in row] for row in cs.grid]
        sim = run_flood_simulation(cs, rainfall_mm=300.0, steps=12)
        mv.draw(surface, cs, water_matrix=sim["final_depth_grid_m"])
        post_types = [[t.tile_type for t in row] for row in cs.grid]
        assert post_types == pre_types
        assert cs.grid[0][0].tile_type == before_grid[0][0].tile_type
    finally:
        clear_font_cache()
        pygame.quit()


def test_dashboard_grid_toggle_shortcut_and_key_navigation() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        prep = game.prep_screen
        initial = prep.map_view.show_grid

        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g}))
        assert prep.map_view.show_grid is (not initial)
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g}))
        assert prep.map_view.show_grid is initial

        game.update(0.016)
        game.draw()
    finally:
        clear_font_cache()
        pygame.quit()
