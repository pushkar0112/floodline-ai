"""Regression tests for Phase 3.9 continuous floodwater surface visualization."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from game.city_map import CityMapView
from game.game_state import CityState
from game.main import FloodlineGame
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from game.water_renderer import prepare_visual_depth_grid
from simulation.flood_engine import DRY_DEPTH_THRESHOLD_M, run_flood_simulation


def test_continuous_water_surface_cache_reuse_dry_skip_and_non_mutation() -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        mv = CityMapView(origin_x=24, origin_y=114, tile_size=34)

        # Dry city renders zero flood overlay and caches None
        dry = np.zeros((15, 15), dtype=np.float32)
        mv.draw(surface, cs, water_matrix=dry)
        assert mv._water_renderer.cached_surface is None

        # Sub-threshold (< 0.12 m) moisture also renders no water overlay
        damp = np.full((15, 15), 0.08, dtype=np.float32)
        mv.draw(surface, cs, water_matrix=damp)
        assert mv._water_renderer.cached_surface is None

        # Flooded 450 mm simulation builds continuous cached water surface
        sim = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
        depth_arr = np.asarray(sim["final_depth_grid_m"], dtype=np.float32)
        depth_before = depth_arr.copy()
        mv.draw(surface, cs, water_matrix=depth_arr)
        surf_1 = mv._water_renderer.cached_surface
        assert surf_1 is not None
        assert surf_1.get_size() == (mv.grid_px, mv.grid_px)
        # Water renderer must never mutate the simulator matrix
        assert np.array_equal(depth_arr, depth_before)

        # Steady frame with unchanged depth matrix reuses the exact cached Surface
        mv.update(0.1)
        mv.draw(surface, cs, water_matrix=depth_arr)
        assert mv._water_renderer.cached_surface is surf_1

        # Changing depth matrix invalidates and rebuilds cleanly
        sim_600 = run_flood_simulation(cs, rainfall_mm=600.0, steps=12)
        mv.draw(surface, cs, water_matrix=sim_600["final_depth_grid_m"])
        assert mv._water_renderer.cached_surface is not None
        assert mv._water_renderer.cached_surface is not surf_1
    finally:
        clear_font_cache()
        pygame.quit()


def test_depth_intensity_shorelines_canal_overflow_and_bridge_dryness() -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        mv = CityMapView(origin_x=24, origin_y=114, tile_size=34)

        # Prepare base surface & masks first
        mv.draw(surface, cs)

        # Adjacent flooded land enables localized canal overflow; dry banks stay 0.0 m
        sim_300 = run_flood_simulation(cs, rainfall_mm=300.0, steps=12)
        raw_300 = np.asarray(sim_300["final_depth_grid_m"], dtype=np.float32)
        vis_300 = prepare_visual_depth_grid(raw_300, cs)
        for r in range(15):
            for c in range(15):
                if cs.grid[r][c].tile_type != "water":
                    assert vis_300[r, c] == pytest.approx(raw_300[r, c])
                else:
                    adj = [
                        float(raw_300[nr, nc])
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        for nr, nc in ((r + dr, c + dc),)
                        if 0 <= nr < 15 and 0 <= nc < 15 and cs.grid[nr][nc].tile_type != "water"
                    ]
                    if max(adj, default=0.0) >= DRY_DEPTH_THRESHOLD_M:
                        assert vis_300[r, c] == pytest.approx(max(adj))
                    else:
                        assert vis_300[r, c] == pytest.approx(0.0)

        # Render 145 vs 450 vs 600 and verify opacity increases with depth
        alpha_means: list[float] = []
        for rain in (145.0, 450.0, 600.0):
            sim = run_flood_simulation(cs, rainfall_mm=rain, steps=12)
            mv.draw(surface, cs, water_matrix=sim["final_depth_grid_m"])
            ws = mv._water_renderer.cached_surface
            assert ws is not None
            alpha_arr = pygame.surfarray.array_alpha(ws).T
            alpha_means.append(float(alpha_arr.mean()))

            # Bridge deck pixels stay free of water at 145 mm and 450 mm (< 1.05 m)
            if rain <= 450.0 and mv._bridge_mask is not None:
                assert int(alpha_arr[mv._bridge_mask].max()) == 0

        assert alpha_means[0] < alpha_means[1] < alpha_means[2]
    finally:
        clear_font_cache()
        pygame.quit()


def test_simulator_metrics_unchanged_across_all_presets_with_new_renderer() -> None:
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        for rain, exp in [
            (100.0, {"flooded_tiles": 0, "flooded_roads": 0, "flooded_buildings": 0}),
            (145.0, {"flooded_tiles": 0, "flooded_roads": 0, "flooded_buildings": 0}),
            (195.0, {"flooded_tiles": 0, "flooded_roads": 0, "flooded_buildings": 0}),
            (300.0, {"flooded_tiles": 13, "flooded_roads": 6, "flooded_buildings": 6}),
            (450.0, {"flooded_tiles": 56, "flooded_roads": 23, "flooded_buildings": 20}),
            (600.0, {"flooded_tiles": 98, "flooded_roads": 36, "flooded_buildings": 33}),
        ]:
            game.start_new_mission()
            game.city_state.set_rainfall(rain)
            game.storm_screen.start_storm()
            for _ in range(15):
                game.storm_screen.update(0.65)
            game.storm_screen.draw(surface)

            s = game.city_state.storm_results
            assert s["flooded_tiles"] == exp["flooded_tiles"]
            assert s["flooded_roads"] == exp["flooded_roads"]
            assert s["flooded_buildings"] == exp["flooded_buildings"]
            if rain == 450.0:
                peak_land = max(float(v["max_depth_m"]) for v in s["district_metrics"].values())
                assert peak_land == pytest.approx(0.81, abs=0.01)
    finally:
        clear_font_cache()
        pygame.quit()
