"""Phase 4.4 regression tests for animated living city traffic, water, and monsoon weather."""

from __future__ import annotations

from copy import deepcopy
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from ai.predictor_router import MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2
from game.city_traffic import (
    MAX_ACTIVE_VEHICLES,
    TRAFFIC_SLOW_DEPTH_M,
    TRAFFIC_STOP_DEPTH_M,
    CityTrafficManager,
    extract_deterministic_routes,
    is_drivable_tile,
)
from game.game_state import CityState
from game.isometric_city_map import IsometricCityMapView
from game.main import FloodlineGame
from game.map_renderer import MAP_RENDERER_ISOMETRIC, MAP_RENDERER_ORTHOGRAPHIC
from game.monsoon_weather import MonsoonWeatherOverlay
from game.settings import SCREEN_INTELLIGENCE, SCREEN_STORM, clear_font_cache
from simulation.flood_engine import run_flood_simulation


def _click(target, pos: tuple[int, int]) -> None:
    target.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    target.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}))


def test_deterministic_routes_stay_on_drivable_network_and_dt_independent() -> None:
    cs = CityState()
    routes = extract_deterministic_routes(cs.grid)
    assert len(routes) >= 5

    for pts, closed in routes:
        assert len(pts) >= 2
        for r, c in pts:
            assert is_drivable_tile(cs.grid, r, c) is True
            assert cs.grid[r][c].tile_type != "residential"
            assert cs.grid[r][c].tile_type != "park"
            assert cs.grid[r][c].tile_type != "empty"
        limit = len(pts) if closed else len(pts) - 1
        for i in range(limit):
            r0, c0 = pts[i]
            r1, c1 = pts[(i + 1) % len(pts)]
            assert abs(r1 - r0) + abs(c1 - c0) == 1

    # Compare 1x dt=0.12 against 4x dt=0.03 steps for frame-rate independence
    mgr_a = CityTrafficManager(cs)
    mgr_b = CityTrafficManager(cs)
    assert 1 <= len(mgr_a.vehicles) <= MAX_ACTIVE_VEHICLES

    mgr_a.update(0.12, cs)
    for _ in range(4):
        mgr_b.update(0.03, cs)

    for va, vb in zip(mgr_a.vehicles, mgr_b.vehicles):
        pa = va.current_grid_pos()
        pb = vb.current_grid_pos()
        assert pa[0] == pytest.approx(pb[0], abs=1e-4)
        assert pa[1] == pytest.approx(pb[1], abs=1e-4)

    # Pausing stops all vehicle progression
    snap = [v.current_grid_pos() for v in mgr_a.vehicles]
    mgr_a.paused = True
    mgr_a.update(0.5, cs)
    assert [v.current_grid_pos() for v in mgr_a.vehicles] == snap


def test_flood_aware_traffic_slows_stops_and_resumes_without_mutation() -> None:
    cs = CityState()
    before_grid = deepcopy(cs.grid)
    mgr = CityTrafficManager(cs)
    v0 = mgr.vehicles[0]

    # 1. Dry (< 0.12 m): normal cruise
    dry = np.zeros((15, 15), dtype=np.float32)
    dry_copy = dry.copy()
    mgr.update(0.05, cs, dry)
    assert v0.stopped_for_flood is False
    assert v0.slowed_for_flood is False
    assert v0.current_speed == pytest.approx(v0.base_speed)
    assert np.array_equal(dry, dry_copy)

    # 2. Shallow water (0.25 m) on vehicle tile slows traffic smoothly
    cur_r, cur_c = v0.current_tile()
    shallow = np.zeros((15, 15), dtype=np.float32)
    shallow[cur_r, cur_c] = TRAFFIC_SLOW_DEPTH_M + 0.10
    mgr.update(0.05, cs, shallow)
    assert v0.slowed_for_flood is True
    assert v0.stopped_for_flood is False
    assert v0.current_speed == pytest.approx(v0.base_speed * 0.42)

    # 3. Unsafe flood depth (>= 0.45 m) on next tile ahead halts vehicle safely
    nxt_r, nxt_c = v0.next_tile()
    deep = np.zeros((15, 15), dtype=np.float32)
    deep[nxt_r, nxt_c] = TRAFFIC_STOP_DEPTH_M + 0.05
    pos_stopped_before = v0.current_grid_pos()
    mgr.update(0.10, cs, deep)
    assert v0.stopped_for_flood is True
    assert v0.current_speed == pytest.approx(0.0)
    assert v0.current_grid_pos() == pos_stopped_before

    # 4. Restoring dry road resumes movement automatically
    mgr.update(0.08, cs, None)
    assert v0.stopped_for_flood is False
    assert v0.current_speed == pytest.approx(v0.base_speed)
    assert v0.current_grid_pos() != pos_stopped_before

    # Traffic never mutates CityState tiles
    assert [[t.to_dict() for t in row] for row in cs.grid] == [
        [t.to_dict() for t in row] for row in before_grid
    ]


def test_living_city_controls_weather_scaling_and_full_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ISOMETRIC)
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        mv = game.prep_screen.map_view
        assert isinstance(mv, IsometricCityMapView)
        assert mv.btn_toggle_traffic is not None
        assert mv.btn_toggle_env is not None
        assert mv.btn_toggle_weather is not None

        prev_sel = game.city_state.selected_tile
        prev_rev = game.city_state.revision

        # Toggling Traffic / Ambient / Weather pills does not select tiles or mutate CityState
        _click(game.prep_screen, mv.btn_toggle_traffic.rect.center)
        assert mv.traffic_enabled is False
        _click(game.prep_screen, mv.btn_toggle_traffic.rect.center)
        assert mv.traffic_enabled is True

        _click(game.prep_screen, mv.btn_toggle_env.rect.center)
        assert mv.env_animation_enabled is False
        _click(game.prep_screen, mv.btn_toggle_env.rect.center)
        assert mv.env_animation_enabled is True

        _click(game.prep_screen, mv.btn_toggle_weather.rect.center)
        assert mv.weather_enabled is False
        assert game.city_state.selected_tile == prev_sel
        assert game.city_state.revision == prev_rev

        # Dynamic weather scales with rainfall presets and freezes on pause without mutating sim
        weather = MonsoonWeatherOverlay()
        weather.update(0.10, paused=True)
        assert weather._time == 0.0
        weather.update(0.10, paused=False)
        assert weather._time == pytest.approx(0.10)
        surf = pygame.Surface((510, 510), pygame.SRCALPHA)
        weather.draw(surf, pygame.Rect(0, 0, 510, 510), rainfall_mm=600.0, progress=0.8)
        weather.enabled = False
        weather.draw(surf, pygame.Rect(0, 0, 510, 510), rainfall_mm=600.0, progress=0.8)

        # Verify Storm screen preserves 450 mm authoritative simulator metrics with living city active
        game.city_state.set_rainfall(450.0)
        sim_ref = run_flood_simulation(game.city_state, rainfall_mm=450.0, steps=12)
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        for _ in range(15):
            game.storm_screen.update(0.65)
        game.draw()
        assert game.city_state.storm_results["flooded_tiles"] == sim_ref["summary"]["flooded_tiles"] == 56
        assert game.city_state.storm_results["flooded_roads"] == 23
        assert game.city_state.storm_results["flooded_buildings"] == 20

        # Intelligence Centre & all 3 predictor modes stay functional
        game.switch_screen(SCREEN_INTELLIGENCE)
        for mm in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
            game.intelligence_screen.select_model_mode(mm)
            game.intelligence_screen.update(0.05)
            game.draw()
    finally:
        clear_font_cache()
        pygame.quit()
