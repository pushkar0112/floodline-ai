"""Phase 4.2 regression tests for controlled isometric renderer integration."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from ai.predictor_router import MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2
from game.city_map import CityMapView
from game.interventions_ui import load_interventions_config
from game.isometric_city_map import IsometricCityMapView
from game.main import FloodlineGame
from game.map_renderer import (
    MAP_RENDERER_ISOMETRIC,
    MAP_RENDERER_ORTHOGRAPHIC,
    get_configured_map_renderer,
    validate_map_renderer_mode,
)
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)


def _click_at(screen, pos: tuple[int, int]) -> None:
    screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}))


def test_renderer_selection_and_orthographic_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLOODLINE_MAP_RENDERER", raising=False)
    assert get_configured_map_renderer() == MAP_RENDERER_ISOMETRIC

    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "orthographic")
    assert get_configured_map_renderer() == MAP_RENDERER_ORTHOGRAPHIC
    assert validate_map_renderer_mode("isometric") == MAP_RENDERER_ISOMETRIC
    with pytest.raises(ValueError):
        validate_map_renderer_mode("voxel_3d")

    # Orthographic fallback instantiates CityMapView everywhere
    g_ortho = FloodlineGame(headless=True)
    try:
        assert g_ortho.map_renderer_mode == MAP_RENDERER_ORTHOGRAPHIC
        assert isinstance(g_ortho.prep_screen.map_view, CityMapView)
        assert isinstance(g_ortho.intelligence_screen.map_view, CityMapView)
        assert isinstance(g_ortho.what_if_screen.before_map, CityMapView)
        assert isinstance(g_ortho.what_if_screen.after_map, CityMapView)
        assert isinstance(g_ortho.storm_screen.map_view, CityMapView)
        g_ortho.start_new_mission()
        g_ortho.prep_screen.dismiss_briefing()
        g_ortho.update(0.016)
        g_ortho.draw()
    finally:
        clear_font_cache()
        pygame.quit()

    # Isometric mode instantiates IsometricCityMapView everywhere
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "isometric")
    g_iso = FloodlineGame(headless=True)
    try:
        assert g_iso.map_renderer_mode == MAP_RENDERER_ISOMETRIC
        assert isinstance(g_iso.prep_screen.map_view, IsometricCityMapView)
        assert isinstance(g_iso.intelligence_screen.map_view, IsometricCityMapView)
        assert isinstance(g_iso.what_if_screen.before_map, IsometricCityMapView)
        assert isinstance(g_iso.what_if_screen.after_map, IsometricCityMapView)
        assert isinstance(g_iso.storm_screen.map_view, IsometricCityMapView)
    finally:
        clear_font_cache()
        pygame.quit()


def test_isometric_screens_click_selection_zoom_pan_and_intervention_targeting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "isometric")
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        prep = game.prep_screen
        mv = prep.map_view
        assert isinstance(mv, IsometricCityMapView)

        # Zoom & pan, then click an underlying residential building (8, 5)
        mv.focus_on_tile(8, 5, zoom=1.8)
        px, py = mv.project(8.5, 5.5)
        _click_at(prep, (int(round(px)), int(round(py))))
        assert game.city_state.selected_tile == (8, 5)
        assert prep.city_state.get_selected_tile().tile_type == "residential"

        # Deploy intervention onto selected building tile via UI trigger -> budget deducts & history records (8, 5)
        specs = {s.id: s for s in load_interventions_config()}
        cost_reloc = specs["relocate_residents"].cost_lakhs
        before_budget = game.city_state.budget_lakhs
        ok, _ = game.interventions_panel.trigger_intervention(3)
        assert ok is True
        assert game.city_state.grid[8][5].residents_relocated is True
        assert game.city_state.budget_lakhs == before_budget - cost_reloc

        # Deploy retention pond after selecting an empty plot via inverse projection
        empty = next(t for row in game.city_state.grid[5:] for t in row if t.tile_type == "empty")
        mv.focus_on_tile(empty.row, empty.col, zoom=2.0)
        ex, ey = mv.project(empty.row + 0.5, empty.col + 0.5)
        _click_at(prep, (int(round(ex)), int(round(ey))))
        assert game.city_state.selected_tile == (empty.row, empty.col)
        ok_pond, _ = game.interventions_panel.trigger_intervention(1)
        assert ok_pond is True
        assert game.city_state.grid[empty.row][empty.col].has_retention_pond is True

        # Grid toggle key updates button & map_view cleanly (no double toggle)
        init_grid = mv.show_grid
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g}))
        assert mv.show_grid is (not init_grid)

        # Draw all integrated screens cleanly in isometric mode
        for sid in (SCREEN_PREPARATION, SCREEN_INTELLIGENCE, SCREEN_WHAT_IF, SCREEN_STORM, SCREEN_RESULTS):
            game.switch_screen(sid)
            game.update(0.05)
            game.draw()
    finally:
        clear_font_cache()
        pygame.quit()


def test_isometric_storm_outcomes_what_if_model_selector_and_save_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_path = tmp_path / "iso_mission.json"
    monkeypatch.setattr("game.game_state.SAVE_FILE", save_path)
    monkeypatch.setattr("game.settings.SAVE_FILE", save_path)

    # Compare authoritative 100..600 mm outcomes under isometric vs orthographic modes
    iso_results: dict[float, dict[str, int]] = {}
    ortho_results: dict[float, dict[str, int]] = {}

    for mode_name, store in (
        (MAP_RENDERER_ISOMETRIC, iso_results),
        (MAP_RENDERER_ORTHOGRAPHIC, ortho_results),
    ):
        monkeypatch.setenv("FLOODLINE_MAP_RENDERER", mode_name)
        g = FloodlineGame(headless=True)
        try:
            for rain in (100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
                g.start_new_mission()
                g.prep_screen.dismiss_briefing()
                g.city_state.set_rainfall(rain)
                g.switch_screen(SCREEN_STORM)
                g.storm_screen.start_storm()
                for _ in range(15):
                    g.storm_screen.update(0.65)
                g.draw()
                sr = g.city_state.storm_results
                store[rain] = {
                    "flooded_tiles": sr["flooded_tiles"],
                    "flooded_roads": sr["flooded_roads"],
                    "flooded_buildings": sr["flooded_buildings"],
                    "households_affected": sr["households_affected"],
                    "resilience_score": sr["resilience_score"],
                }
                if mode_name == MAP_RENDERER_ISOMETRIC:
                    assert isinstance(g.storm_screen.map_view, IsometricCityMapView)
                    assert g.storm_screen.map_view._water_renderer.cached_surface is not None

            # Verify leaving storm resets transient tile water_depth_m so What-If does not double-count
            g.switch_screen(SCREEN_WHAT_IF)
            g.what_if_screen.ensure_fresh()
            g.draw()
            assert max(t.water_depth_m for row in g.city_state.grid for t in row) == 0.0
            assert g.what_if_screen.comparison["baseline_mean_depth_m"] == pytest.approx(
                g.what_if_screen.comparison["prepared_mean_depth_m"]
            )
            assert g.what_if_screen.comparison["baseline_households_affected"] == (
                g.what_if_screen.comparison["prepared_households_affected"]
            )

            # Verify all 3 model modes remain preserved cleanly in Intelligence Centre
            g.switch_screen(SCREEN_INTELLIGENCE)
            for mm in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
                g.intelligence_screen.select_model_mode(mm)
                g.intelligence_screen.update(0.05)
                g.draw()
                assert g.intelligence_screen.prediction is not None

            if mode_name == MAP_RENDERER_ISOMETRIC:
                g.save_mission()
        finally:
            clear_font_cache()
            pygame.quit()

    assert iso_results == ortho_results
    assert iso_results[450.0]["flooded_tiles"] == 56
    assert iso_results[450.0]["flooded_roads"] == 23
    assert iso_results[450.0]["flooded_buildings"] == 20

    # Save/load compatibility across renderer modes (orthographic can load mission saved in isometric)
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ORTHOGRAPHIC)
    g_resume = FloodlineGame(headless=True)
    try:
        g_resume.continue_mission()
        assert g_resume.city_state.rainfall_mm == pytest.approx(600.0)
        assert g_resume.city_state.alert_level == "CRITICAL"
    finally:
        clear_font_cache()
        pygame.quit()
