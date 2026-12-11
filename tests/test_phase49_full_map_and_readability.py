"""Phase 4.9 automated tests: Full-Screen City Map Mode, Native Rendering, and UI Readability."""

from __future__ import annotations

from pathlib import Path
import re
import pygame

import game.preferences as prefs_mod
import game.settings as settings
from game.main import FloodlineGame
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)


def _click_button(btn) -> None:
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=btn.rect.center))
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=btn.rect.center))


def test_full_map_entry_exit_restores_camera_and_preserves_selection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "isometric")

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()

        # Select a tile and customize docked camera before expanding
        game.city_state.selected_tile = (6, 4)
        mv = game.prep_screen.map_view
        mv.set_zoom(1.45)
        mv.pan_by(18.0, -12.0)
        saved_bounds = mv.bounds.copy()
        saved_zoom = mv.zoom
        saved_pan = (mv.pan_x, mv.pan_y)
        orig_budget = game.city_state.budget_lakhs
        orig_rev = game.city_state.revision

        # Click Full Map expand button
        _click_button(mv.btn_expand)
        assert game.full_map.active is True
        assert game.full_map.source_screen_name == SCREEN_PREPARATION
        assert mv.bounds.width > saved_bounds.width + 400
        assert mv.bounds.height > saved_bounds.height + 50
        # Auto-fits full 15x15 city on entry
        assert abs(mv.zoom - 1.0) < 1e-6

        # Zoom to ~200% inside Full Map + click a tile using inverse projection
        mv.set_zoom(2.0)
        mv.pan_by(24.0, -14.0)
        game.update(0.05)
        game.draw()
        tx, ty = mv.project(7.5, 5.5)
        click_down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(tx), int(ty)))
        click_up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(int(tx), int(ty)))
        game.full_map.handle_event(click_down, game.full_map_nav)
        game.full_map.handle_event(click_up, game.full_map_nav)
        assert game.city_state.selected_tile == (7, 5)

        # Render with floating inspector active
        game.full_map.draw(surface, game.full_map_nav)

        # Exit via Escape key -> restores previous screen & docked camera, keeps selected_tile
        esc = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
        game.full_map.handle_event(esc, game.full_map_nav)
        assert game.full_map.active is False
        assert game.current_screen_id == SCREEN_PREPARATION
        assert mv.bounds == saved_bounds
        assert abs(mv.zoom - saved_zoom) < 1e-6
        assert abs(mv.pan_x - saved_pan[0]) < 1e-6
        assert abs(mv.pan_y - saved_pan[1]) < 1e-6
        assert game.city_state.selected_tile == (7, 5)
        assert game.city_state.budget_lakhs == orig_budget
        assert game.city_state.revision == orig_rev
    finally:
        clear_font_cache()
        pygame.quit()


def test_full_map_toolbar_toggles_and_screens_integration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "isometric")

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission(mission_id="mission_2")  # 450 mm Extreme Monsoon
        game.prep_screen.dismiss_briefing()

        # 1. AI Intelligence Centre Full Map + all toolbar toggles
        game.switch_screen(SCREEN_INTELLIGENCE)
        game.intelligence_screen.draw(surface)
        _click_button(game.intelligence_screen.map_view.btn_expand)
        assert game.full_map.active is True
        assert game.full_map.source_screen_name == SCREEN_INTELLIGENCE
        mv = game.intelligence_screen.map_view

        init_labels = mv.show_district_labels
        init_grid = mv.show_grid
        init_traffic = mv.traffic_enabled
        init_ambient = mv.env_animation_enabled
        init_weather = mv.weather_enabled

        _click_button(game.full_map.btn_zoom_in)
        assert mv.zoom > 1.05
        _click_button(game.full_map.btn_zoom_out)
        _click_button(game.full_map.btn_fit)
        assert abs(mv.zoom - 1.0) < 1e-6

        _click_button(game.full_map.btn_labels)
        _click_button(game.full_map.btn_grid)
        _click_button(game.full_map.btn_traffic)
        _click_button(game.full_map.btn_ambient)
        _click_button(game.full_map.btn_weather)
        assert mv.show_district_labels is (not init_labels)
        assert mv.show_grid is (not init_grid)
        assert mv.traffic_enabled is (not init_traffic)
        assert mv.env_animation_enabled is (not init_ambient)
        assert mv.weather_enabled is (not init_weather)

        game.full_map.draw(surface, game.full_map_nav)
        _click_button(game.full_map.btn_exit)
        assert game.full_map.active is False
        # Docked toggles restored upon exit
        assert mv.show_district_labels is init_labels
        assert mv.show_grid is init_grid

        # 2. What-If Original City vs Prepared City independent Full Map
        game.switch_screen(SCREEN_WHAT_IF)
        _click_button(game.what_if_screen.before_map.btn_expand)
        assert game.full_map.active is True
        assert game.full_map.source_label == "Original City"
        assert game.full_map.source_map_view is game.what_if_screen.before_map
        game.full_map.draw(surface, game.full_map_nav)
        _click_button(game.full_map.btn_exit)

        _click_button(game.what_if_screen.after_map.btn_expand)
        assert game.full_map.active is True
        assert game.full_map.source_label == "Prepared City"
        assert game.full_map.source_map_view is game.what_if_screen.after_map
        game.full_map.draw(surface, game.full_map_nav)
        _click_button(game.full_map.btn_exit)

        # 3. Storm Simulation Full Map preserves authoritative flood telemetry
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        for _ in range(18):
            game.storm_screen.update(0.5)
        pre_summary = dict(game.storm_screen.live_summary)
        _click_button(game.storm_screen.map_view.btn_expand)
        assert game.full_map.active is True
        assert game.full_map.source_screen_name == SCREEN_STORM
        game.full_map.draw(surface, game.full_map_nav)
        _click_button(game.full_map.btn_exit)
        assert game.storm_screen.live_summary["flooded_tiles"] == pre_summary["flooded_tiles"]
    finally:
        clear_font_cache()
        pygame.quit()


def test_intervention_placement_works_inside_full_map(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "isometric")

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()

        # Select Clean Drains (index 0) and enter Full Map
        game.interventions_panel.select_intervention_mode(0)
        assert game.interventions_panel.is_placement_mode() is True
        elig = [pos for pos, ok in game.interventions_panel.get_placement_eligibility_map().items() if ok]
        assert elig
        target_r, target_c = elig[0]
        start_budget = game.city_state.budget_lakhs

        _click_button(game.prep_screen.map_view.btn_expand)
        assert game.full_map.active is True
        mv = game.prep_screen.map_view
        px, py = mv.project(target_r + 0.5, target_c + 0.5)
        game.full_map.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(px), int(py))), game.full_map_nav)
        game.full_map.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(int(px), int(py))), game.full_map_nav)
        assert game.interventions_panel.has_open_modal() is True
        game.full_map.draw(surface, game.full_map_nav)

        _click_button(game.interventions_panel.btn_confirm_deploy)
        assert game.city_state.budget_lakhs < start_budget
        assert len(game.city_state.intervention_history) == 1
        assert game.full_map.active is True  # Remains cleanly in Full Map
    finally:
        clear_font_cache()
        pygame.quit()


def test_native_resolution_resizing_no_scaled_flag_and_font_hierarchy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")

    main_src = (Path(settings.PROJECT_ROOT) / "game" / "main.py").read_text(encoding="utf-8")
    assert "pygame.SCALED" not in main_src

    # Verify tiny 10px/11px text was eliminated from primary UI screens
    for rel in (
        "game/dashboard.py",
        "game/interventions_ui.py",
        "game/intelligence_centre.py",
        "game/what_if_screen.py",
        "game/storm_screen.py",
        "game/results_screen.py",
    ):
        txt = (Path(settings.PROJECT_ROOT) / rel).read_text(encoding="utf-8")
        assert re.search(r"get_font\(\s*(?:10|11)\b", txt) is None, f"Found sub-12px font in {rel}"

    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        small_w = game.prep_screen.map_view.bounds.width

        for win_sz in ((1440, 900), (1470, 956)):
            game.set_window_size(*win_sz)
            assert game.screen.get_size() == win_sz
            assert game.prep_screen.map_view.bounds.width > small_w
            for sid in (SCREEN_PREPARATION, SCREEN_INTELLIGENCE, SCREEN_WHAT_IF, SCREEN_STORM):
                game.switch_screen(sid)
                game.draw()
            game.switch_screen(SCREEN_STORM)
            game.storm_screen.start_storm()
            for _ in range(18):
                game.storm_screen.update(0.5)
            game.city_state.storm_results = game.storm_screen.sim_data["summary"]
            game.switch_screen(SCREEN_RESULTS)
            game.draw()
    finally:
        clear_font_cache()
        pygame.quit()


def test_orthographic_fallback_supports_full_map_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", "orthographic")

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        assert game.map_renderer_mode == "orthographic"
        mv = game.prep_screen.map_view
        saved_bounds = mv.bounds.copy()
        _click_button(mv.btn_expand)
        assert game.full_map.active is True
        assert mv.bounds.width > saved_bounds.width + 400
        # Click tile via orthographic tile_rect inside Full Map
        cx, cy = mv.tile_rect(5, 6).center
        game.full_map.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(cx, cy)), game.full_map_nav)
        game.full_map.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(cx, cy)), game.full_map_nav)
        assert game.city_state.selected_tile == (5, 6)
        game.full_map.draw(surface, game.full_map_nav)
        _click_button(game.full_map.btn_exit)
        assert game.full_map.active is False
        assert mv.bounds == saved_bounds
        assert game.city_state.selected_tile == (5, 6)
    finally:
        clear_font_cache()
        pygame.quit()
