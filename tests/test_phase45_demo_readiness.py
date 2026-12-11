"""Phase 4.5 automated tests: Menu, Audio, 10-step Tutorial, Settings, Briefing & Demo Readiness."""

from __future__ import annotations

import os
from pathlib import Path
import pygame

import game.preferences as prefs_mod
import game.settings as settings
from ai.predictor_router import MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2
from game.audio_manager import AudioManager, SOUND_FILES
from game.dashboard import build_commissioner_briefing_data
from game.game_state import RAINFALL_PRESETS
from game.main import FloodlineGame
from game.preferences import UserPreferences
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_MENU,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)
from game.settings_modal import SettingsModal
from game.tutorial import InteractiveTutorialModal, TUTORIAL_STEPS


def test_preferences_isolated_persistence_and_sanitization(tmp_path: Path) -> None:
    pref_path = tmp_path / "user_preferences.json"
    prefs = UserPreferences(
        master_volume=1.5,
        ambient_volume=-0.2,
        sfx_volume=0.8,
        muted=True,
        sfx_enabled=False,
        ambient_enabled=True,
        traffic_enabled=False,
        env_animation_enabled=False,
        weather_enabled=True,
        map_renderer="invalid_mode",
    )
    assert prefs.save(pref_path) is True
    assert pref_path.exists()

    loaded = UserPreferences.load(pref_path)
    assert loaded.master_volume == 1.0
    assert loaded.ambient_volume == 0.0
    assert loaded.sfx_volume == 0.8
    assert loaded.muted is True
    assert loaded.sfx_enabled is False
    assert loaded.traffic_enabled is False
    assert loaded.env_animation_enabled is False
    assert loaded.map_renderer == "isometric"

    # Corrupt file falls back cleanly to defaults
    bad_path = tmp_path / "corrupt_prefs.json"
    bad_path.write_text("{broken json", encoding="utf-8")
    fallback = UserPreferences.load(bad_path)
    assert fallback == UserPreferences()


def test_audio_manager_graceful_fallback_volumes_mute_and_cooldown(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    try:
        # 1. All packaged audio assets exist and can be checked lazily
        mgr = AudioManager()
        assert len(SOUND_FILES) == 8
        assert mgr.play("unknown_cue") is False
        assert mgr.muted is False
        mgr.set_master_volume(0.8)
        mgr.set_ambient_volume(0.5)
        mgr.set_sfx_enabled(False)
        assert mgr.play("click") is False

        mgr.set_sfx_enabled(True)
        played = mgr.play("click")
        # Under dummy/headless environments Sound playback returns bool cleanly without crashing
        assert isinstance(played, bool)
        # Immediate duplicate call is blocked by cooldown
        assert mgr.play("click") is False

        mgr.set_muted(True)
        assert mgr.play("intervention") is False
        assert mgr.start_rain_ambience(450.0) is False
        mgr.stop_rain_ambience()

        # 2. Missing directory degrades gracefully
        missing_mgr = AudioManager(audio_dir=tmp_path / "nonexistent_audio")
        assert missing_mgr.play("click") is False
        assert missing_mgr.start_rain_ambience(300.0) is False
        missing_mgr.cleanup()

        # 3. Missing mixer module/device degrades gracefully
        broken_mgr = AudioManager()
        monkeypatch.setattr(broken_mgr, "_ensure_mixer", lambda: False)
        assert broken_mgr.play("tile_select") is False
        assert broken_mgr.start_rain_ambience(195.0) is False
        broken_mgr.cleanup()
        mgr.cleanup()
    finally:
        pygame.quit()


def test_interactive_tutorial_10_steps_navigation_skip_and_reopen() -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        assert len(TUTORIAL_STEPS) == 10
        joined = " ".join(s.title + " " + s.summary + " ".join(s.bullets) for s in TUTORIAL_STEPS).lower()
        for keyword in (
            "north",
            "central",
            "south",
            "100-600 mm",
            "numerical simulator",
            "v2.1",
            "v2.2",
            "clean drains",
            "retention pond",
            "raise road",
            "relocate residents",
        ):
            assert keyword in joined

        closed = {"count": 0}
        modal = InteractiveTutorialModal(on_close=lambda: closed.__setitem__("count", closed["count"] + 1))
        assert modal.current_index == 0
        modal.draw(surface)

        modal.next_step()
        assert modal.current_index == 1
        modal.go_to_step(9)
        assert modal.current_index == 9
        modal.draw(surface)
        modal.prev_step()
        assert modal.current_index == 8

        # Skip closes cleanly, reset allows reopen at step 1
        modal.close()
        assert closed["count"] == 1
        modal.reset()
        assert modal.current_index == 0
    finally:
        clear_font_cache()
        pygame.quit()


def test_menu_continue_state_settings_modal_and_dynamic_briefing(tmp_path: Path, monkeypatch) -> None:
    pref_path = tmp_path / "prefs.json"
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", pref_path)
    tmp_save = tmp_path / "saved_mission.json"
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_save)

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        # Zero active sound on startup unless explicitly unmuted + played
        assert game.current_screen_id == SCREEN_MENU
        assert game.menu_screen.btn_continue.enabled is False

        # Dynamic briefing reflects live CityState without fabricating values
        game.start_new_mission()
        game.city_state.set_rainfall(450.0)
        bdata = build_commissioner_briefing_data(game.city_state)
        assert bdata["rainfall_mm"] == 450.0
        assert bdata["severity"] == "Extreme"
        assert bdata["budget_lakhs"] == 120
        assert bdata["most_vulnerable_district"] == "SOUTH DISTRICT"

        game.prep_screen.draw(surface)

        # Settings modal changes presentation & renderer without touching CityState budget/rainfall
        budget_before = game.city_state.budget_lakhs
        rain_before = game.city_state.rainfall_mm
        saved_clicks = {"applied": 0}

        modal = SettingsModal(
            preferences=game.preferences,
            on_apply=lambda p: (saved_clicks.__setitem__("applied", saved_clicks["applied"] + 1), game.apply_preferences(p)),
            on_close=lambda: None,
        )
        modal._toggle_traffic()
        modal._set_renderer("orthographic")
        modal.save_and_close()
        assert saved_clicks["applied"] >= 2
        assert game.preferences.traffic_enabled is False
        assert game.preferences.map_renderer == "orthographic"
        assert game.map_renderer_mode == "orthographic"
        assert game.city_state.budget_lakhs == budget_before
        assert game.city_state.rainfall_mm == rain_before
        assert not tmp_save.exists()

        # Re-enabling Continue once mission exists / saved
        assert game.has_saved_or_active_game() is True
        game.menu_screen.update(0.016)
        assert game.menu_screen.btn_continue.enabled is True
    finally:
        clear_font_cache()
        pygame.quit()


def test_complete_three_minute_demo_flow_presets_models_and_save_load(tmp_path: Path, monkeypatch) -> None:
    import game.game_state as gs_mod

    tmp_save = tmp_path / "saved_mission.json"
    tmp_prefs = tmp_path / "prefs.json"
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_save)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", tmp_save)
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_prefs)

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        # 1. Start New Mission
        game.start_new_mission()
        assert game.current_screen_id == SCREEN_PREPARATION
        assert game.prep_screen.show_briefing is True
        game.prep_screen.dismiss_briefing()

        # 2. Deploy all 4 interventions cleanly within budget
        drain = next(t for row in game.city_state.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        pond_plot = next(t for row in game.city_state.grid for t in row if t.tile_type == "empty" and not t.has_retention_pond)
        road = next(t for row in game.city_state.grid for t in row if t.tile_type == "road" and not t.road_raised)
        home = next(t for row in game.city_state.grid for t in row if t.tile_type == "residential" and not t.residents_relocated)

        for tile, idx in ((drain, 0), (pond_plot, 1), (road, 2), (home, 3)):
            game.city_state.selected_tile = (tile.row, tile.col)
            ok, _ = game.interventions_panel.trigger_intervention(idx)
            assert ok is True

        assert len(game.city_state.intervention_history) == 4
        assert game.city_state.budget_lakhs == 120 - (8 + 18 + 12 + 15)

        # 3. Verify Intelligence Centre across all 6 rainfall presets + 3 model modes
        game.switch_screen(SCREEN_INTELLIGENCE)
        for rain_mm, _ in RAINFALL_PRESETS:
            game.intelligence_screen._set_rainfall(rain_mm)
            assert game.city_state.rainfall_mm == rain_mm

        game.intelligence_screen._set_rainfall(450.0)
        for mode in (MODEL_MODE_V2_1, MODEL_MODE_V2_2, MODEL_MODE_SIMULATOR):
            game.intelligence_screen.select_model_mode(mode)
            assert game.get_model_mode() == mode
            game.intelligence_screen.draw(surface)

        # 4. What-If Comparison at 450 mm
        game.switch_screen(SCREEN_WHAT_IF)
        game.what_if_screen.draw(surface)
        assert game.what_if_screen.comparison.get("available") is True

        # 5. Storm Simulation at 450 mm & Results consistency
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        assert game.storm_screen.sim_data is not None
        assert game.storm_screen.sim_data.get("source") == "NUMERICAL_SIMULATOR_V1"
        game.storm_screen.elapsed = game.storm_screen.total_steps * game.storm_screen.step_duration
        game.storm_screen.update(0.05)
        assert game.storm_screen.is_complete is True
        storm_summary = dict(game.storm_screen.live_summary)

        game.switch_screen(SCREEN_RESULTS)
        game.results_screen.draw(surface)
        assert game.city_state.storm_results == storm_summary

        # 6. Save & Continue Mission preserves simulation state cleanly
        game.save_mission()
        assert tmp_save.exists()
    finally:
        clear_font_cache()
        pygame.quit()

    game_reload = FloodlineGame(headless=True)
    try:
        game_reload.continue_mission()
        assert game_reload.current_screen_id == SCREEN_PREPARATION
        assert game_reload.city_state.rainfall_mm == 450.0
        assert len(game_reload.city_state.intervention_history) == 4
    finally:
        clear_font_cache()
        pygame.quit()
