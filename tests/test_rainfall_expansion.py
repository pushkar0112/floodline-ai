"""Regression tests for the 6-preset rainfall selector, custom entry, and heavy monsoon scenarios."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from game.game_state import (
    DEFAULT_RAINFALL_MM,
    MAX_RAINFALL_MM,
    RAINFALL_PRESETS,
    CityState,
    classify_rainfall_forecast,
)
from game.intelligence_centre import build_commissioner_advisor_notes
from game.main import FloodlineGame
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)
from simulation.flood_engine import run_flood_simulation


def _click_button(btn) -> None:
    pos = btn.rect.center
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}))


def _type_into_custom_box(intel, text: str, submit_with_enter: bool = True) -> None:
    pos = intel.custom_rainfall_rect.center
    intel.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    intel.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}))
    # Clear existing text with backspaces
    for _ in range(len(intel.custom_rainfall_text) + 2):
        intel.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_BACKSPACE, "unicode": ""}))
    for ch in text:
        intel.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": 0, "unicode": ch}))
    if submit_with_enter:
        intel.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_RETURN, "unicode": "\r"}))
    else:
        btn_pos = intel.btn_custom_apply.rect.center
        intel.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": btn_pos}))
        intel.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": btn_pos}))


def test_six_presets_update_city_state_active_buttons_and_all_screens() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        intel = game.intelligence_screen

        preset_btn_map = {
            100.0: intel.btn_light,
            145.0: intel.btn_forecast,
            195.0: intel.btn_extreme,
            300.0: intel.btn_heavy,
            450.0: intel.btn_extreme_rain,
            600.0: intel.btn_catastrophic,
        }
        assert len(RAINFALL_PRESETS) == 6

        for rain_mm, expected_label in RAINFALL_PRESETS:
            btn = preset_btn_map[rain_mm]
            assert expected_label in btn.text
            _click_button(btn)
            intel.update(0.05)

            assert game.city_state.rainfall_mm == pytest.approx(rain_mm)
            assert intel.scenario_rainfall == pytest.approx(rain_mm)
            assert btn.active is True
            for other_mm, other_btn in preset_btn_map.items():
                if other_mm != rain_mm:
                    assert other_btn.active is False

            sev, weather_lbl, alert_lvl = classify_rainfall_forecast(rain_mm)
            assert game.city_state.weather_label == weather_lbl
            assert game.city_state.alert_level == alert_lvl
            assert f"{rain_mm:.0f} mm" in build_commissioner_advisor_notes(game.city_state, intel.prediction)[0]
            assert sev in build_commissioner_advisor_notes(game.city_state, intel.prediction)[0]

            # All downstream screens reflect the exact same authoritative rainfall
            game.what_if_screen.ensure_fresh()
            assert game.what_if_screen.current_pred["rainfall_mm"] == pytest.approx(rain_mm)
            assert game.what_if_screen.baseline_pred["rainfall_mm"] == pytest.approx(rain_mm)
            assert game.screens[SCREEN_STORM].city_state.rainfall_mm == pytest.approx(rain_mm)
            assert game.screens[SCREEN_RESULTS].city_state.rainfall_mm == pytest.approx(rain_mm)
            assert game.screens[SCREEN_PREPARATION].city_state.weather_label == weather_lbl
    finally:
        clear_font_cache()
        pygame.quit()


def test_custom_rainfall_valid_and_invalid_entries() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        intel = game.intelligence_screen

        # Valid boundary and custom entries via keyboard + button click
        for valid_text, expected_val, via_enter in [
            ("0", 0.0, True),
            ("275", 275.0, False),
            ("600", 600.0, True),
            ("225.5", 225.5, False),
        ]:
            _type_into_custom_box(intel, valid_text, submit_with_enter=via_enter)
            intel.update(0.05)
            assert game.city_state.rainfall_mm == pytest.approx(expected_val)
            assert intel.prediction is not None
            assert intel.prediction["rainfall_mm"] == pytest.approx(expected_val)

        # Anchor at 275 mm before sending invalid values
        _type_into_custom_box(intel, "275", submit_with_enter=True)
        assert game.city_state.rainfall_mm == pytest.approx(275.0)
        rev_before = game.city_state.revision

        for bad in ["", "   ", "-10", "601", "999", "abc", "nan", "inf", "-inf"]:
            assert intel.apply_custom_rainfall(bad) is False
            assert game.city_state.rainfall_mm == pytest.approx(275.0)
            assert game.city_state.revision == rev_before
            assert game.toast.kind == "error"

        # Keyboard entry of invalid text should also fail without mutating rainfall
        _type_into_custom_box(intel, "750", submit_with_enter=True)
        assert game.city_state.rainfall_mm == pytest.approx(275.0)
        assert game.toast.kind == "error"

        with pytest.raises(ValueError):
            game.city_state.set_rainfall(MAX_RAINFALL_MM + 1.0)
        with pytest.raises(ValueError):
            game.city_state.set_rainfall(-0.1)
        assert game.city_state.rainfall_mm == pytest.approx(275.0)
    finally:
        clear_font_cache()
        pygame.quit()


def test_heavy_monsoon_simulator_outcomes_and_cache_invalidation() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        observed_flooded: list[int] = []
        observed_mean_depth: list[float] = []

        for rain_mm, _ in RAINFALL_PRESETS:
            game.city_state.set_rainfall(rain_mm)
            sim = run_flood_simulation(game.city_state, rainfall_mm=rain_mm, steps=12)
            depth_grid = np.asarray(sim["final_depth_grid_m"], dtype=np.float32)
            summary = sim["summary"]
            observed_flooded.append(int(summary["flooded_tiles"]))
            observed_mean_depth.append(float(depth_grid.mean()))

            # Complete storm via StormSimulationScreen and compare with ResultsScreen
            game.storm_screen.start_storm()
            assert abs(game.storm_screen.sim_data["rainfall_mm"] - rain_mm) < 1e-6
            for _ in range(15):
                game.storm_screen.update(0.65)
            assert game.storm_screen.is_complete is True
            assert np.allclose(game.storm_screen.current_depth_grid, depth_grid, atol=1e-5)
            assert game.city_state.storm_results["flooded_tiles"] == summary["flooded_tiles"]
            assert game.city_state.storm_results["households_affected"] == summary["households_affected"]

            game.results_screen.on_enter()
            res_summary = game.results_screen._get_summary()
            assert res_summary["flooded_tiles"] == summary["flooded_tiles"]
            assert res_summary["flooded_roads"] == summary["flooded_roads"]
            assert res_summary["flooded_buildings"] == summary["flooded_buildings"]
            assert game.results_screen.city_state.rainfall_mm == pytest.approx(rain_mm)

        # Severity increases monotonically from Light (100 mm) to Catastrophic (600 mm)
        assert observed_mean_depth == sorted(observed_mean_depth)
        assert observed_flooded[0] < observed_flooded[3] < observed_flooded[4] < observed_flooded[5]

        # Changing rainfall invalidates completed storm_results and stale StormSimulationScreen state
        game.city_state.set_rainfall(450.0)
        assert game.city_state.storm_results is None
        game.storm_screen.update(0.05)
        assert game.storm_screen.sim_data is None
        assert game.storm_screen.is_complete is False

        # Re-verify 450 mm extreme scenario depth matrix and visual flood telemetry consistency
        game.storm_screen.start_storm()
        for _ in range(15):
            game.storm_screen.update(0.65)
        assert game.city_state.storm_results["flooded_tiles"] > 0
        assert game.city_state.storm_results["flooded_buildings"] > 0
        # Water depth values inside CityState tiles reflect final_depth_grid_m
        tile_depths = np.array(
            [[t.water_depth_m for t in row] for row in game.city_state.grid],
            dtype=np.float32,
        )
        assert np.allclose(tile_depths, game.storm_screen.sim_data["final_depth_grid_m"], atol=1e-5)
    finally:
        clear_font_cache()
        pygame.quit()


def test_heavy_and_custom_rainfall_save_load_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_path = tmp_path / "mission_rainfall.json"
    monkeypatch.setattr("game.game_state.SAVE_FILE", save_path)
    monkeypatch.setattr("game.settings.SAVE_FILE", save_path)

    g1 = FloodlineGame(headless=True)
    try:
        g1.start_new_mission()
        _click_button(g1.intelligence_screen.btn_extreme_rain)  # 450 mm
        g1.city_state.save_to_file(save_path)
    finally:
        clear_font_cache()
        pygame.quit()

    g2 = FloodlineGame(headless=True)
    try:
        g2.continue_mission()
        assert g2.city_state.rainfall_mm == pytest.approx(450.0)
        assert g2.city_state.alert_level == "RED"
        g2.intelligence_screen.update(0.05)
        assert g2.intelligence_screen.btn_extreme_rain.active is True
        assert g2.intelligence_screen.prediction["rainfall_mm"] == pytest.approx(450.0)
        assert g2.what_if_screen.current_pred["rainfall_mm"] == pytest.approx(450.0)
    finally:
        clear_font_cache()
        pygame.quit()

    # Corrupted out-of-range rainfall (> 600 mm) in save file is rejected safely
    corrupt = json.loads(save_path.read_text(encoding="utf-8"))
    corrupt["rainfall_mm"] = 750.0
    save_path.write_text(json.dumps(corrupt), encoding="utf-8")
    cs = CityState()
    assert cs.load_from_file(save_path) is False
    assert cs.rainfall_mm == pytest.approx(DEFAULT_RAINFALL_MM)
