"""Tests for Phase 3.1 authoritative rainfall state synchronization across screens and persistence."""

from __future__ import annotations

import json
from pathlib import Path
import pygame
import pytest

from game.game_state import CityState
from game.main import FloodlineGame
from game.settings import (
    DEFAULT_RAINFALL_MM,
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)


@pytest.mark.parametrize("preset_mm", [100.0, 145.0, 195.0])
def test_intelligence_preset_updates_city_state_and_syncs_all_screens(preset_mm: float) -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen

        rev_before = game.city_state.revision
        btn = {100.0: intel.btn_light, 145.0: intel.btn_forecast, 195.0: intel.btn_extreme}[preset_mm]
        btn.on_click()
        game.update(0.016)

        # 1-3: Authoritative CityState rainfall, revision, and Intelligence prediction updated
        assert game.city_state.rainfall_mm == preset_mm
        assert game.city_state.revision > rev_before
        assert intel.scenario_rainfall == preset_mm
        assert intel.prediction is not None
        assert intel.prediction["rainfall_mm"] == preset_mm
        assert btn.active is True

        # 4: Switching screens preserves rainfall without silent reset and updates What-If
        game.switch_screen(SCREEN_PREPARATION)
        assert game.city_state.rainfall_mm == preset_mm

        game.switch_screen(SCREEN_WHAT_IF)
        game.update(0.016)
        wf = game.what_if_screen
        assert wf.baseline_pred is not None and wf.current_pred is not None
        assert wf.baseline_pred["rainfall_mm"] == preset_mm
        assert wf.current_pred["rainfall_mm"] == preset_mm
        assert wf._last_rainfall == preset_mm

        # 5: Storm Simulation & Results use exact same 12-step storm at preset_mm
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        assert game.storm_screen.sim_data is not None
        assert game.storm_screen.sim_data["rainfall_mm"] == preset_mm
        assert game.storm_screen.sim_data["steps"] == 12
        assert game.storm_screen.sim_data["simulation_duration_hours"] == 3.0

        for _ in range(30):
            game.update(0.4)
        assert game.storm_screen.is_complete

        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.update(0.016)
        assert game.results_screen._baseline_summary is not None
        assert game.results_screen._get_summary() == game.results_screen._baseline_summary
    finally:
        clear_font_cache()
        pygame.quit()


def test_prediction_cache_invalidation_on_rainfall_change() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.switch_screen(SCREEN_WHAT_IF)
        pred_145 = game.what_if_screen.current_pred
        base_145 = game.what_if_screen.baseline_pred
        assert pred_145 is not None and base_145 is not None
        assert pred_145["rainfall_mm"] == 145.0

        game.switch_screen(SCREEN_INTELLIGENCE)
        game.intelligence_screen.btn_extreme.on_click()  # 195 mm
        pred_195_intel = game.intelligence_screen.prediction
        assert pred_195_intel is not None and pred_195_intel["rainfall_mm"] == 195.0

        game.switch_screen(SCREEN_WHAT_IF)
        pred_195 = game.what_if_screen.current_pred
        base_195 = game.what_if_screen.baseline_pred
        assert pred_195 is not None and base_195 is not None
        assert base_195["rainfall_mm"] == 195.0
        assert pred_195["rainfall_mm"] == 195.0
        assert base_195 is not base_145
        assert pred_195 is not pred_145
    finally:
        clear_font_cache()
        pygame.quit()


def test_save_load_continue_new_mission_and_reset_rainfall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_path = tmp_path / "saved_mission.json"
    monkeypatch.setattr("game.game_state.SAVE_FILE", save_path)
    monkeypatch.setattr("game.settings.SAVE_FILE", save_path)

    # Session 1: Change rainfall to 195mm, run storm, and save
    g1 = FloodlineGame(headless=True)
    try:
        g1.start_new_mission()
        assert g1.city_state.rainfall_mm == DEFAULT_RAINFALL_MM

        g1.switch_screen(SCREEN_INTELLIGENCE)
        g1.intelligence_screen.btn_extreme.on_click()
        assert g1.city_state.rainfall_mm == 195.0
        g1.city_state.save_to_file(save_path)
    finally:
        clear_font_cache()
        pygame.quit()

    # Session 2: Continue Game restores 195mm across Intelligence, What-If, Storm, and Results
    g2 = FloodlineGame(headless=True)
    try:
        g2.continue_mission()
        assert g2.city_state.rainfall_mm == 195.0
        assert g2.intelligence_screen.scenario_rainfall == 195.0
        assert g2.intelligence_screen.prediction is not None
        assert g2.intelligence_screen.prediction["rainfall_mm"] == 195.0
        assert g2.what_if_screen.baseline_pred is not None
        assert g2.what_if_screen.baseline_pred["rainfall_mm"] == 195.0

        # New Mission resets rainfall back to default from city_config.json (145.0 mm)
        g2.start_new_mission()
        assert g2.city_state.rainfall_mm == DEFAULT_RAINFALL_MM
        assert g2.intelligence_screen.scenario_rainfall == DEFAULT_RAINFALL_MM
        assert g2.intelligence_screen.prediction["rainfall_mm"] == DEFAULT_RAINFALL_MM
        assert g2.what_if_screen.current_pred["rainfall_mm"] == DEFAULT_RAINFALL_MM
    finally:
        clear_font_cache()
        pygame.quit()

    # Corrupt negative rainfall in saved JSON is safely rejected
    corrupt_data = json.loads(save_path.read_text(encoding="utf-8"))
    corrupt_data["rainfall_mm"] = -50.0
    save_path.write_text(json.dumps(corrupt_data), encoding="utf-8")
    cs_corrupt = CityState()
    assert cs_corrupt.load_from_file(save_path) is False


def test_set_rainfall_rejects_invalid_values() -> None:
    cs = CityState()
    with pytest.raises(ValueError):
        cs.set_rainfall(-10.0)
    with pytest.raises(ValueError):
        cs.set_rainfall(float("nan"))
    assert cs.rainfall_mm == DEFAULT_RAINFALL_MM
