"""Phase 4.7 playtest verification tests: full 3-mission walkthrough, bug guards & renderer parity."""

from __future__ import annotations

import os
from pathlib import Path
import pygame

import game.campaign as camp_mod
import game.game_state as gs_mod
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
from simulation.flood_engine import run_flood_simulation


def _run_full_campaign_sequence(tmp_path: Path, monkeypatch, renderer_mode: str) -> dict[str, dict]:
    """Execute Practice -> Mission 1 -> Mission 2 -> Mission 3 -> Challenge in isolated storage."""
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", renderer_mode)
    monkeypatch.setattr(camp_mod, "CAMPAIGN_PROGRESS_FILE", tmp_path / f"prog_{renderer_mode}.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / f"save_{renderer_mode}.json")
    monkeypatch.setattr(gs_mod, "SAVE_FILE", tmp_path / f"save_{renderer_mode}.json")
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / f"prefs_{renderer_mode}.json")

    outcomes: dict[str, dict] = {}
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        # 1. Mission 1 rainfall lock guard in AI Intelligence
        game.start_new_mission("mission_1")
        game.prep_screen.dismiss_briefing()
        game.switch_screen(SCREEN_INTELLIGENCE)
        game.intelligence_screen._set_rainfall(600.0)
        assert game.city_state.rainfall_mm == 300.0  # Fixed campaign storm cannot be cheesed!

        # Direct Storm Start auto-locks campaign plan
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        assert game.city_state.plan_locked is True
        game.switch_screen(SCREEN_PREPARATION)
        assert game.interventions_panel.select_intervention_mode(0)[0] is False

        # Retry Mission 1 -> deploy balanced + relocations -> complete -> Bronze/Silver/Gold
        game.retry_current_mission()
        assert game.city_state.plan_locked is False
        assert game.city_state.budget_lakhs == 120
        base_300 = run_flood_simulation(game.city_state.to_baseline_city_state_dict(), rainfall_mm=300.0, steps=12)["final_depth_grid_m"]
        homes_m1 = sorted(
            [t for r in game.city_state.grid for t in r if t.tile_type == "residential" and float(base_300[t.row, t.col]) >= 0.45],
            key=lambda x: x.households,
            reverse=True,
        )
        for t in homes_m1[:2]:
            assert game.interventions_panel.select_intervention_mode(3)[0]
            assert game.interventions_panel.request_tile_deployment(t.row, t.col)[0]
            assert game.interventions_panel.confirm_pending_deployment()[0]

        game.switch_screen(SCREEN_WHAT_IF)
        game.what_if_screen.draw(surface)
        assert game.what_if_screen.comparison["households_delta"] > 0

        assert game.interventions_panel.open_lock_plan_dialog()[0]
        assert game.interventions_panel.confirm_lock_plan_and_run_storm()
        game.storm_screen.start_storm()
        game.storm_screen.elapsed = game.storm_screen.total_steps * game.storm_screen.step_duration
        game.storm_screen.update(0.05)
        game.storm_screen._go_to_results()
        game.results_screen.update(0.1)
        game.results_screen.draw(surface)
        assert game.results_screen.btn_retry.text == "Inspect City Map"
        outcomes["m1"] = dict(game.results_screen.evaluation)
        assert game.campaign_manager.is_mission_unlocked("mission_2") is True

        # 2. Mission 2 (450 mm): all 4 interventions mixed + relocations
        game.results_screen._handle_next_mission()
        assert game.city_state.active_mission_id == "mission_2"
        assert game.city_state.rainfall_mm == 450.0
        base_450 = run_flood_simulation(game.city_state.to_baseline_city_state_dict(), rainfall_mm=450.0, steps=12)["final_depth_grid_m"]
        drain = next(t for r in game.city_state.grid for t in r if t.tile_type == "drainage" and t.drain_clogged)
        pond = next(t for r in game.city_state.grid for t in r if t.tile_type in ("empty", "park") and not t.has_retention_pond)
        road = next(t for r in game.city_state.grid for t in r if t.tile_type == "road" and not t.road_raised)
        homes_m2 = sorted(
            [t for r in game.city_state.grid for t in r if t.tile_type == "residential" and float(base_450[t.row, t.col]) >= 0.45],
            key=lambda x: x.households,
            reverse=True,
        )
        for idx, tile in ((0, drain), (1, pond), (2, road), (3, homes_m2[0]), (3, homes_m2[1]), (3, homes_m2[2])):
            assert game.interventions_panel.select_intervention_mode(idx)[0]
            assert game.interventions_panel.request_tile_deployment(tile.row, tile.col)[0]
            assert game.interventions_panel.confirm_pending_deployment()[0]

        game.interventions_panel.open_lock_plan_dialog()
        game.interventions_panel.confirm_lock_plan_and_run_storm()
        game.storm_screen.start_storm()
        game.storm_screen.elapsed = game.storm_screen.total_steps * game.storm_screen.step_duration
        game.storm_screen.update(0.05)
        game.storm_screen._go_to_results()
        outcomes["m2"] = dict(game.results_screen.evaluation)
        assert outcomes["m2"]["relocated_households"] > 0
        assert outcomes["m2"]["flooded_homes"] == 20  # Physically submerged homes unchanged by relocation
        assert game.campaign_manager.is_mission_unlocked("mission_3") is True

        # 3. Mission 3 (600 mm): calibrated Gold (>= 25% protection)
        game.results_screen._handle_next_mission()
        assert game.city_state.active_mission_id == "mission_3"
        base_600 = run_flood_simulation(game.city_state.to_baseline_city_state_dict(), rainfall_mm=600.0, steps=12)["final_depth_grid_m"]
        homes_m3 = sorted(
            [t for r in game.city_state.grid for t in r if t.tile_type == "residential" and float(base_600[t.row, t.col]) >= 0.45],
            key=lambda x: x.households,
            reverse=True,
        )
        for t in homes_m3[:8]:
            assert game.interventions_panel.select_intervention_mode(3)[0]
            assert game.interventions_panel.request_tile_deployment(t.row, t.col)[0]
            assert game.interventions_panel.confirm_pending_deployment()[0]

        game.interventions_panel.open_lock_plan_dialog()
        game.interventions_panel.confirm_lock_plan_and_run_storm()
        game.storm_screen.start_storm()
        game.storm_screen.elapsed = game.storm_screen.total_steps * game.storm_screen.step_duration
        game.storm_screen.update(0.05)
        game.storm_screen._go_to_results()
        outcomes["m3"] = dict(game.results_screen.evaluation)
        assert outcomes["m3"]["medal"] == "GOLD"
        assert game.campaign_manager.is_challenge_unlocked() is True

        # 4. Challenge mode unlocked AND allows custom rainfall switching in Intelligence Centre
        game.results_screen._handle_next_mission()
        assert game.city_state.active_mission_id == "challenge"
        game.switch_screen(SCREEN_INTELLIGENCE)
        game.intelligence_screen._set_rainfall(520.0)
        assert game.city_state.rainfall_mm == 520.0
    finally:
        clear_font_cache()
        pygame.quit()
    return outcomes


def test_isometric_and_orthographic_full_campaign_parity(tmp_path: Path, monkeypatch) -> None:
    iso = _run_full_campaign_sequence(tmp_path, monkeypatch, "isometric")
    ortho = _run_full_campaign_sequence(tmp_path, monkeypatch, "orthographic")

    for key in ("m1", "m2", "m3"):
        for field in (
            "medal",
            "baseline_affected_households",
            "prepared_affected_households",
            "households_protected",
            "protection_rate",
            "relocated_households",
            "flooded_homes",
            "flooded_roads",
            "flooded_tiles",
            "total_spent_lakhs",
            "remaining_budget_lakhs",
            "resilience_score",
        ):
            assert iso[key][field] == ortho[key][field]
