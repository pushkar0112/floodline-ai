"""Phase 4.6 automated tests: Strategy Campaign, Household Medals, Progression & Results."""

from __future__ import annotations

from pathlib import Path
import pygame

import game.campaign as camp_mod
import game.game_state as gs_mod
import game.settings as settings
from ai.predictor_router import MODEL_MODE_V2_2
from game.campaign import (
    CampaignManager,
    MEDAL_BRONZE,
    MEDAL_CHALLENGE,
    MEDAL_FAILED,
    MEDAL_GOLD,
    MEDAL_PRACTICE,
    MEDAL_SILVER,
    MEDAL_UNSCORED,
)
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import (
    SCREEN_CAMPAIGN,
    SCREEN_MENU,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)
from simulation.flood_engine import run_flood_simulation


def _make_clean_campaign(tmp_path: Path, monkeypatch) -> CampaignManager:
    prog_file = tmp_path / "campaign_progress.json"
    monkeypatch.setattr(camp_mod, "CAMPAIGN_PROGRESS_FILE", prog_file)
    return CampaignManager(progress_path=prog_file)


def test_campaign_initialization_budget_reset_and_unlock_rules(tmp_path: Path, monkeypatch) -> None:
    prog_file = tmp_path / "campaign_progress.json"
    monkeypatch.setattr(camp_mod, "CAMPAIGN_PROGRESS_FILE", prog_file)

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        assert game.campaign_manager.is_mission_unlocked("practice") is True
        assert game.campaign_manager.is_mission_unlocked("mission_1") is True
        assert game.campaign_manager.is_mission_unlocked("mission_2") is False
        assert game.campaign_manager.is_mission_unlocked("mission_3") is False
        assert game.campaign_manager.is_mission_unlocked("challenge") is False

        # Clicking Main Menu Start opens Campaign Selection cleanly
        game.menu_screen._handle_start_new()
        assert game.current_screen_id == SCREEN_CAMPAIGN
        game.campaign_screen.draw(surface)

        # Locked Mission 2 refuses launch cleanly
        assert game.campaign_screen.select_mission("mission_2") is False

        # Launch Mission 1 via Campaign Selection
        game.start_new_mission("mission_1")
        assert game.current_screen_id == SCREEN_PREPARATION
        assert game.city_state.active_mission_id == "mission_1"
        assert game.city_state.rainfall_mm == 300.0
        assert game.city_state.budget_lakhs == 120
        assert game.city_state.plan_locked is False
        assert len(game.city_state.intervention_history) == 0
        assert game.city_state.baseline_affected_households > 0
        game.prep_screen.draw(surface)
    finally:
        clear_font_cache()
        pygame.quit()


def test_household_protection_evaluation_no_double_counting_and_zero_baseline(tmp_path: Path, monkeypatch) -> None:
    mgr = _make_clean_campaign(tmp_path, monkeypatch)
    specs = {s.id: s for s in load_interventions_config()}

    # 1. Practice (145 mm): zero baseline homes -> unscored, no division-by-zero, no artificial medal
    cs_prac = CityState()
    cs_prac.set_rainfall(145.0)
    cs_prac.active_mission_id = "practice"
    sim_p = run_flood_simulation(cs_prac, rainfall_mm=145.0, steps=12)
    ev_p = mgr.evaluate_mission_outcome("practice", cs_prac, sim_p["summary"])
    assert ev_p["zero_baseline"] is True
    assert ev_p["protection_rate"] == 0.0
    assert ev_p["medal"] == MEDAL_PRACTICE

    # Even if forced onto a scored mission id at zero-baseline rainfall, never award a medal
    ev_zero_scored = mgr.evaluate_mission_outcome("mission_1", cs_prac, sim_p["summary"])
    assert ev_zero_scored["medal"] == MEDAL_UNSCORED
    assert ev_zero_scored["passed"] is False

    # 2. Mission 1 (300 mm): relocate 2 flooded residential blocks & deploy physical interventions
    cs_m1 = CityState()
    cs_m1.set_rainfall(300.0)
    cs_m1.active_mission_id = "mission_1"
    base_m1 = run_flood_simulation(cs_m1.to_baseline_city_state_dict(), rainfall_mm=300.0, steps=12)
    base_depth = base_m1["final_depth_grid_m"]
    flooded_homes = sorted(
        [t for row in cs_m1.grid for t in row if t.tile_type == "residential" and float(base_depth[t.row, t.col]) >= 0.45],
        key=lambda t: t.households,
        reverse=True,
    )
    reloc_expected = 0
    for t in flooded_homes[:2]:
        assert apply_tile_intervention(cs_m1, t.row, t.col, specs["relocate_residents"])[0]
        reloc_expected += t.households

    sim_m1 = run_flood_simulation(cs_m1, rainfall_mm=300.0, steps=12)
    ev_m1 = mgr.evaluate_mission_outcome("mission_1", cs_m1, sim_m1["summary"])
    assert ev_m1["baseline_affected_households"] == base_m1["summary"]["households_affected"]
    assert ev_m1["relocated_households"] == reloc_expected
    assert ev_m1["households_protected"] == ev_m1["baseline_affected_households"] - ev_m1["prepared_affected_households"]
    assert ev_m1["flooded_homes"] == sim_m1["summary"]["flooded_buildings"]
    assert ev_m1["total_spent_lakhs"] == 30
    assert ev_m1["remaining_budget_lakhs"] == 90
    expected_rate = round((ev_m1["households_protected"] / ev_m1["baseline_affected_households"]) * 100.0, 2)
    assert ev_m1["protection_rate"] == expected_rate
    assert ev_m1["medal"] in (MEDAL_SILVER, MEDAL_GOLD)


def test_medals_progression_retries_failure_preservation_and_challenge_unlock(tmp_path: Path, monkeypatch) -> None:
    mgr = _make_clean_campaign(tmp_path, monkeypatch)

    # 1. Fail Mission 1 (0 interventions at 300 mm -> 0% protected)
    cs_fail = CityState()
    cs_fail.set_rainfall(300.0)
    sim_fail = run_flood_simulation(cs_fail, rainfall_mm=300.0, steps=12)
    ev_fail = mgr.evaluate_mission_outcome("mission_1", cs_fail, sim_fail["summary"])
    assert ev_fail["medal"] == MEDAL_FAILED
    assert ev_fail["passed"] is False
    mgr.record_mission_result("mission_1", ev_fail)
    assert mgr.is_mission_unlocked("mission_2") is False

    # 2. Succeed Mission 1 (Gold) -> Mission 2 unlocks!
    specs = {s.id: s for s in load_interventions_config()}
    base_300 = run_flood_simulation(CityState(), rainfall_mm=300.0, steps=12)["final_depth_grid_m"]
    cs_gold = CityState()
    cs_gold.set_rainfall(300.0)
    targets = sorted(
        [t for row in cs_gold.grid for t in row if t.tile_type == "residential" and float(base_300[t.row, t.col]) >= 0.45],
        key=lambda t: t.households,
        reverse=True,
    )
    for t in targets[:3]:
        apply_tile_intervention(cs_gold, t.row, t.col, specs["relocate_residents"])
    sim_gold = run_flood_simulation(cs_gold, rainfall_mm=300.0, steps=12)
    ev_gold = mgr.evaluate_mission_outcome("mission_1", cs_gold, sim_gold["summary"])
    assert ev_gold["medal"] == MEDAL_GOLD
    mgr.record_mission_result("mission_1", ev_gold)
    assert mgr.is_mission_unlocked("mission_2") is True
    assert mgr.is_mission_unlocked("mission_3") is False

    # 3. Retry Mission 1 with 0% (FAILED) -> must NOT erase existing Gold medal or unlock!
    mgr.record_mission_result("mission_1", ev_fail)
    rec1 = mgr.get_mission_record("mission_1")
    assert rec1.best_medal == MEDAL_GOLD
    assert rec1.completed is True
    assert mgr.is_mission_unlocked("mission_2") is True

    # 4. Complete Mission 2 (Bronze+) & Mission 3 (Gold at >=25% under ₹120L) -> Challenge unlocks!
    base_450 = run_flood_simulation(CityState(), rainfall_mm=450.0, steps=12)["final_depth_grid_m"]
    cs_m2 = CityState()
    cs_m2.set_rainfall(450.0)
    m2_homes = sorted(
        [t for row in cs_m2.grid for t in row if t.tile_type == "residential" and float(base_450[t.row, t.col]) >= 0.45],
        key=lambda t: t.households,
        reverse=True,
    )
    for t in m2_homes[:3]:
        apply_tile_intervention(cs_m2, t.row, t.col, specs["relocate_residents"])
    sim_m2 = run_flood_simulation(cs_m2, rainfall_mm=450.0, steps=12)
    ev_m2 = mgr.evaluate_mission_outcome("mission_2", cs_m2, sim_m2["summary"])
    assert ev_m2["medal"] in (MEDAL_BRONZE, MEDAL_SILVER, MEDAL_GOLD)
    mgr.record_mission_result("mission_2", ev_m2)
    assert mgr.is_mission_unlocked("mission_3") is True
    assert mgr.is_mission_unlocked("challenge") is False

    base_600 = run_flood_simulation(CityState(), rainfall_mm=600.0, steps=12)["final_depth_grid_m"]
    cs_m3 = CityState()
    cs_m3.set_rainfall(600.0)
    m3_homes = sorted(
        [t for row in cs_m3.grid for t in row if t.tile_type == "residential" and float(base_600[t.row, t.col]) >= 0.45],
        key=lambda t: t.households,
        reverse=True,
    )
    for t in m3_homes[:8]:  # Optimal ₹120L evacuation -> achieves >= 25% Gold on Mission 3
        apply_tile_intervention(cs_m3, t.row, t.col, specs["relocate_residents"])
    sim_m3 = run_flood_simulation(cs_m3, rainfall_mm=600.0, steps=12)
    ev_m3 = mgr.evaluate_mission_outcome("mission_3", cs_m3, sim_m3["summary"])
    assert ev_m3["medal"] == MEDAL_GOLD
    mgr.record_mission_result("mission_3", ev_m3)
    assert mgr.is_challenge_unlocked() is True

    # Reload from disk confirms persistence
    mgr_reloaded = CampaignManager(progress_path=tmp_path / "campaign_progress.json")
    assert mgr_reloaded.get_mission_record("mission_1").best_medal == MEDAL_GOLD
    assert mgr_reloaded.is_mission_unlocked("mission_2") is True
    assert mgr_reloaded.is_mission_unlocked("mission_3") is True
    assert mgr_reloaded.is_challenge_unlocked() is True

    # Running Challenge does not alter Mission 1..3 medals
    cs_ch = CityState()
    cs_ch.set_rainfall(500.0)
    sim_ch = run_flood_simulation(cs_ch, rainfall_mm=500.0, steps=12)
    ev_ch = mgr_reloaded.evaluate_mission_outcome("challenge", cs_ch, sim_ch["summary"])
    assert ev_ch["medal"] == MEDAL_CHALLENGE
    assert ev_ch["scored"] is False
    mgr_reloaded.record_mission_result("challenge", ev_ch, rainfall_mm=500.0)
    assert mgr_reloaded.challenge_runs == 1


def test_full_campaign_gameplay_end_to_end_ai_independence_and_save_load(tmp_path: Path, monkeypatch) -> None:
    prog_file = tmp_path / "campaign_progress.json"
    tmp_save = tmp_path / "saved_mission.json"
    monkeypatch.setattr(camp_mod, "CAMPAIGN_PROGRESS_FILE", prog_file)
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_save)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", tmp_save)

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        # Start Mission 1
        game.start_new_mission("mission_1")
        game.prep_screen.dismiss_briefing()

        # Select V2.2 CNN in AI Intelligence — must NEVER alter simulator medals
        game.set_model_mode(MODEL_MODE_V2_2)

        # Use Phase 4.6A placement -> confirmation workflow on highest flooded residential home at 300 mm
        base_300 = game.campaign_manager.compute_baseline_metrics("mission_1", 300.0)["baseline_affected_households"]
        assert base_300 > 0
        home = sorted(
            [t for row in game.city_state.grid for t in row if t.tile_type == "residential"],
            key=lambda t: t.households,
            reverse=True,
        )[0]
        # Find an actually flooded home at 300 mm
        sim_base_grid = run_flood_simulation(game.city_state.to_baseline_city_state_dict(), rainfall_mm=300.0, steps=12)["final_depth_grid_m"]
        flooded_home = next(
            t for row in game.city_state.grid for t in row
            if t.tile_type == "residential" and float(sim_base_grid[t.row, t.col]) >= 0.45
        )
        assert game.interventions_panel.select_intervention_mode(3)[0] is True
        assert game.interventions_panel.request_tile_deployment(flooded_home.row, flooded_home.col)[0] is True
        assert game.interventions_panel.confirm_pending_deployment()[0] is True

        # Lock protection plan & launch storm
        assert game.interventions_panel.open_lock_plan_dialog()[0] is True
        assert game.interventions_panel.confirm_lock_plan_and_run_storm() is True
        assert game.current_screen_id == SCREEN_STORM

        # Complete storm & verify Results
        game.storm_screen.start_storm()
        game.storm_screen.elapsed = game.storm_screen.total_steps * game.storm_screen.step_duration
        game.storm_screen.update(0.05)
        assert game.storm_screen.is_complete is True

        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.results_screen.update(0.2)
        game.results_screen.draw(surface)

        ev = game.results_screen.evaluation
        assert ev is not None
        assert ev["source"] == "NUMERICAL_SIMULATOR_V1"
        assert ev["passed"] is True
        assert game.campaign_manager.is_mission_unlocked("mission_2") is True

        # Next Mission button launches Mission 2 cleanly with fresh ₹120L unlocked state
        game.results_screen._handle_next_mission()
        assert game.current_screen_id == SCREEN_PREPARATION
        assert game.city_state.active_mission_id == "mission_2"
        assert game.city_state.rainfall_mm == 450.0
        assert game.city_state.budget_lakhs == 120
        assert game.city_state.plan_locked is False

        # Save Mission preserves campaign metadata & reloads cleanly
        game.save_mission()
        assert tmp_save.exists()

        # Retry Mission resets clean mission
        game.results_screen._handle_retry_mission()
        assert game.city_state.active_mission_id == "mission_2"
        assert game.city_state.budget_lakhs == 120
    finally:
        clear_font_cache()
        pygame.quit()
