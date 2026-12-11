"""Phase 13: Competition readiness, onboarding, save/load safety, and full-flow tests."""

from pathlib import Path
import pygame

import game.settings as settings
from game.game_state import CityState
from game.interventions_ui import load_interventions_config
from game.main import FloodlineGame
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_MENU,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)


def test_complete_player_journey_and_restart_reset() -> None:
    game = FloodlineGame(headless=True)
    try:
        assert game.current_screen_id == SCREEN_MENU
        game.start_new_mission()
        assert game.current_screen_id == SCREEN_PREPARATION
        assert game.prep_screen.show_briefing is True

        # Skip onboarding briefing with button or ESC
        game.prep_screen.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))
        assert game.prep_screen.show_briefing is False

        # Apply two strategic interventions and verify rich feedback
        cs = game.city_state
        drain = next(t for row in cs.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
        cs.selected_tile = (drain.row, drain.col)
        ok, msg = game.interventions_panel.trigger_intervention(0)
        assert ok
        assert "Clean Drains" in msg
        assert drain.district_id in msg
        assert f"₹{cs.budget_lakhs}L left" in msg

        empty = next(t for row in cs.grid[10:] for t in row if t.tile_type == "empty")
        cs.selected_tile = (empty.row, empty.col)
        ok2, msg2 = game.interventions_panel.trigger_intervention(1)
        assert ok2
        assert "Build Retention Pond" in msg2
        assert cs.get_intervention_summary()["budget_spent_lakhs"] == 26
        assert len(cs.intervention_history) == 2

        # Navigate forward and back (default mode uses authoritative Numerical Simulator)
        game.switch_screen(SCREEN_INTELLIGENCE)
        assert game.intelligence_screen.prediction["is_demo"] is False
        assert game.intelligence_screen.prediction["source"] == "NUMERICAL_SIMULATOR_V1"
        game.switch_screen(SCREEN_WHAT_IF)
        assert game.what_if_screen.comparison["has_measurable_improvement"] is True

        # Storm simulation + Pause/Resume + Restart + Completion
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        game.update(1.0)
        game.storm_screen.toggle_pause()
        t_paused = game.storm_screen.elapsed
        game.update(0.8)
        assert game.storm_screen.elapsed == t_paused
        game.storm_screen.toggle_pause()
        game.update(0.5)
        assert game.storm_screen.elapsed > t_paused

        # Restart storm cleanly
        game.storm_screen.start_storm()
        assert game.storm_screen.elapsed == 0.0
        for _ in range(30):
            game.update(0.4)
        assert game.storm_screen.is_complete is True

        # Results screen + baseline comparison
        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.update(0.5)
        game.draw()
        assert game.results_screen._baseline_summary is not None
        assert (
            game.results_screen._get_summary()["resilience_score"]
            >= game.results_screen._baseline_summary["resilience_score"]
        )

        # Start fresh mission resets budget, history, and storm state
        game.start_new_mission()
        assert game.city_state.budget_lakhs == 120
        assert len(game.city_state.intervention_history) == 0
        assert game.city_state.storm_results is None
    finally:
        clear_font_cache()
        pygame.quit()


def test_save_continue_and_corrupt_save_handling(tmp_path: Path, monkeypatch) -> None:
    import game.game_state as gs_mod

    tmp_save = tmp_path / "saved_mission.json"
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_save)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", tmp_save)

    game = FloodlineGame(headless=True)
    try:
        # Continue with no save file and no active session shows warning cleanly
        game.continue_mission()
        assert game.current_screen_id == SCREEN_MENU

        # Start, apply intervention, save
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        drain = next(
            t for row in game.city_state.grid for t in row if t.tile_type == "drainage" and t.drain_clogged
        )
        game.city_state.selected_tile = (drain.row, drain.col)
        game.interventions_panel.trigger_intervention(0)
        saved_budget = game.city_state.budget_lakhs
        game.save_mission()
        assert tmp_save.exists()
    finally:
        clear_font_cache()
        pygame.quit()

    # Continue from saved file in fresh game instance
    game2 = FloodlineGame(headless=True)
    try:
        game2.continue_mission()
        assert game2.current_screen_id == SCREEN_PREPARATION
        assert game2.city_state.budget_lakhs == saved_budget
        assert len(game2.city_state.intervention_history) == 1
    finally:
        clear_font_cache()
        pygame.quit()

    # Corrupted / incomplete save files never crash or corrupt CityState
    cs = CityState()
    tmp_bad_json = tmp_path / "bad.json"
    tmp_bad_json.write_text("{not valid json", encoding="utf-8")
    assert cs.load_from_file(tmp_bad_json) is False
    assert cs.budget_lakhs == 120
    assert len(cs.grid) == 15

    tmp_incomplete = tmp_path / "incomplete.json"
    tmp_incomplete.write_text('{"city_name": "Broken", "grid": []}', encoding="utf-8")
    assert cs.load_from_file(tmp_incomplete) is False
    assert cs.city_name == "Navapur"
