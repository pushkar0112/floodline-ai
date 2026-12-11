"""Integration contract and headless end-to-end screen flow tests."""

import numpy as np
from ai.inference import predict_flood_depth
from game.game_state import CityState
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
from simulation.flood_engine import run_flood_simulation


def test_ai_prediction_and_simulation_contracts() -> None:
    cs = CityState()
    pred = predict_flood_depth(cs, rainfall_mm=145.0)
    assert pred["is_demo"] is True
    assert pred["depth_grid_m"].shape == (15, 15)
    assert pred["risk_grid"].shape == (15, 15)
    assert pred["depth_grid_m"].dtype == np.float32
    assert set(pred["district_risks"].keys()) == {"NORTH", "CENTRAL", "SOUTH"}

    sim = run_flood_simulation(cs, rainfall_mm=145.0, steps=10)
    assert sim["is_demo"] is False
    assert sim["source"] == "NUMERICAL_SIMULATOR_V1"
    assert len(sim["frames"]) == 10
    assert sim["final_depth_grid_m"].shape == (15, 15)
    assert 0 <= sim["summary"]["resilience_score"] <= 100


def test_full_headless_screen_walkthrough() -> None:
    game = FloodlineGame(headless=True)
    try:
        assert game.current_screen_id == SCREEN_MENU
        game.update(0.016)
        game.draw()

        game.start_new_mission()
        assert game.current_screen_id == SCREEN_PREPARATION
        game.update(0.016)
        game.draw()

        for sid in (SCREEN_INTELLIGENCE, SCREEN_WHAT_IF, SCREEN_STORM):
            game.switch_screen(sid)
            game.update(0.016)
            game.draw()

        game.storm_screen.start_storm()
        for _ in range(25):
            game.update(0.4)
            game.draw()
        assert game.storm_screen.is_complete is True

        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.update(0.2)
        game.draw()
    finally:
        clear_font_cache()
        import pygame

        pygame.quit()
