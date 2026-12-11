"""Phase 14A: Safe integration tests using synthetic fixtures and mock model/engine outputs."""

from pathlib import Path
import numpy as np
import pygame

import ai.inference as ai_inf
import game.intelligence_centre as intel_mod
import game.storm_screen as storm_mod
import game.what_if_screen as what_if_mod
from game.game_state import CityState
from game.intelligence_centre import IntelligenceCentreScreen
from game.results_screen import ResultsScreen
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from game.storm_screen import StormSimulationScreen
from game.ui_components import ToastManager
from game.what_if_screen import WhatIfComparisonScreen
from simulation.flood_engine import normalize_simulation_output, validate_simulation_output
from tests.fixtures.synthetic_integration_fixtures import (
    make_inf_grid,
    make_invalid_dimension_grid,
    make_missing_fields_ai_prediction,
    make_missing_fields_simulation_result,
    make_nan_grid,
    make_negative_depth_grid,
    make_synthetic_ai_prediction,
    make_synthetic_simulation_result,
)


def test_synthetic_valid_ai_and_simulation_consumed_by_all_screens(monkeypatch) -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        toast = ToastManager()
        synthetic_pred = make_synthetic_ai_prediction(rainfall_mm=145.0, is_demo=False)
        ok, reason = ai_inf.validate_prediction_output(synthetic_pred, grid_size=15)
        assert ok, reason

        monkeypatch.setattr(intel_mod, "predict_flood_depth", lambda state, rain: synthetic_pred)
        monkeypatch.setattr(what_if_mod, "predict_flood_depth", lambda state, rain: synthetic_pred)

        intel = IntelligenceCentreScreen(cs, toast, lambda _: None)
        assert intel.prediction["is_demo"] is False
        assert intel.prediction["source"] == "OPENVINO_MODEL"
        intel.draw(surface)

        what_if = WhatIfComparisonScreen(cs, toast, lambda _: None)
        assert what_if.comparison["available"] is True
        assert what_if.comparison["is_demo"] is False
        what_if.draw(surface)

        synthetic_sim = make_synthetic_simulation_result(steps=6)
        ok_sim, sim_reason = validate_simulation_output(synthetic_sim, grid_size=15)
        assert ok_sim, sim_reason
        monkeypatch.setattr(storm_mod, "run_flood_simulation", lambda state, rainfall_mm, steps=12: synthetic_sim)

        storm = StormSimulationScreen(cs, toast, lambda _: None)
        storm.start_storm()
        assert storm.sim_data["is_demo"] is False
        assert storm.sim_data["source"] == "FLOOD_ENGINE_V1"
        for _ in range(30):
            storm.update(0.35)
        assert storm.is_complete is True
        storm.draw(surface)

        storm._go_to_results()
        results = ResultsScreen(cs, lambda: None, lambda _: None)
        results.on_enter()
        assert results._get_summary() == storm.sim_data["summary"]
        assert results._get_summary()["is_demo"] is False
        results.draw(surface)
    finally:
        clear_font_cache()
        pygame.quit()


def test_invalid_ai_outputs_rejected_and_fallback_visible(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "mock_model.xml"
    model_file.write_text("<net/>", encoding="utf-8")
    cs = CityState()

    assert ai_inf.validate_prediction_output(make_missing_fields_ai_prediction())[0] is False

    for bad_grid, expected_token in (
        (make_invalid_dimension_grid(), "shape"),
        (make_nan_grid(), "non-finite"),
        (make_inf_grid(), "non-finite"),
        (make_negative_depth_grid(), "negative"),
    ):
        monkeypatch.setattr(
            ai_inf,
            "_load_compiled_openvino_model",
            lambda path, g=bad_grid: (lambda inputs: [g]),
        )
        pred = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
        assert pred["is_demo"] is True
        assert pred["source"] == "DEMO_PLACEHOLDER"
        assert expected_token in (pred["fallback_reason"] or "").lower()


def test_invalid_or_failing_simulation_triggers_visible_demo_fallback(monkeypatch) -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        toast = ToastManager()

        # Validate rejection of bad dimensions, NaN, Inf, and negative flood depths
        for bad_grid, expected_token in (
            (make_invalid_dimension_grid(), "shape"),
            (make_nan_grid(), "nan"),
            (make_inf_grid(), "nan"),
            (make_negative_depth_grid(), "negative"),
        ):
            bad_sim = {
                "source": "FLOOD_ENGINE_V1",
                "is_demo": False,
                "final_depth_grid_m": bad_grid,
            }
            ok, reason = validate_simulation_output(bad_sim, grid_size=15)
            assert not ok and expected_token in reason.lower()

            norm = normalize_simulation_output(bad_sim, cs, rainfall_mm=145.0, steps=6)
            assert norm["is_demo"] is True
            assert norm["source"] == "DEMO_FALLBACK"
            assert expected_token in (norm["fallback_reason"] or "").lower()

        # Partial valid output (missing frames & summary) preserves is_demo=False cleanly
        partial_sim = make_missing_fields_simulation_result()
        norm_partial = normalize_simulation_output(partial_sim, cs, rainfall_mm=145.0, steps=5)
        assert norm_partial["is_demo"] is False
        assert norm_partial["source"] == "FLOOD_ENGINE_V1"
        assert len(norm_partial["frames"]) == 5
        assert norm_partial["summary"]["flooded_tiles"] == 66

        # External simulation raising an exception triggers visible fallback on StormScreen
        def _boom(state, rainfall_mm, steps=12):
            raise RuntimeError("solver diverged")

        monkeypatch.setattr(storm_mod, "run_flood_simulation", _boom)
        storm = StormSimulationScreen(cs, toast, lambda _: None)
        storm.start_storm()
        assert storm.sim_data["is_demo"] is True
        assert storm.sim_data["source"] == "DEMO_FALLBACK"
        assert "solver diverged" in (storm.sim_data["fallback_reason"] or "").lower()
        assert "demo fallback" in toast.message.lower()
        storm.draw(surface)

        # Malformed summary values (negative flooded_tiles or resilience > 100) rejected
        bad_summary_sim = {
            "source": "FLOOD_ENGINE_V1",
            "is_demo": False,
            "final_depth_grid_m": np.full((15, 15), 0.3, dtype=np.float32),
            "summary": {"flooded_tiles": -5, "resilience_score": 150},
        }
        ok_s, s_reason = validate_simulation_output(bad_summary_sim, grid_size=15)
        assert not ok_s and "non-negative" in s_reason.lower()
        norm_bad_s = normalize_simulation_output(bad_summary_sim, cs, rainfall_mm=145.0, steps=4)
        assert norm_bad_s["is_demo"] is True
        assert norm_bad_s["source"] == "DEMO_FALLBACK"
    finally:
        clear_font_cache()
        pygame.quit()
