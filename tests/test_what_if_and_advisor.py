"""Tests for Phase 9: What-If Comparison, Intervention History, Advisor, and missing AI handling."""

from pathlib import Path
import numpy as np
import pygame

from ai.inference import predict_flood_depth
from game.game_state import CityState
from game.intelligence_centre import (
    IntelligenceCentreScreen,
    build_commissioner_advisor_notes,
)
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from game.ui_components import ToastManager
from game.what_if_screen import WhatIfComparisonScreen, compute_what_if_comparison


def test_zero_intervention_scenario_reports_no_measurable_improvement() -> None:
    cs = CityState()
    baseline_pred = predict_flood_depth(cs.to_baseline_city_state_dict(), cs.rainfall_mm)
    current_pred = predict_flood_depth(cs, cs.rainfall_mm)

    comp = compute_what_if_comparison(cs, baseline_pred, current_pred)
    assert comp["available"] is True
    assert comp["interventions_performed"] == 0
    assert comp["budget_spent_lakhs"] == 0
    assert comp["mean_depth_delta_m"] == 0.0
    assert comp["high_risk_delta"] == 0
    assert comp["households_delta"] == 0
    assert comp["has_measurable_improvement"] is False
    assert comp["status_message"] == "No measurable improvement yet"


def test_no_improvement_scenario_never_invents_positive_result() -> None:
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}
    road = next(t for row in cs.grid[:5] for t in row if t.tile_type == "road")
    apply_tile_intervention(cs, road.row, road.col, specs["raise_road"])

    # Simulate an AI model returning identical predictions before & after
    identical_pred = predict_flood_depth(cs.to_baseline_city_state_dict(), cs.rainfall_mm)
    comp = compute_what_if_comparison(cs, identical_pred, identical_pred)

    assert comp["available"] is True
    assert comp["interventions_performed"] == 1
    assert comp["budget_spent_lakhs"] == specs["raise_road"].cost_lakhs
    assert comp["has_measurable_improvement"] is False
    assert comp["status_message"] == "No measurable improvement yet"


def test_before_after_comparison_and_intervention_history(tmp_path: Path) -> None:
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}

    drain = next(t for row in cs.grid[8:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
    empty = next(t for row in cs.grid[8:] for t in row if t.tile_type == "empty")
    road = next(t for row in cs.grid[8:] for t in row if t.tile_type == "road")
    res = next(t for row in cs.grid[8:] for t in row if t.tile_type == "residential")

    assert apply_tile_intervention(cs, drain.row, drain.col, specs["clean_drains"])[0]
    assert apply_tile_intervention(cs, empty.row, empty.col, specs["build_retention_pond"])[0]
    assert apply_tile_intervention(cs, road.row, road.col, specs["raise_road"])[0]
    assert apply_tile_intervention(cs, res.row, res.col, specs["relocate_residents"])[0]

    assert len(cs.intervention_history) == 4
    first = cs.intervention_history[0]
    assert first["intervention_type"] == "Clean Drains"
    assert first["district"] == drain.district_id
    assert (first["row"], first["col"]) == (drain.row, drain.col)
    assert first["cost_lakhs"] == specs["clean_drains"].cost_lakhs
    assert "Drain cleared" in first["effect_applied"]

    summary = cs.get_intervention_summary()
    assert summary["clean_drains"] == 1
    assert summary["build_retention_pond"] == 1
    assert summary["raise_road"] == 1
    assert summary["relocate_residents"] == 1
    assert summary["total"] == 4
    expected_spent = (
        specs["clean_drains"].cost_lakhs
        + specs["build_retention_pond"].cost_lakhs
        + specs["raise_road"].cost_lakhs
        + specs["relocate_residents"].cost_lakhs
    )
    assert summary["budget_spent_lakhs"] == expected_spent

    # Verify save/load preserves intervention_history
    save_file = tmp_path / "hist_save.json"
    cs.save_to_file(save_file)
    cs2 = CityState()
    assert cs2.load_from_file(save_file) is True
    assert len(cs2.intervention_history) == 4

    # Verify before-and-after comparison detects genuine improvement
    b_pred = predict_flood_depth(cs.to_baseline_city_state_dict(), cs.rainfall_mm)
    c_pred = predict_flood_depth(cs, cs.rainfall_mm)
    comp = compute_what_if_comparison(cs, b_pred, c_pred)
    assert comp["available"] is True
    assert comp["has_measurable_improvement"] is True
    assert comp["prepared_mean_depth_m"] < comp["baseline_mean_depth_m"]
    assert comp["prepared_households_affected"] < comp["baseline_households_affected"]


def test_commissioner_advisor_explanations() -> None:
    cs = CityState()
    pred = predict_flood_depth(cs, rainfall_mm=145.0)

    # Select a clogged drain in South district
    clogged_south = next(t for row in cs.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
    cs.selected_tile = (clogged_south.row, clogged_south.col)

    notes = build_commissioner_advisor_notes(cs, pred)
    assert len(notes) == 3
    assert "South District" in notes[0]
    assert "clogged" in notes[1].lower()
    assert "drain" in notes[2].lower()

    # Advisor notes remain distinct from raw model recommendations
    assert notes != pred["recommendations"]


def test_missing_ai_output_handling_in_logic_and_screens() -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        toast = ToastManager()

        # Logic handles None / partial dicts safely
        comp_none = compute_what_if_comparison(cs, None, None)
        assert comp_none["available"] is False
        assert comp_none["status_message"] == "AI prediction data unavailable"

        comp_bad = compute_what_if_comparison(cs, {"depth_grid_m": "bad"}, {"risk_grid": np.zeros((3, 3))})
        assert comp_bad["available"] is False

        notes_none = build_commissioner_advisor_notes(cs, None)
        assert len(notes_none) == 3
        assert "unavailable" in notes_none[0].lower()

        # Screens render cleanly even if AI output is missing or partial
        intel = IntelligenceCentreScreen(cs, toast, lambda _: None)
        intel.prediction = None
        intel.draw(surface)
        intel.prediction = {"is_demo": False, "district_risks": {}}
        intel.draw(surface)

        what_if = WhatIfComparisonScreen(cs, toast, lambda _: None)
        what_if.baseline_pred = None
        what_if.current_pred = None
        what_if.comparison = compute_what_if_comparison(cs, None, None)
        what_if.draw(surface)
    finally:
        clear_font_cache()
        pygame.quit()
