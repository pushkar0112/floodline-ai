"""Phase 5.0 automated tests: Intelligent Protection Planner, Risk Overlays & Counterfactuals."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pygame

import game.preferences as prefs_mod
import game.settings as settings
from ai.predictor_router import MODEL_MODE_V2_2, predict_with_model_mode
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.protection_planner import (
    OVERLAY_CLOGGED_DRAINAGE,
    OVERLAY_FLOOD_DEPTH,
    OVERLAY_HOUSEHOLD_EXPOSURE,
    OVERLAY_INTERVENTION_ELIGIBILITY,
    OVERLAY_NONE,
    OVERLAY_ROAD_VULNERABILITY,
    PlannerSimulatorCache,
    build_structured_advisor_report,
    compare_candidate_locations,
    compute_risk_overlay_data,
    evaluate_intervention_counterfactual,
)
from game.settings import SCREEN_PREPARATION, WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation


def _click_button(btn) -> None:
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=btn.rect.center))
    btn.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=btn.rect.center))


def test_risk_overlay_values_and_selection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")

    cs = CityState()
    cs.set_rainfall(450.0)
    specs = load_interventions_config()
    cache = PlannerSimulatorCache(maxsize=16)

    # Flood depth risk matches authoritative 12-step simulator
    sim = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
    depth_grid = sim["final_depth_grid_m"]

    ov_none = compute_risk_overlay_data(cs, OVERLAY_NONE, cache=cache)
    assert ov_none["heatmap_matrix"] is None

    ov_depth = compute_risk_overlay_data(cs, OVERLAY_FLOOD_DEPTH, cache=cache)
    mat_d = ov_depth["heatmap_matrix"]
    assert mat_d is not None and mat_d.shape == (15, 15)
    for r in range(15):
        for c in range(15):
            if cs.grid[r][c].tile_type != "water" and float(depth_grid[r, c]) >= FLOOD_THRESHOLD_M:
                assert float(mat_d[r, c]) >= 0.5

    # Household exposure marks occupied residential >=0.45m high and non-residential masked (-1)
    ov_exp = compute_risk_overlay_data(cs, OVERLAY_HOUSEHOLD_EXPOSURE, cache=cache)
    mat_e = ov_exp["heatmap_matrix"]
    assert mat_e is not None
    for r in range(15):
        for c in range(15):
            t = cs.grid[r][c]
            if t.tile_type != "residential":
                assert float(mat_e[r, c]) < -0.5
            elif float(depth_grid[r, c]) >= FLOOD_THRESHOLD_M:
                assert float(mat_e[r, c]) >= 0.68

    # Clogged drainage highlights clogged drains >= 0.85, clean drains < 0.35
    ov_drain = compute_risk_overlay_data(cs, OVERLAY_CLOGGED_DRAINAGE, cache=cache)
    mat_dr = ov_drain["heatmap_matrix"]
    assert mat_dr is not None
    for r in range(15):
        for c in range(15):
            t = cs.grid[r][c]
            if t.tile_type == "drainage":
                if t.drain_clogged:
                    assert float(mat_dr[r, c]) >= 0.85
                else:
                    assert 0.0 <= float(mat_dr[r, c]) < 0.35

    # Road vulnerability marks submerged unraised roads >= 0.70
    ov_road = compute_risk_overlay_data(cs, OVERLAY_ROAD_VULNERABILITY, cache=cache)
    mat_rd = ov_road["heatmap_matrix"]
    assert mat_rd is not None
    for r in range(15):
        for c in range(15):
            t = cs.grid[r][c]
            if t.tile_type == "road" and float(depth_grid[r, c]) >= FLOOD_THRESHOLD_M:
                assert float(mat_rd[r, c]) >= 0.70

    # Eligibility overlay highlights valid targets accurately
    ov_elig = compute_risk_overlay_data(
        cs, OVERLAY_INTERVENTION_ELIGIBILITY, active_spec=specs[0], cache=cache
    )
    elig_map = ov_elig["placement_eligibility"]
    assert elig_map is not None
    assert sum(1 for v in elig_map.values() if v) == sum(
        1 for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged
    )

    # Interactive overlay selection on CityPreparationScreen
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission(mission_id="mission_2")
        game.prep_screen.dismiss_briefing()
        for mode_id, ov_btn in game.prep_screen.overlay_buttons:
            _click_button(ov_btn)
            assert game.prep_screen.active_overlay_mode == mode_id
            game.prep_screen.draw(surface)
    finally:
        clear_font_cache()
        pygame.quit()


def test_counterfactual_simulator_parity_non_mutation_and_costs() -> None:
    cs = CityState()
    cs.set_rainfall(450.0)
    specs = {s.id: s for s in load_interventions_config()}

    # Pick flooded occupied residential for relocation + retention pond plot + drain + road
    sim_base = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
    base_grid = sim_base["final_depth_grid_m"]

    res_tile = next(
        t for row in cs.grid for t in row
        if t.tile_type == "residential" and not t.residents_relocated and float(base_grid[t.row, t.col]) >= FLOOD_THRESHOLD_M
    )
    pond_tile = next(
        t for row in cs.grid for t in row
        if t.tile_type in ("empty", "park") and not t.has_retention_pond and t.row >= 10
    )
    drain_tile = next(
        t for row in cs.grid for t in row
        if t.tile_type == "drainage" and t.drain_clogged and t.row >= 10
    )
    road_tile = next(
        t for row in cs.grid for t in row
        if t.tile_type == "road" and not t.road_raised and float(base_grid[t.row, t.col]) >= FLOOD_THRESHOLD_M
    )

    before_snapshot = cs.to_dict()
    before_rev = cs.revision

    # Run counterfactual previews across all 4 intervention types
    for spec_id, tile in (
        ("clean_drains", drain_tile),
        ("build_retention_pond", pond_tile),
        ("raise_road", road_tile),
        ("relocate_residents", res_tile),
    ):
        spec = specs[spec_id]
        cf = evaluate_intervention_counterfactual(cs, tile.row, tile.col, spec)
        assert cf["valid"] is True
        assert cf["cost_lakhs"] == spec.cost_lakhs
        assert cf["budget_before_lakhs"] == 120
        assert cf["budget_remaining_lakhs"] == 120 - spec.cost_lakhs

        # Verify zero mutation and zero budget deduction on cs during preview!
        assert cs.to_dict() == before_snapshot
        assert cs.revision == before_rev
        assert cs.budget_lakhs == 120
        assert len(cs.intervention_history) == 0

        # Parity check: apply to an isolated copy & compare 12-step simulation output
        clone = CityState()
        clone.load_from_dict(before_snapshot)
        ok, _ = apply_tile_intervention(clone, tile.row, tile.col, spec)
        assert ok is True
        actual_after = run_flood_simulation(clone, rainfall_mm=450.0, steps=12)["summary"]
        assert cf["projected_affected_households"] == actual_after["households_affected"]
        assert cf["projected_flooded_homes"] == actual_after["flooded_buildings"]
        assert cf["projected_flooded_roads"] == actual_after["flooded_roads"]
        assert cf["projected_flooded_tiles"] == actual_after["flooded_tiles"]


def test_relocation_accounting_and_investment_efficiency() -> None:
    cs = CityState()
    cs.set_rainfall(450.0)
    specs = {s.id: s for s in load_interventions_config()}
    sim_base = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
    base_grid = sim_base["final_depth_grid_m"]

    # Flooded residential tile -> positive households protected, zero physical water change
    flooded_res = next(
        t for row in cs.grid for t in row
        if t.tile_type == "residential" and not t.residents_relocated and float(base_grid[t.row, t.col]) >= FLOOD_THRESHOLD_M
    )
    cf_reloc = evaluate_intervention_counterfactual(cs, flooded_res.row, flooded_res.col, specs["relocate_residents"])
    assert cf_reloc["is_relocation"] is True
    assert cf_reloc["households_relocated"] == flooded_res.households
    assert cf_reloc["people_relocated"] == flooded_res.population
    assert cf_reloc["projected_households_protected"] == flooded_res.households
    assert cf_reloc["mean_depth_reduction_m"] == 0.0
    assert cf_reloc["peak_depth_reduction_m"] == 0.0
    expected_eff = round(specs["relocate_residents"].cost_lakhs / flooded_res.households, 2)
    assert cf_reloc["efficiency_lakhs_per_household"] == expected_eff

    # Dry residential tile -> relocated counts households/people, projected exposure protection is 0 (no double/false count)
    dry_res = next(
        t for row in cs.grid for t in row
        if t.tile_type == "residential" and not t.residents_relocated and float(base_grid[t.row, t.col]) < FLOOD_THRESHOLD_M
    )
    cf_dry = evaluate_intervention_counterfactual(cs, dry_res.row, dry_res.col, specs["relocate_residents"])
    assert cf_dry["households_relocated"] == dry_res.households
    assert cf_dry["projected_households_protected"] == 0
    assert cf_dry["efficiency_lakhs_per_household"] is None
    assert "No measurable" in cf_dry["efficiency_label"]


def test_candidate_location_comparison_no_auto_deploy_and_advisor_tags() -> None:
    cs = CityState()
    cs.set_rainfall(450.0)
    specs = {s.id: s for s in load_interventions_config()}

    # Pick 3 distinct residential tiles (2 flooded in South/Central, 1 dry) -> best must be highest households flooded
    sim_base = run_flood_simulation(cs, rainfall_mm=450.0, steps=12)
    base_grid = sim_base["final_depth_grid_m"]
    flooded_res = [
        t for row in cs.grid for t in row
        if t.tile_type == "residential" and float(base_grid[t.row, t.col]) >= FLOOD_THRESHOLD_M
    ]
    flooded_res.sort(key=lambda t: t.households, reverse=True)
    dry_res = next(
        t for row in cs.grid for t in row
        if t.tile_type == "residential" and float(base_grid[t.row, t.col]) < FLOOD_THRESHOLD_M
    )
    picks = [
        (flooded_res[1].row, flooded_res[1].col),
        (dry_res.row, dry_res.col),
        (flooded_res[0].row, flooded_res[0].col),
    ]
    comp = compare_candidate_locations(cs, picks, specs["relocate_residents"])
    assert len(comp["evaluations"]) == 3
    assert comp["best_location"] == (flooded_res[0].row, flooded_res[0].col)
    # Comparison never mutates or spends budget
    assert cs.budget_lakhs == 120
    assert len(cs.intervention_history) == 0

    # Advisor report clearly distinguishes SIMULATOR, HEURISTIC, and CNN
    cnn_pred = predict_with_model_mode(cs, cs.rainfall_mm, mode=MODEL_MODE_V2_2)
    advisor = build_structured_advisor_report(cs, cnn_pred, model_mode=MODEL_MODE_V2_2)
    cats = {item["category"] for item in advisor["entries"]}
    assert "SIMULATOR" in cats
    assert "HEURISTIC" in cats
    assert "CNN" in cats
    assert any("advisory only" in item["text"].lower() for item in advisor["entries"] if item["category"] == "CNN")


def test_full_map_orthographic_and_save_load_compatibility(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    save_path = tmp_path / "saved_mission.json"
    monkeypatch.setattr(settings, "SAVE_FILE", save_path)

    for renderer_mode in ("isometric", "orthographic"):
        monkeypatch.setenv("FLOODLINE_MAP_RENDERER", renderer_mode)
        game = FloodlineGame(headless=True)
        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        try:
            game.start_new_mission(mission_id="mission_2")
            game.prep_screen.dismiss_briefing()
            assert game.map_renderer_mode == renderer_mode

            # Open Full Map and cycle overlays + compare top 3 candidates without spending
            game.enter_prep_full_map()
            assert game.full_map.active is True
            _click_button(game.full_map.btn_overlay)
            assert game.prep_screen.active_overlay_mode == OVERLAY_FLOOD_DEPTH
            game.full_map.draw(surface, game.full_map_nav)

            # Top 3 compare via InterventionsPanel
            comp = game.interventions_panel.compare_top_candidates(open_modal=True)
            assert len(comp["evaluations"]) == 3
            assert game.city_state.budget_lakhs == 120
            game.full_map.draw(surface, game.full_map_nav)
            game.interventions_panel.close_comparison_modal()

            # Preview & cancel leaves ₹0 spent and saves cleanly
            _click_button(game.full_map.btn_exit)
            assert game.full_map.active is False
            game.city_state.save_to_file(save_path)
            reloaded = CityState()
            assert reloaded.load_from_file(save_path) is True
            assert reloaded.budget_lakhs == 120
        finally:
            clear_font_cache()
            pygame.quit()
