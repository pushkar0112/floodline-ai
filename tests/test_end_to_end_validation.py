"""Phase 10: End-to-end gameplay validation and intervention balancing tests."""

from copy import deepcopy
from pathlib import Path
import pygame

from ai.inference import predict_flood_depth
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation


def test_each_intervention_independently_and_balanced() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    base_cs = CityState()
    rain_mm = 450.0
    base_sim = run_flood_simulation(base_cs, rainfall_mm=rain_mm, steps=10)
    base_sum = base_sim["summary"]
    base_depth = base_sim["final_depth_grid_m"]

    # 1. Clean Drains (South clogged drain): improves local depth, does not clear entire city
    cs_drain = CityState()
    clogged = next(
        t for row in cs_drain.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged
    )
    ok, _ = apply_tile_intervention(cs_drain, clogged.row, clogged.col, specs["clean_drains"])
    assert ok
    assert cs_drain.budget_lakhs == 120 - specs["clean_drains"].cost_lakhs
    assert len(cs_drain.intervention_history) == 1
    drain_sim = run_flood_simulation(cs_drain, rainfall_mm=rain_mm, steps=10)
    assert float(drain_sim["final_depth_grid_m"].mean()) < float(base_depth.mean())
    assert drain_sim["summary"]["flooded_tiles"] > base_sum["flooded_tiles"] * 0.6

    # 2. Build Retention Pond (South empty plot): stronger local absorption, still balanced
    cs_pond = CityState()
    empty = next(t for row in cs_pond.grid[10:] for t in row if t.tile_type == "empty")
    ok, _ = apply_tile_intervention(cs_pond, empty.row, empty.col, specs["build_retention_pond"])
    assert ok
    assert cs_pond.budget_lakhs == 120 - specs["build_retention_pond"].cost_lakhs
    pond_sim = run_flood_simulation(cs_pond, rainfall_mm=rain_mm, steps=10)
    assert float(pond_sim["final_depth_grid_m"].mean()) < float(base_depth.mean())
    assert pond_sim["summary"]["flooded_tiles"] < base_sum["flooded_tiles"]
    assert pond_sim["summary"]["flooded_tiles"] > base_sum["flooded_tiles"] * 0.5

    # 3. Raise Road (strategic South flooded road near corridor): keeps road passable, lowers flooded_roads
    cs_road = CityState()
    f_road = cs_road.grid[11][6]
    assert float(base_depth[f_road.row, f_road.col]) >= FLOOD_THRESHOLD_M
    ok, _ = apply_tile_intervention(cs_road, f_road.row, f_road.col, specs["raise_road"])
    assert ok
    road_sim = run_flood_simulation(cs_road, rainfall_mm=rain_mm, steps=10)
    assert road_sim["summary"]["flooded_roads"] < base_sum["flooded_roads"]

    # 4. Relocate Residents (flooded South residential): protects households without reducing rain depth
    cs_reloc = CityState()
    f_res = next(
        cs_reloc.grid[r][c]
        for r in range(10, 15)
        for c in range(15)
        if cs_reloc.grid[r][c].tile_type == "residential" and float(base_depth[r, c]) >= FLOOD_THRESHOLD_M
    )
    ok, _ = apply_tile_intervention(cs_reloc, f_res.row, f_res.col, specs["relocate_residents"])
    assert ok
    reloc_sim = run_flood_simulation(cs_reloc, rainfall_mm=rain_mm, steps=10)
    assert reloc_sim["summary"]["households_affected"] == base_sum["households_affected"] - f_res.households
    assert reloc_sim["summary"]["population_protected"] == base_sum["population_protected"] + f_res.population


def test_invalid_tile_and_insufficient_budget_leave_state_clean() -> None:
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}
    rev0 = cs.revision

    # None selected tile via panel
    water_tile = next(t for row in cs.grid for t in row if t.tile_type == "water")
    for spec in specs.values():
        ok, _ = apply_tile_intervention(cs, water_tile.row, water_tile.col, spec)
        assert not ok
    assert cs.budget_lakhs == 120
    assert len(cs.intervention_history) == 0
    assert cs.revision == rev0

    # Out of bounds
    ok, _ = apply_tile_intervention(cs, 99, 99, specs["clean_drains"])
    assert not ok

    # Duplicate placement on already-cleaned drain
    clogged = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
    assert apply_tile_intervention(cs, clogged.row, clogged.col, specs["clean_drains"])[0]
    ok, msg = apply_tile_intervention(cs, clogged.row, clogged.col, specs["clean_drains"])
    assert not ok and "already clean" in msg

    # Insufficient budget
    cs.budget_lakhs = 7
    clogged2 = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
    ok, msg = apply_tile_intervention(cs, clogged2.row, clogged2.col, specs["clean_drains"])
    assert not ok and "Insufficient budget" in msg
    assert cs.budget_lakhs == 7


def test_what_if_immediate_update_baseline_immutability_and_save_load(tmp_path: Path) -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        cs = game.city_state
        baseline_copy = deepcopy(cs.baseline_grid_snapshot)

        # Before interventions, What-If reports no improvement
        game.switch_screen(SCREEN_WHAT_IF)
        assert game.what_if_screen.comparison["has_measurable_improvement"] is False
        b_depth_initial = game.what_if_screen.comparison["baseline_mean_depth_m"]
        b_hh_initial = game.what_if_screen.comparison["baseline_households_affected"]

        # Apply an intervention in South District and switch directly to What-If (without calling update() first)
        empty = next(t for row in cs.grid[10:] for t in row if t.tile_type == "empty")
        cs.selected_tile = (empty.row, empty.col)
        ok, _ = game.interventions_panel.trigger_intervention(1)  # Build Retention Pond
        assert ok

        game.switch_screen(SCREEN_WHAT_IF)
        comp = game.what_if_screen.comparison
        assert comp["interventions_performed"] == 1
        assert comp["has_measurable_improvement"] is True
        assert comp["prepared_mean_depth_m"] < comp["baseline_mean_depth_m"]

        # Original baseline must remain untouched
        assert cs.baseline_grid_snapshot == baseline_copy
        assert comp["baseline_mean_depth_m"] == b_depth_initial
        assert comp["baseline_households_affected"] == b_hh_initial

        # Save, mutate, reload, and verify What-If & Intelligence Center reflect saved state
        save_path = tmp_path / "e2e_save.json"
        cs.save_to_file(save_path)

        game2 = FloodlineGame(headless=True)
        assert game2.city_state.load_from_file(save_path) is True
        game2.switch_screen(SCREEN_WHAT_IF)
        game2.switch_screen(SCREEN_INTELLIGENCE)
        assert game2.city_state.budget_lakhs == cs.budget_lakhs
        assert len(game2.city_state.intervention_history) == 1
        assert game2.what_if_screen.comparison["interventions_performed"] == 1
        assert game2.what_if_screen.comparison["has_measurable_improvement"] is True
    finally:
        clear_font_cache()
        pygame.quit()


def test_storm_no_intervention_vs_multi_intervention_outcomes() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    rainfall = 450.0

    # Run 1: No-intervention baseline storm
    game_base = FloodlineGame(headless=True)
    # Run 2: Prepared storm with all 4 interventions deployed strategically
    game_prep = FloodlineGame(headless=True)
    try:
        game_base.start_new_mission()
        game_base.city_state.rainfall_mm = rainfall
        game_base.switch_screen(SCREEN_STORM)
        game_base.storm_screen.start_storm()
        for _ in range(30):
            game_base.update(0.4)
        assert game_base.storm_screen.is_complete
        base_results = game_base.city_state.storm_results
        base_grid = game_base.storm_screen.sim_data["final_depth_grid_m"]

        game_prep.start_new_mission()
        cs = game_prep.city_state
        cs.rainfall_mm = rainfall
        for t in [t for row in cs.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged][:3]:
            apply_tile_intervention(cs, t.row, t.col, specs["clean_drains"])
        for t in [t for row in cs.grid[10:] for t in row if t.tile_type == "empty"][:2]:
            apply_tile_intervention(cs, t.row, t.col, specs["build_retention_pond"])
        for t in (cs.grid[11][6], cs.grid[11][13]):
            assert float(base_grid[t.row, t.col]) >= FLOOD_THRESHOLD_M
            apply_tile_intervention(cs, t.row, t.col, specs["raise_road"])
        for t in [
            cs.grid[r][c]
            for r in range(10, 15)
            for c in range(15)
            if cs.grid[r][c].tile_type == "residential" and float(base_grid[r, c]) >= FLOOD_THRESHOLD_M
        ][:2]:
            apply_tile_intervention(cs, t.row, t.col, specs["relocate_residents"])

        game_prep.switch_screen(SCREEN_STORM)
        game_prep.storm_screen.start_storm()
        for _ in range(30):
            game_prep.update(0.4)
        assert game_prep.storm_screen.is_complete
        prep_results = game_prep.city_state.storm_results

        # Verify identical initial rainfall and meaningfully improved outcomes
        assert game_base.city_state.rainfall_mm == game_prep.city_state.rainfall_mm == rainfall
        assert prep_results["flooded_tiles"] < base_results["flooded_tiles"]
        assert prep_results["flooded_roads"] < base_results["flooded_roads"]
        assert prep_results["households_affected"] < base_results["households_affected"]
        assert prep_results["population_protected"] > base_results["population_protected"]
        assert prep_results["infrastructure_damage_lakhs"] < base_results["infrastructure_damage_lakhs"]
        assert prep_results["resilience_score"] > base_results["resilience_score"]

        # Verify Results screen matches storm telemetry consistently
        game_prep.storm_screen._go_to_results()
        assert game_prep.current_screen_id == SCREEN_RESULTS
        assert game_prep.results_screen._get_summary() == prep_results
        assert (
            sum(dm["flooded_tiles"] for dm in prep_results["district_metrics"].values())
            == prep_results["flooded_tiles"]
        )
    finally:
        clear_font_cache()
        pygame.quit()
