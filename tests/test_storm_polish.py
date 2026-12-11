"""Tests for storm simulation telemetry consistency, interventions, pause/restart, and results."""

import numpy as np
import pygame

from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import SCREEN_RESULTS, SCREEN_STORM, clear_font_cache
from simulation.flood_engine import (
    DRY_DEPTH_THRESHOLD_M,
    FLOOD_THRESHOLD_M,
    compute_storm_summary,
    run_flood_simulation,
)


def test_flooded_tile_and_district_submerged_cell_consistency() -> None:
    cs = CityState()
    # Before storm: zero depth means zero flooded tiles and zero district submerged cells
    zero_summary = compute_storm_summary(cs, np.zeros((15, 15), dtype=np.float32))
    assert zero_summary["flooded_tiles"] == 0
    assert zero_summary["flooded_roads"] == 0
    assert zero_summary["flooded_buildings"] == 0
    assert all(dm["flooded_tiles"] == 0 for dm in zero_summary["district_metrics"].values())

    # After simulation: total flooded tiles equals exact sum of district submerged cells
    sim = run_flood_simulation(cs, rainfall_mm=145.0, steps=12)
    summary = sim["summary"]
    district_sum = sum(dm["flooded_tiles"] for dm in summary["district_metrics"].values())
    assert district_sum == summary["flooded_tiles"]

    land_sum = sum(dm["land_tiles"] for dm in summary["district_metrics"].values())
    assert land_sum == summary["land_tiles"]

    # Check progressive step monotonicity (last frame >= first frame mean depth)
    assert float(sim["frames"][-1].mean()) > float(sim["frames"][0].mean())


def test_flooded_road_and_home_counts_match_threshold() -> None:
    cs = CityState()
    sim = run_flood_simulation(cs, rainfall_mm=160.0, steps=10)
    final_grid = sim["final_depth_grid_m"]
    summary = sim["summary"]

    expected_roads = 0
    expected_homes = 0
    for r in range(cs.grid_size):
        for c in range(cs.grid_size):
            t = cs.grid[r][c]
            d = float(final_grid[r, c])
            if t.tile_type == "road" and d >= FLOOD_THRESHOLD_M and (not t.road_raised or d >= 0.9):
                expected_roads += 1
            elif t.tile_type == "residential" and d >= FLOOD_THRESHOLD_M:
                expected_homes += 1

    assert summary["flooded_roads"] == expected_roads
    assert summary["flooded_buildings"] == expected_homes


def test_all_four_interventions_affect_simulation_outcomes() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    rain_mm = 450.0

    # Baseline (no interventions)
    cs_base = CityState()
    base_sim = run_flood_simulation(cs_base, rainfall_mm=rain_mm, steps=8)
    base_summary = base_sim["summary"]
    base_depth = base_sim["final_depth_grid_m"]

    # 1. Clean Drains in South/Central reduces surrounding flood depth
    cs_drain = CityState()
    clogged = next(t for row in cs_drain.grid[8:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
    ok, _ = apply_tile_intervention(cs_drain, clogged.row, clogged.col, specs["clean_drains"])
    assert ok
    drain_sim = run_flood_simulation(cs_drain, rainfall_mm=rain_mm, steps=8)
    assert float(drain_sim["final_depth_grid_m"].mean()) < float(base_depth.mean())

    # 2. Build Retention Pond reduces nearby flood depth and flooded tiles
    cs_pond = CityState()
    empty = next(t for row in cs_pond.grid[8:] for t in row if t.tile_type == "empty")
    ok, _ = apply_tile_intervention(cs_pond, empty.row, empty.col, specs["build_retention_pond"])
    assert ok
    pond_sim = run_flood_simulation(cs_pond, rainfall_mm=rain_mm, steps=8)
    assert float(pond_sim["final_depth_grid_m"].mean()) < float(base_depth.mean())

    # 3. Raise Road on a flooded road reduces flooded_roads
    cs_road = CityState()
    flooded_road = next(
        cs_road.grid[r][c]
        for r in range(cs_road.grid_size)
        for c in range(cs_road.grid_size)
        if cs_road.grid[r][c].tile_type == "road" and float(base_depth[r, c]) >= FLOOD_THRESHOLD_M
    )
    ok, _ = apply_tile_intervention(cs_road, flooded_road.row, flooded_road.col, specs["raise_road"])
    assert ok
    road_sim = run_flood_simulation(cs_road, rainfall_mm=rain_mm, steps=8)
    assert road_sim["summary"]["flooded_roads"] < base_summary["flooded_roads"]

    # 4. Relocate Residents on a flooded residential tile reduces households_affected & boosts population_protected
    cs_reloc = CityState()
    flooded_res = next(
        cs_reloc.grid[r][c]
        for r in range(cs_reloc.grid_size)
        for c in range(cs_reloc.grid_size)
        if cs_reloc.grid[r][c].tile_type == "residential" and float(base_depth[r, c]) >= FLOOD_THRESHOLD_M
    )
    ok, _ = apply_tile_intervention(cs_reloc, flooded_res.row, flooded_res.col, specs["relocate_residents"])
    assert ok
    reloc_sim = run_flood_simulation(cs_reloc, rainfall_mm=rain_mm, steps=8)
    assert reloc_sim["summary"]["households_affected"] < base_summary["households_affected"]
    assert reloc_sim["summary"]["population_protected"] > base_summary["population_protected"]


def test_storm_pause_resume_restart_and_results_consistency() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.switch_screen(SCREEN_STORM)
        storm = game.storm_screen

        # Before start: live telemetry is zeroed across city and districts
        assert storm.live_summary["flooded_tiles"] == 0
        assert all(dm["flooded_tiles"] == 0 for dm in storm.live_summary["district_metrics"].values())

        # Start storm and advance halfway
        storm.start_storm()
        assert storm.is_running is True
        game.update(1.5)
        elapsed_mid = storm.elapsed
        assert elapsed_mid > 0.0

        # Pause: elapsed and depth must remain frozen across updates
        storm.toggle_pause()
        assert storm.is_running is False
        assert storm.btn_pause.text == "Resume"
        depth_paused = storm.current_depth_grid.copy()
        game.update(1.0)
        assert storm.elapsed == elapsed_mid
        assert np.array_equal(storm.current_depth_grid, depth_paused)

        # Resume and advance
        storm.toggle_pause()
        assert storm.is_running is True
        assert storm.btn_pause.text == "Pause"
        game.update(0.8)
        assert storm.elapsed > elapsed_mid

        # Restart resets progress back to 0 and runs fresh
        storm.start_storm()
        assert storm.elapsed == 0.0
        assert storm.is_running is True
        assert storm.is_complete is False

        # Run to completion and verify Storm live_summary == Results summary
        for _ in range(30):
            game.update(0.4)
        assert storm.is_complete is True
        assert storm.live_summary == storm.sim_data["summary"]

        # Underlying tile types must remain untouched by water visualization
        assert all(
            t.tile_type in ("residential", "road", "park", "drainage", "empty", "water")
            for row in game.city_state.grid
            for t in row
        )

        # Transition to ResultsScreen and verify identical values
        storm._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        res_summary = game.results_screen._get_summary()
        assert res_summary == storm.sim_data["summary"]
        assert res_summary["budget_remaining_lakhs"] == game.city_state.budget_lakhs
        game.update(0.1)
        game.draw()

        # Sanity check dry threshold constant used in map renderer
        assert DRY_DEPTH_THRESHOLD_M < FLOOD_THRESHOLD_M
    finally:
        clear_font_cache()
        pygame.quit()
