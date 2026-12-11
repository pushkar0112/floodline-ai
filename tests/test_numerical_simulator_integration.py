"""Tests for Phase 2 numerical flood simulator integration, parity, and consistency."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pygame
import pytest

from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import SCREEN_RESULTS, SCREEN_STORM, clear_font_cache
from simulation.flood_engine import (
    DEEP_FLOOD_THRESHOLD_M,
    FLOOD_THRESHOLD_M,
    compute_storm_summary,
    normalize_simulation_output,
    run_flood_simulation,
    validate_simulation_output,
)
from simulation.numerical_solver_v1 import (
    SIMULATION_DURATION_HOURS,
    run_flood_simulation as run_numerical_solver_v1,
)
from simulation.schema_adapter import city_state_to_reference_grid

REFERENCE_SOLVER_PATH = Path("/Users/pushkarbhuyar/Documents/floodline-friend-review/simulation/flood_engine.py")
TEST_RAINFALLS_MM = (0.0, 100.0, 145.0, 195.0, 300.0, 600.0)


def _load_reference_solver():
    try:
        exists = REFERENCE_SOLVER_PATH.exists()
    except OSError:
        exists = False
    if not exists:
        pytest.skip("Reference simulation/flood_engine.py not accessible in this environment")

    spec = importlib.util.spec_from_file_location("ref_flood_engine_v1", REFERENCE_SOLVER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ref_flood_engine_v1"] = mod
    try:
        spec.loader.exec_module(mod)
        return mod.run_flood_simulation
    finally:
        sys.modules.pop("ref_flood_engine_v1", None)


@pytest.mark.parametrize("rainfall_mm", TEST_RAINFALLS_MM)
def test_rainfall_sweep_contracts_determinism_and_lake_outlets(rainfall_mm: float) -> None:
    cs = CityState()
    snapshot_before = deepcopy(cs.to_dict())

    res1 = run_flood_simulation(cs, rainfall_mm=rainfall_mm, steps=12)
    res2 = run_flood_simulation(cs, rainfall_mm=rainfall_mm, steps=12)

    # Strict output contract fields
    assert res1["is_demo"] is False
    assert res1["source"] == "NUMERICAL_SIMULATOR_V1"
    assert res1["fallback_reason"] is None
    assert res1["simulation_duration_hours"] == pytest.approx(SIMULATION_DURATION_HOURS)
    assert res1["timestep_hours"] == pytest.approx(SIMULATION_DURATION_HOURS / 12.0)
    assert res1["flood_threshold_m"] == pytest.approx(FLOOD_THRESHOLD_M)
    assert res1["steps"] == 12
    assert len(res1["frames"]) == 12

    # Validated & normalized seamlessly without reverting to demo
    ok, msg = validate_simulation_output(res1, grid_size=15)
    assert ok, msg
    norm = normalize_simulation_output(res1, cs, rainfall_mm=rainfall_mm, steps=12)
    assert norm["is_demo"] is False
    assert norm["source"] == "NUMERICAL_SIMULATOR_V1"

    # Determinism & source immutability
    assert cs.to_dict() == snapshot_before
    assert np.array_equal(res1["final_depth_grid_m"], res2["final_depth_grid_m"])
    assert res1["summary"] == res2["summary"]

    # Frame & depth bounds + water channels remain 0.0m outlets
    for frame in res1["frames"]:
        assert frame.shape == (15, 15)
        assert np.isfinite(frame).all()
        assert float(frame.min()) >= 0.0
        for r in range(15):
            for c in range(15):
                if cs.grid[r][c].tile_type == "water":
                    assert float(frame[r, c]) == 0.0

    final_depth = res1["final_depth_grid_m"]
    assert final_depth.shape == (15, 15)
    if rainfall_mm == 0.0:
        assert np.all(final_depth == 0.0)
        assert res1["summary"]["flooded_tiles"] == 0
    else:
        assert float(final_depth.max()) > 0.0

    # District consistency
    dm = res1["summary"]["district_metrics"]
    assert res1["district_metrics"] == dm
    assert sum(d["flooded_tiles"] for d in dm.values()) == res1["summary"]["flooded_tiles"]
    assert sum(d["land_tiles"] for d in dm.values()) == res1["summary"]["land_tiles"]


def test_parity_with_reference_numerical_solver() -> None:
    ref_run = _load_reference_solver()
    specs = {s.id: s for s in load_interventions_config()}

    # Build both baseline and intervened Navapur cities
    cs_base = CityState()
    cs_prep = CityState()
    drain = next(t for row in cs_prep.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
    empty = next(t for row in cs_prep.grid[10:] for t in row if t.tile_type == "empty")
    road = next(t for row in cs_prep.grid[10:] for t in row if t.tile_type == "road")
    house = next(t for row in cs_prep.grid[10:] for t in row if t.tile_type == "residential")
    apply_tile_intervention(cs_prep, drain.row, drain.col, specs["clean_drains"])
    apply_tile_intervention(cs_prep, empty.row, empty.col, specs["build_retention_pond"])
    apply_tile_intervention(cs_prep, road.row, road.col, specs["raise_road"])
    apply_tile_intervention(cs_prep, house.row, house.col, specs["relocate_residents"])

    for city in (cs_base, cs_prep):
        ref_grid = city_state_to_reference_grid(city)
        for rainfall_mm in TEST_RAINFALLS_MM:
            expected = ref_run(ref_grid, rainfall_mm=rainfall_mm, steps=12)
            ported = run_numerical_solver_v1(ref_grid, rainfall_mm=rainfall_mm, steps=12)
            facade = run_flood_simulation(city, rainfall_mm=rainfall_mm, steps=12)

            # Exact parity between Reference solver and ported solver
            assert np.array_equal(
                np.asarray(ported["final_depth_grid_m"], dtype=np.float64),
                np.asarray(expected["final_depth_grid_m"], dtype=np.float64),
            )
            for p_frame, e_frame in zip(ported["frames"], expected["frames"]):
                assert np.array_equal(
                    np.asarray(p_frame, dtype=np.float64),
                    np.asarray(e_frame, dtype=np.float64),
                )
            assert ported["summary"] == expected["summary"]

            # Facade matches Reference final depth within float32 precision
            assert np.allclose(
                facade["final_depth_grid_m"],
                np.asarray(expected["final_depth_grid_m"], dtype=np.float32),
                atol=1e-6,
                rtol=0.0,
            )


def test_interventions_and_relocation_hydrological_invariance() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    rain_mm = 450.0
    base = CityState()
    base_res = run_flood_simulation(base, rainfall_mm=rain_mm, steps=12)
    base_depth = base_res["final_depth_grid_m"]
    base_sum = base_res["summary"]

    # 1. Relocation: exact 0.0m water depth delta everywhere, exposure strictly drops
    cs_reloc = CityState()
    res_tile = next(
        cs_reloc.grid[r][c]
        for r in range(10, 15)
        for c in range(15)
        if cs_reloc.grid[r][c].tile_type == "residential" and float(base_depth[r, c]) >= FLOOD_THRESHOLD_M
    )
    orig_pop = res_tile.population
    orig_hh = res_tile.households
    assert apply_tile_intervention(cs_reloc, res_tile.row, res_tile.col, specs["relocate_residents"])[0]
    assert res_tile.population == orig_pop
    assert res_tile.households == orig_hh
    reloc_res = run_flood_simulation(cs_reloc, rainfall_mm=rain_mm, steps=12)
    assert np.array_equal(reloc_res["final_depth_grid_m"], base_depth)
    assert reloc_res["summary"]["households_affected"] == base_sum["households_affected"] - orig_hh
    assert reloc_res["summary"]["population_protected"] == base_sum["population_protected"] + orig_pop

    # 2. Clean drains: lowers local clogged-drain depth & mean land depth
    cs_drain = CityState()
    drain_tile = next(t for row in cs_drain.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
    assert apply_tile_intervention(cs_drain, drain_tile.row, drain_tile.col, specs["clean_drains"])[0]
    drain_res = run_flood_simulation(cs_drain, rainfall_mm=rain_mm, steps=12)
    assert float(drain_res["final_depth_grid_m"][drain_tile.row, drain_tile.col]) < float(
        base_depth[drain_tile.row, drain_tile.col]
    )
    assert float(drain_res["final_depth_grid_m"].mean()) < float(base_depth.mean())

    # 3. Retention pond: lowers local depth and mean city depth without double-applying boost
    cs_pond = CityState()
    pond_tile = next(
        cs_pond.grid[r][c]
        for r in range(10, 15)
        for c in range(15)
        if cs_pond.grid[r][c].tile_type == "empty" and float(base_depth[r, c]) >= FLOOD_THRESHOLD_M
    )
    assert apply_tile_intervention(cs_pond, pond_tile.row, pond_tile.col, specs["build_retention_pond"])[0]
    pond_res = run_flood_simulation(cs_pond, rainfall_mm=rain_mm, steps=12)
    assert float(pond_res["final_depth_grid_m"][pond_tile.row, pond_tile.col]) < float(
        base_depth[pond_tile.row, pond_tile.col]
    )
    assert pond_res["summary"]["flooded_tiles"] <= base_sum["flooded_tiles"]

    # 4. Raise road: keeps +0.9m elevation, drops local & strategic road flooding, preserves 0.90m rule & spillover physics
    cs_road = CityState()
    road_tile = cs_road.grid[11][6]
    assert float(base_depth[road_tile.row, road_tile.col]) >= FLOOD_THRESHOLD_M
    assert apply_tile_intervention(cs_road, road_tile.row, road_tile.col, specs["raise_road"])[0]
    road_res = run_flood_simulation(cs_road, rainfall_mm=rain_mm, steps=12)
    assert float(road_res["final_depth_grid_m"][road_tile.row, road_tile.col]) < float(
        base_depth[road_tile.row, road_tile.col]
    )
    assert road_res["summary"]["flooded_roads"] < base_sum["flooded_roads"]

    # Verify hydraulic displacement tradeoff when raising a road next to lower unraised neighbors
    cs_spill = CityState()
    spill_road = cs_spill.grid[11][2]
    assert apply_tile_intervention(cs_spill, spill_road.row, spill_road.col, specs["raise_road"])[0]
    spill_res = run_flood_simulation(cs_spill, rainfall_mm=rain_mm, steps=12)
    assert float(spill_res["final_depth_grid_m"][spill_road.row, spill_road.col]) < float(
        base_depth[spill_road.row, spill_road.col]
    )
    # Displaced runoff slightly raises at least one orthogonal neighbor
    neighbor_deltas = [
        float(spill_res["final_depth_grid_m"][nr, nc]) - float(base_depth[nr, nc])
        for nr, nc in ((10, 2), (12, 2), (11, 1), (11, 3))
    ]
    assert max(neighbor_deltas) > 0.0

    # Explicit unit check preserving 0.90m threshold for raised roads in compute_storm_summary
    synthetic_grid = np.zeros((15, 15), dtype=np.float32)
    synthetic_grid[road_tile.row, road_tile.col] = 0.60  # >= 0.45m but < 0.90m
    raised_summary = compute_storm_summary(cs_road, synthetic_grid)
    assert raised_summary["flooded_roads"] == 0
    assert raised_summary["flooded_tiles"] == 0
    synthetic_grid[road_tile.row, road_tile.col] = 0.91  # > DEEP_FLOOD_THRESHOLD_M (0.90m)
    assert compute_storm_summary(cs_road, synthetic_grid)["flooded_roads"] == 1


def test_results_screen_baseline_uses_12_steps_matching_storm() -> None:
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.city_state.rainfall_mm = 450.0
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        for _ in range(30):
            game.update(0.4)
        assert game.storm_screen.is_complete

        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.results_screen._refresh_baseline_summary()

        # With zero interventions deployed, 12-step baseline and 12-step storm must match identically
        prepared = game.results_screen._get_summary()
        baseline = game.results_screen._baseline_summary
        assert baseline is not None
        assert prepared["is_demo"] is False
        assert prepared["flooded_tiles"] == baseline["flooded_tiles"]
        assert prepared["flooded_roads"] == baseline["flooded_roads"]
        assert prepared["households_affected"] == baseline["households_affected"]
        assert prepared["population_protected"] == baseline["population_protected"]
        assert prepared["resilience_score"] == baseline["resilience_score"]
        assert prepared["district_metrics"] == baseline["district_metrics"]
    finally:
        clear_font_cache()
        pygame.quit()
