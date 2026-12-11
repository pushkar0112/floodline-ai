"""Unit tests for the four interventions, validation rules, and budget checks."""

from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from simulation.flood_engine import apply_intervention


def test_all_four_interventions_validate_and_apply() -> None:
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}
    assert set(specs.keys()) == {
        "clean_drains",
        "build_retention_pond",
        "raise_road",
        "relocate_residents",
    }

    clogged = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
    empty = next(t for row in cs.grid for t in row if t.tile_type == "empty")
    road = next(t for row in cs.grid for t in row if t.tile_type == "road")
    res = next(t for row in cs.grid for t in row if t.tile_type == "residential")

    # Wrong tile fails without spending budget
    ok, _ = apply_tile_intervention(cs, res.row, res.col, specs["clean_drains"])
    assert not ok
    assert cs.budget_lakhs == 120

    # Valid Clean Drains
    ok, _ = apply_tile_intervention(cs, clogged.row, clogged.col, specs["clean_drains"])
    assert ok and not clogged.drain_clogged
    assert cs.budget_lakhs == 120 - specs["clean_drains"].cost_lakhs

    # Valid Build Retention Pond
    ok, _ = apply_tile_intervention(cs, empty.row, empty.col, specs["build_retention_pond"])
    assert ok and empty.has_retention_pond

    # Valid Raise Road
    elev_before = road.elevation_m
    ok, _ = apply_tile_intervention(cs, road.row, road.col, specs["raise_road"])
    assert ok and road.road_raised and road.elevation_m > elev_before

    # Valid Relocate Residents
    ok, _ = apply_tile_intervention(cs, res.row, res.col, specs["relocate_residents"])
    assert ok and res.residents_relocated


def test_insufficient_budget_rejected() -> None:
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}
    empty = next(t for row in cs.grid for t in row if t.tile_type == "empty")
    cs.budget_lakhs = 5
    ok, msg = apply_tile_intervention(cs, empty.row, empty.col, specs["build_retention_pond"])
    assert not ok
    assert "Insufficient budget" in msg
    assert cs.budget_lakhs == 5


def test_district_apply_intervention_contract() -> None:
    cs = CityState()
    res = apply_intervention(cs, "SOUTH", "clean_drains")
    assert res["ok"] is True
    assert res["district_id"] == "SOUTH"
    assert res["budget_remaining"] < 120
