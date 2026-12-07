"""Unit tests for intervention placement validation."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.city_map import CityMap
from game.budget import Budget
from game.interventions import is_valid_placement, get_intervention, INTERVENTIONS
from game import settings


def _find_tile_of_type(city_map, tile_type):
    for row in city_map.tiles:
        for t in row:
            if t.tile_type == tile_type:
                return t
    return None


def test_intervention_count():
    assert len(INTERVENTIONS) == 4


def test_clean_drain_valid_on_drain():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_DRAIN)
    assert tile is not None
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_CLEAN_DRAIN, tile, budget.current)
    assert valid is True


def test_clean_drain_invalid_on_house():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_HOUSE)
    assert tile is not None
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_CLEAN_DRAIN, tile, budget.current)
    assert valid is False


def test_retention_pond_valid_on_empty():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_EMPTY)
    assert tile is not None
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_RETENTION_POND, tile, budget.current)
    assert valid is True


def test_raise_road_valid_on_road():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_ROAD)
    assert tile is not None
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_RAISE_ROAD, tile, budget.current)
    assert valid is True


def test_relocate_valid_on_house():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_HOUSE)
    assert tile is not None
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_RELOCATE, tile, budget.current)
    assert valid is True


def test_duplicate_intervention_invalid():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_DRAIN)
    assert tile is not None
    tile.apply_intervention(settings.INTERVENTION_CLEAN_DRAIN)
    budget = Budget()
    valid, reason = is_valid_placement(settings.INTERVENTION_CLEAN_DRAIN, tile, budget.current)
    assert valid is False
    assert "already" in reason.lower() or "duplicate" in reason.lower()


def test_insufficient_budget_invalid():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_DRAIN)
    assert tile is not None
    budget = Budget()
    budget.current = 100  # not enough for 2000
    valid, reason = is_valid_placement(settings.INTERVENTION_CLEAN_DRAIN, tile, budget.current)
    assert valid is False
    assert "budget" in reason.lower() or "insufficient" in reason.lower()


def test_apply_intervention_updates_tile():
    cm = CityMap(seed=1)
    tile = _find_tile_of_type(cm, settings.TILE_DRAIN)
    assert tile is not None
    before_blockage = tile.drainage_blockage
    tile.apply_intervention(settings.INTERVENTION_CLEAN_DRAIN)
    assert tile.intervention == settings.INTERVENTION_CLEAN_DRAIN
    assert tile.drainage_blockage == 0.0


def test_export_grid_size():
    cm = CityMap(seed=1)
    grid = cm.export_grid()
    assert len(grid) == 15
    assert all(len(row) == 15 for row in grid)
    # Each cell is a dict with expected keys
    cell = grid[0][0]
    assert "tile_type" in cell
    assert "elevation" in cell
    assert "population" in cell