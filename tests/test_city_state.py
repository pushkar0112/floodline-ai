"""Unit tests for CityState, districts, tile types, and save/load persistence."""

from pathlib import Path
from game.game_state import CityState


def test_city_config_loads_15x15_and_three_districts() -> None:
    cs = CityState()
    assert cs.grid_size == 15
    assert len(cs.grid) == 15
    assert all(len(row) == 15 for row in cs.grid)
    assert [d.id for d in cs.districts] == ["NORTH", "CENTRAL", "SOUTH"]

    tile_types = {tile.tile_type for row in cs.grid for tile in row}
    assert tile_types == {"residential", "road", "park", "drainage", "empty", "water"}


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    cs = CityState()
    cs.budget_lakhs = 77
    cs.selected_tile = (10, 4)
    save_file = tmp_path / "mission.json"
    cs.save_to_file(save_file)

    cs2 = CityState()
    assert cs2.load_from_file(save_file) is True
    assert cs2.budget_lakhs == 77
    assert cs2.selected_tile == (10, 4)
    assert len(cs2.baseline_grid_snapshot) == 15
