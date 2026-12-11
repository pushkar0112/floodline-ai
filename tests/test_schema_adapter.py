"""Tests for Phase 1 deterministic CityState -> Reference grid schema adapter."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import pytest
import numpy as np

from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from simulation.schema_adapter import (
    CLOGGED_DRAIN_BLOCKAGE,
    CLEAN_TILE_BLOCKAGE,
    MAIN_TO_REFERENCE_TILE_TYPE,
    SURFACE_PERMEABILITY_BY_TILE_TYPE,
    SchemaValidationError,
    city_state_to_reference_grid,
)

REFERENCE_ROOT = Path("/Users/pushkarbhuyar/Documents/floodline-friend-review")


def _find_tile(city_state: CityState, tile_type: str, **predicates):
    for row in city_state.grid:
        for tile in row:
            if tile.tile_type != tile_type:
                continue
            if all(getattr(tile, k) == v for k, v in predicates.items()):
                return tile
    raise AssertionError(f"No tile found for tile_type={tile_type!r}, predicates={predicates}")


def _load_reference_encode_v2_1():
    enc_v2_path = REFERENCE_ROOT / "ai" / "encoding_v2.py"
    enc_v21_path = REFERENCE_ROOT / "ai" / "encoding_v2_1.py"
    try:
        has_ref = enc_v2_path.exists() and enc_v21_path.exists()
    except OSError:
        has_ref = False
    if not has_ref:
        pytest.skip("Reference V2.1 encoder not accessible in this environment")

    saved_modules = {k: v for k, v in sys.modules.items() if k == "ai" or k.startswith("ai.")}
    saved_path = list(sys.path)
    try:
        for key in list(saved_modules):
            sys.modules.pop(key, None)
        sys.path.insert(0, str(REFERENCE_ROOT))

        spec_pkg = importlib.util.spec_from_file_location("ai", REFERENCE_ROOT / "ai" / "__init__.py")
        pkg_mod = importlib.util.module_from_spec(spec_pkg)
        sys.modules["ai"] = pkg_mod
        assert spec_pkg.loader is not None
        spec_pkg.loader.exec_module(pkg_mod)

        spec_v2 = importlib.util.spec_from_file_location("ai.encoding_v2", enc_v2_path)
        mod_v2 = importlib.util.module_from_spec(spec_v2)
        sys.modules["ai.encoding_v2"] = mod_v2
        assert spec_v2.loader is not None
        spec_v2.loader.exec_module(mod_v2)

        spec_v21 = importlib.util.spec_from_file_location("ai.encoding_v2_1", enc_v21_path)
        mod_v21 = importlib.util.module_from_spec(spec_v21)
        sys.modules["ai.encoding_v2_1"] = mod_v21
        assert spec_v21.loader is not None
        spec_v21.loader.exec_module(mod_v21)
        return mod_v21.encode_city_v2_1
    finally:
        for key in [k for k in sys.modules if k == "ai" or k.startswith("ai.")]:
            sys.modules.pop(key, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


def test_all_six_tile_types_and_coordinates_and_districts():
    cs = CityState()
    ref_grid = city_state_to_reference_grid(cs)

    assert len(ref_grid) == 15
    assert all(len(row) == 15 for row in ref_grid)

    seen_ref_types = set()
    coords = set()
    for r in range(15):
        for c in range(15):
            src = cs.grid[r][c]
            dst = ref_grid[r][c]
            seen_ref_types.add(dst["tile_type"])
            coords.add((dst["y"], dst["x"]))

            assert dst["x"] == c
            assert dst["y"] == r
            assert dst["row"] == r
            assert dst["col"] == c
            assert dst["district"] == src.district_id
            assert dst["district_id"] == src.district_id
            assert dst["tile_type"] == MAIN_TO_REFERENCE_TILE_TYPE[src.tile_type]
            assert dst["original_tile_type"] == src.tile_type
            assert dst["elevation"] == pytest.approx(src.elevation_m, abs=1e-4)
            assert dst["water_level"] == 0.0

    assert coords == {(r, c) for r in range(15) for c in range(15)}
    assert seen_ref_types == {"house", "drain", "lake", "road", "park", "empty"}


def test_drainage_unit_conversion_and_surface_permeability_mapping():
    cs = CityState()
    ref_grid = city_state_to_reference_grid(cs)

    clogged = _find_tile(cs, "drainage", drain_clogged=True)
    clean = _find_tile(cs, "drainage", drain_clogged=False)
    road = _find_tile(cs, "road")
    park = _find_tile(cs, "park")
    empty = _find_tile(cs, "empty")
    water = _find_tile(cs, "water")
    house = _find_tile(cs, "residential")

    assert ref_grid[clogged.row][clogged.col]["drainage_capacity"] == pytest.approx(clogged.drainage_capacity * 100.0)
    assert ref_grid[clogged.row][clogged.col]["drainage_blockage"] == pytest.approx(CLOGGED_DRAIN_BLOCKAGE)
    assert ref_grid[clean.row][clean.col]["drainage_capacity"] == pytest.approx(clean.drainage_capacity * 100.0)
    assert ref_grid[clean.row][clean.col]["drainage_blockage"] == pytest.approx(CLEAN_TILE_BLOCKAGE)

    for tile in (clogged, clean, road, park, empty, water, house):
        adapted = ref_grid[tile.row][tile.col]
        assert adapted["surface_permeability"] == pytest.approx(
            SURFACE_PERMEABILITY_BY_TILE_TYPE[tile.tile_type]
        )


def test_interventions_flags_road_elevation_and_relocation_semantics():
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}

    clogged_drain = _find_tile(cs, "drainage", drain_clogged=True)
    empty_tile = _find_tile(cs, "empty")
    park_tile = _find_tile(cs, "park")
    road_tile = _find_tile(cs, "road")
    house_tile = _find_tile(cs, "residential")

    base_road_elev = road_tile.elevation_m
    base_house_pop = house_tile.population
    base_house_hh = house_tile.households

    # Verify relocation preserves hydrological equivalence while updating exposure flag
    pre_reloc_grid = city_state_to_reference_grid(cs)
    ok, _ = apply_tile_intervention(cs, house_tile.row, house_tile.col, specs["relocate_residents"])
    assert ok
    post_reloc_grid = city_state_to_reference_grid(cs)

    pre_house = pre_reloc_grid[house_tile.row][house_tile.col]
    post_house = post_reloc_grid[house_tile.row][house_tile.col]
    assert post_house["residents_relocated"] is True
    assert post_house["intervention"] == "relocate_residents"
    assert post_house["population"] == base_house_pop
    assert post_house["households"] == base_house_hh
    for hydro_key in ("elevation", "drainage_capacity", "drainage_blockage", "surface_permeability", "water_level"):
        assert post_house[hydro_key] == pre_house[hydro_key]

    # Apply the remaining three interventions
    assert apply_tile_intervention(cs, clogged_drain.row, clogged_drain.col, specs["clean_drains"])[0]
    assert apply_tile_intervention(cs, empty_tile.row, empty_tile.col, specs["build_retention_pond"])[0]
    assert apply_tile_intervention(cs, park_tile.row, park_tile.col, specs["build_retention_pond"])[0]
    assert apply_tile_intervention(cs, road_tile.row, road_tile.col, specs["raise_road"])[0]

    adapted = city_state_to_reference_grid(cs)

    d_drain = adapted[clogged_drain.row][clogged_drain.col]
    assert d_drain["drain_clogged"] is False
    assert d_drain["drainage_blockage"] == 0.0
    assert d_drain["drainage_capacity"] == pytest.approx(92.0)
    assert d_drain["intervention"] == "clean_drain"

    d_empty_pond = adapted[empty_tile.row][empty_tile.col]
    assert d_empty_pond["has_retention_pond"] is True
    assert d_empty_pond["intervention"] == "retention_pond"
    assert d_empty_pond["drainage_capacity"] == pytest.approx(96.0)
    assert d_empty_pond["surface_permeability"] == pytest.approx(0.90)

    d_park_pond = adapted[park_tile.row][park_tile.col]
    assert d_park_pond["has_retention_pond"] is True
    assert d_park_pond["surface_permeability"] == pytest.approx(1.0)

    d_road = adapted[road_tile.row][road_tile.col]
    assert d_road["road_raised"] is True
    assert d_road["intervention"] == "raise_road"
    # Preserves Main's +0.9m exactly without applying +0.5m twice
    assert d_road["elevation"] == pytest.approx(base_road_elev + 0.9, abs=1e-4)
    assert d_road["drainage_capacity"] == pytest.approx(55.0)


def test_deterministic_conversion_and_no_source_mutation():
    cs = CityState()
    before_dict = deepcopy(cs.to_dict())

    first = city_state_to_reference_grid(cs)
    second = city_state_to_reference_grid(cs)
    from_dict = city_state_to_reference_grid(before_dict)

    assert first == second
    assert first == from_dict
    assert cs.to_dict() == before_dict


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["grid"].pop(),  # wrong row count
        lambda d: d["grid"][0].pop(),  # wrong col count
        lambda d: d.update({"grid_size": 14}),  # invalid grid_size
        lambda d: d["grid"][0][0].pop("elevation_m"),  # missing mandatory field
        lambda d: d["grid"][0][0].update({"row": 99}),  # out-of-range coordinate
        lambda d: d["grid"][0][1].update({"row": 0, "col": 0}),  # duplicate coordinate
        lambda d: d["grid"][1][1].update({"row": 2, "col": 2}),  # coordinate mismatch
        lambda d: d["grid"][0][0].update({"elevation_m": float("nan")}),  # NaN
        lambda d: d["grid"][0][0].update({"elevation_m": float("inf")}),  # Inf
        lambda d: d["grid"][0][0].update({"elevation_m": -0.5}),  # negative elevation (no silent clip)
        lambda d: d["grid"][0][0].update({"elevation_m": 12.0}),  # out-of-range elevation (no silent clip)
        lambda d: d["grid"][0][0].update({"drainage_capacity": 50.0}),  # unnormalized drainage (>1.0)
        lambda d: d["grid"][0][0].update({"drainage_capacity": -0.1}),  # negative drainage
        lambda d: d["grid"][0][0].update({"surface_permeability": 1.2}),  # out-of-range permeability
        lambda d: d["grid"][0][0].update({"drainage_blockage": -0.05}),  # out-of-range blockage
        lambda d: d["grid"][0][0].update({"tile_type": "factory"}),  # invalid tile type
        lambda d: d["grid"][0][0].update({"district_id": ""}),  # missing district assignment
        lambda d: d["grid"][0][0].update({"district_id": "WEST"}),  # unknown district
        lambda d: d["grid"][0][0].update({"population": -5}),  # negative population
        lambda d: d["grid"][0][0].update({"households": -1}),  # negative households
        lambda d: d["grid"][0][0].update({"water_depth_m": -0.1}),  # negative water depth
    ],
)
def test_strict_validation_rejects_invalid_inputs_without_clipping(mutator):
    cs = CityState()
    bad_dict = cs.to_dict()
    mutator(bad_dict)

    with pytest.raises(SchemaValidationError):
        city_state_to_reference_grid(bad_dict)

    # Confirm original CityState instance itself remains valid and unaffected
    assert len(city_state_to_reference_grid(cs)) == 15


def test_compatibility_with_reference_v2_1_encoder():
    encode_city_v2_1 = _load_reference_encode_v2_1()
    cs = CityState()
    specs = {s.id: s for s in load_interventions_config()}

    # Baseline dry Navapur state
    baseline_tensor = encode_city_v2_1(city_state_to_reference_grid(cs), 145.0)
    assert baseline_tensor.shape == (11, 15, 15)
    assert baseline_tensor.dtype == np.float32
    assert np.isfinite(baseline_tensor).all()
    assert float(baseline_tensor.min()) >= 0.0
    assert float(baseline_tensor.max()) <= 1.0
    assert np.all(baseline_tensor[5] == 0.0)

    # Relocation invariance under reference V2.1 encoder
    house = _find_tile(cs, "residential")
    assert apply_tile_intervention(cs, house.row, house.col, specs["relocate_residents"])[0]
    relocated_tensor = encode_city_v2_1(city_state_to_reference_grid(cs), 145.0)
    assert np.array_equal(baseline_tensor, relocated_tensor)

    # Apply structural interventions and re-encode
    drain = _find_tile(cs, "drainage", drain_clogged=True)
    pond_site = _find_tile(cs, "empty")
    road = _find_tile(cs, "road")
    assert apply_tile_intervention(cs, drain.row, drain.col, specs["clean_drains"])[0]
    assert apply_tile_intervention(cs, pond_site.row, pond_site.col, specs["build_retention_pond"])[0]
    assert apply_tile_intervention(cs, road.row, road.col, specs["raise_road"])[0]

    prepared_tensor = encode_city_v2_1(city_state_to_reference_grid(cs), 300.0)
    assert prepared_tensor.shape == (11, 15, 15)
    assert prepared_tensor.dtype == np.float32
    assert np.isfinite(prepared_tensor).all()
    assert np.all(prepared_tensor[5] == 0.0)
    # Channel 3 retention_pond & channel 4 raise_road are set on intervened tiles
    assert prepared_tensor[3, pond_site.row, pond_site.col] == 1.0
    assert prepared_tensor[4, road.row, road.col] == 1.0
    # Channel 10 reflects surface_permeability mapping
    assert prepared_tensor[10, pond_site.row, pond_site.col] == pytest.approx(0.90)
