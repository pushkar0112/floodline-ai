"""Contract tests for the V1 encoder, predictor, fallback and advisor.

These cover behaviour the game depends on but that the earlier suite did not
assert directly: the shared 10-channel preprocessing contract, input guards,
the simulator fallback used when OpenVINO is unavailable, and the budget and
justification rules of the recommendation search.
"""
import numpy as np
import pytest

from advisor import recommend
from ai.flood_predictor import FloodPredictor, SimulatorPredictor
from game.city_map import CityMap
from generate_dataset import encode_city
from scenario_tools import historical_peak
from simulation.flood_engine import run_flood_simulation


def _land_mask(grid):
    return np.array(
        [[tile["tile_type"] != "lake" for tile in row] for row in grid]
    )


def test_encode_city_matches_documented_channels():
    grid = CityMap(seed=42).export_grid()
    x = encode_city(grid, 500)

    assert x.shape == (10, 15, 15)
    assert x.dtype == np.float32
    assert x.min() >= 0.0 and x.max() <= 1.0

    elevation = np.array(
        [[t["elevation"] for t in row] for row in grid], dtype=np.float32
    )
    lake = np.array(
        [[t["tile_type"] == "lake" for t in row] for row in grid], dtype=np.float32
    )
    house = np.array(
        [[t["tile_type"] == "house" for t in row] for row in grid], dtype=np.float32
    )

    np.testing.assert_allclose(x[0], elevation / 10.0, atol=1e-6)
    np.testing.assert_array_equal(x[6], lake)
    np.testing.assert_array_equal(x[7], house)
    assert np.allclose(x[9], np.float32(500 / 1000))


def test_encode_city_rejects_wrong_shape_and_wet_city():
    with pytest.raises(ValueError, match="15x15"):
        encode_city([[{}] * 15] * 14, 10.0)

    wet = CityMap(seed=42).export_grid()
    wet[0][0]["water_level"] = 0.05
    with pytest.raises(ValueError, match="dry"):
        encode_city(wet, 10.0)


def test_predictor_depth_tracks_simulator():
    city = CityMap(seed=42)
    grid = city.export_grid()
    result = FloodPredictor().predict(city, 600)
    simulated = run_flood_simulation(grid, 600)
    land = _land_mask(grid)

    predicted = np.asarray(result["final_depth_grid_m"])[land]
    label = np.asarray(simulated["final_depth_grid_m"])[land]

    assert predicted.shape == label.shape
    # Agreement with the simulator, not with any observed flood.
    assert float(np.abs(predicted - label).mean()) < 0.030
    assert result["summary"]["flooded_cells"] > 0
    assert result["performance"]["inference_ms"] > 0


def test_predictor_rejects_unsupported_input():
    city = CityMap(seed=42)
    predictor = FloodPredictor()
    for rainfall in (-1, 1001):
        with pytest.raises(ValueError, match="between 0 and 1000"):
            predictor.predict(city, rainfall)
    city.get_tile(3, 3).water_level = 0.1
    with pytest.raises(ValueError, match="dry"):
        predictor.predict(city, 100)


def test_missing_model_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        FloodPredictor(tmp_path / "absent.xml")


def test_simulator_fallback_reports_engine_results():
    city = CityMap(seed=42)
    output = SimulatorPredictor().predict(city, 450)
    simulated = run_flood_simulation(city, 450)

    np.testing.assert_allclose(
        np.asarray(output["final_depth_grid_m"]),
        np.asarray(simulated["final_depth_grid_m"]),
    )
    assert output["summary"]["land_cells"] == simulated["summary"]["land_tiles"]
    assert output["summary"]["flooded_cells"] == simulated["summary"]["flooded_land_tiles"]
    assert output["summary"]["affected_population"] == simulated["summary"]["population_affected"]
    assert output["source"] == "Numerical simulator fallback"


def test_advisor_plan_respects_budget_and_reports_tradeoffs():
    city = CityMap(seed=42)
    plan = recommend(city, 600, 50_000, FloodPredictor())

    assert plan, "expected at least one budget-feasible action at 600 mm"
    assert sum(action["cost"] for action in plan) <= 50_000

    remaining = run_flood_simulation(city, 600)["summary"]["population_affected"]
    for action in plan:
        assert action["avoided_exposure"] >= 0
        assert action["fewer_flooded"] >= 0
        # Downstream depth increases are recorded, never hidden.
        assert action["max_local_increase_mm"] >= 0
        remaining -= action["avoided_exposure"]
    assert remaining >= 0


def test_advisor_returns_nothing_without_budget():
    assert recommend(CityMap(seed=42), 600, 0, FloodPredictor()) == []


def test_historical_peak_uses_disjoint_three_hour_windows():
    sep_mm, sep_end = historical_peak("sep2022")
    assert (sep_mm, sep_end) == (6.4, "2022-09-06T14:00:00Z")
    assert historical_peak("oct2024")[0] == 9.7
    with pytest.raises(ValueError):
        historical_peak("missing-event")
