import numpy as np
import pytest
from simulation.storage_v2 import route
from ai.flood_predictor import FloodPredictor
from game.city_map import CityMap
from advisor import recommend
from scenario_tools import historical_peak


@pytest.mark.parametrize("rain,loss,drain,expected", [(0,0,0,0),(12,2,3,.007),(1,2,1,0)])
def test_flat_balance(rain,loss,drain,expected):
    depth,budget=route(np.zeros((3,4)),50,[rain],infiltration_mm_h=loss,drain_mm_h=drain)
    np.testing.assert_allclose(depth,expected,atol=1e-12)
    assert abs(budget["residual_m3"])<1e-9


def test_closed_slope_transfers_and_converges():
    terrain = [[.01,0]]
    inputs = dict(initial_m=[[.1,0]],interval_s=600)
    runs = [route(terrain,25,[0],step_s=dt,**inputs)[0] for dt in [60,30,15]]
    assert runs[0][0,1]>0
    assert all(abs(v.sum()-.1)<1e-12 and v.min()>=0 for v in runs)
    assert abs(runs[1]-runs[2]).max()<abs(runs[0]-runs[1]).max()


def test_invalid_forcing():
    with pytest.raises(ValueError):
        route([[np.nan]],25,[1])
    with pytest.raises(ValueError):
        route([[0]],25,[-1])


def test_budget_and_unsupported_state():
    model = FloodPredictor()
    city = CityMap(42)
    assert recommend(city,600,0,model)==[]
    city.get_tile(0,0).water_level=.02
    with pytest.raises(ValueError,match="dry"):
        model.predict(city,100)


def test_historical_selection():
    assert historical_peak("sep2022")[0]==6.4
    with pytest.raises(ValueError):
        historical_peak("missing")

