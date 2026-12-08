"""Synthetic hourly fixtures only."""
import pytest
from rainfall_pilot import windows


def sample(values):
    return dict(utc_offset_seconds=0, hourly_units=dict(time="iso8601", precipitation="mm"),
                hourly=dict(time=[f"2022-09-04T{i:02}:00" for i in range(len(values))],
                            precipitation=values))


def test_end_labels_and_missing():
    assert windows(sample([1, 2, 3, None, 0, 0])) == [
        dict(start_utc="2022-09-03T23:00:00Z", end_utc="2022-09-04T02:00:00Z", mm=6)]
    assert not windows(sample([0, 0]))


@pytest.mark.parametrize("value", [-1, float("nan"), True])
def test_invalid(value):
    with pytest.raises(ValueError):
        windows(sample([value]))


def test_duplicate():
    data = sample([0, 0])
    data["hourly"]["time"][1] = data["hourly"]["time"][0]
    with pytest.raises(ValueError):
        windows(data)


def test_units():
    data = sample([1])
    data["hourly_units"]["precipitation"] = "inch"
    with pytest.raises(ValueError):
        windows(data)
