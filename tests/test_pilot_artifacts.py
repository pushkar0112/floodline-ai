import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("size",[15,30])
def test_metric_pilot(size):
    with np.load(ROOT/f"results/bellandur_v1/grid_{size}.npz") as grid:
        assert grid["epsg"]==32643 and size*grid["cell_m"]==750
        assert grid["elevation_m"].shape==(size,size)
        assert not grid["elevation_missing"].any()
        for key in ["water","building","landuse"]:
            assert grid[key].min()>=0 and grid[key].max()<=1+1e-9


def test_station_provenance_and_periods():
    folder=ROOT/"data/real_world/noaa_isd_v1"
    for file in folder.glob("bengaluru_*.csv"):
        assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix(".manifest.json").read_text())["sha256"]
    with (folder/"event_reports.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert {r["mm"] for r in rows if r["end_utc"]=="2022-09-05T03:00:00Z" and r["hours"]=="24"}=={"132.0","131.6"}
    assert all(r["end_utc"].startswith(("2022-09","2024-10")) for r in rows)

