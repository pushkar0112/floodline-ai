"""Small Bengaluru ERA5 development replay. Run from project root."""
import hashlib
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=12.97&longitude=77.59"
       "&start_date=2022-09-04&end_date=2022-09-06&hourly=precipitation&models=era5")
ROOT = Path(__file__).resolve().parent
GROUP = "bengaluru_era5_20220904_v1"
START = datetime(2022, 9, 4)
H = timedelta(hours=1)


def windows(data):
    if data["utc_offset_seconds"] != 0 or data["hourly_units"] != {
        "time": "iso8601", "precipitation": "mm"
    }:
        raise ValueError("Expected UTC hourly mm")
    values = {}
    series = data["hourly"]
    for stamp, v in zip(series["time"], series["precipitation"], strict=True):
        t = datetime.fromisoformat(stamp)
        if t in values or t != t.replace(minute=0, second=0, microsecond=0) or not START <= t < START+72*H:
            raise ValueError("Duplicate, misaligned or unexpected hour")
        if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0):
            raise ValueError("Invalid precipitation")
        values[t] = v
    rows = []
    for i in range(2, 72, 3):
        end = START+i*H
        block = [values.get(end-j*H) for j in range(3)]
        if None not in block:
            rows.append(dict(start_utc=(end-3*H).isoformat()+"Z",
                             end_utc=end.isoformat()+"Z", mm=math.fsum(block)))
    return rows


def main():
    from ai.flood_predictor import FloodPredictor
    from generate_dataset import CityMap, encode_city, run_flood_simulation

    folder = ROOT/"data/real_world"/GROUP
    out = ROOT/"data/hybrid"/GROUP
    for path in (folder, out):
        path.mkdir(parents=True, exist_ok=True)
    raw = folder/"raw.json"
    manifest = folder/"manifest.json"
    blob = raw.read_bytes() if raw.exists() else subprocess.check_output(
        ["curl.exe", "-fsS", "--max-time", "45", URL])
    digest = hashlib.sha256(blob).hexdigest()
    data = json.loads(blob)
    rows = windows(data)
    if not rows or (data["latitude"], data["longitude"]) != (13, 77.5):
        raise ValueError("No complete windows or unexpected grid point")
    if raw.exists():
        meta = json.loads(manifest.read_text())
        if meta["sha256"] != digest or meta["url"] != URL:
            raise ValueError("Cache mismatch")
    else:
        meta = dict(url=URL, sha256=digest, accessed=datetime.now(timezone.utc).isoformat(),
                    source="Open-Meteo / ECMWF Copernicus ERA5 reanalysis, 0.25 degree, 13N 77.5E",
                    terms="https://open-meteo.com/en/terms",
                    license="Open-Meteo data CC BY 4.0, free API noncommercial",
                    method="Sum preceding-hour precipitation mm over (start,end] UTC. Skip incomplete triples.",
                    skipped=24-len(rows), windows=rows)
        with raw.open("xb") as f:
            f.write(blob)
        manifest.write_text(json.dumps(meta, indent=2))
    seed = 987654
    grid = CityMap(seed=seed).export_grid()
    if any(t["water_level"] != 0 for row in grid for t in row):
        raise ValueError("Dry city required")
    model = FloodPredictor()
    x, y, errors = [], [], []
    for row in rows:
        rain = row["mm"]
        pred = np.asarray(model.predict(grid, rain)["final_depth_grid_m"])
        target = np.asarray(run_flood_simulation(grid, rain, steps=12)["final_depth_grid_m"])
        features = encode_city(grid, rain)
        errors.extend((pred-target)[features[6] < .5])
        x.append(features)
        y.append(target)
    mm = np.array([r["mm"] for r in rows])
    np.savez_compressed(out/"development.npz", X=x, y=np.float32(y), rainfall_mm=mm,
                        end_utc=[r["end_utc"] for r in rows], city_seed=np.full(len(rows), seed),
                        storm_group=np.full(len(rows), GROUP), raw_sha256=digest)
    report = dict(development_only=True, simulator_labels=True, count=len(rows),
                  wet=int(sum(mm>0)), min_mm=float(mm.min()), median_mm=float(np.median(mm)),
                  max_mm=float(mm.max()), land_mae_m=float(np.mean(np.abs(errors))),
                  land_rmse_m=float(np.sqrt(np.mean(np.square(errors)))))
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
