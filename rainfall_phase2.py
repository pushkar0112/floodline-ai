"""Reproduce the Phase 2 rainfall audit and unmodified simulator sensitivity runs."""
import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_dataset import CityMap, run_flood_simulation

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/real_world/phase2_v1"
OUT = ROOT / "results/phase2_v1"
EVENTS = {"sep2022": ("2022-09-03", "2022-09-06", "2022-09-05T03:00"),
          "oct2024": ("2024-10-20", "2024-10-23", "2024-10-22T03:00")}
MODELS = {"era5": 0.25, "era5_land": 0.1}
DEV_SEEDS = [81000001, 81000002]
HOLDOUT_SEEDS = [82000001, 82000002]
HOUR = timedelta(hours=1)


def complete_sums(hours, width):
    result = {}
    for end in sorted(hours):
        values = [hours.get(end - i * HOUR) for i in range(width)]
        if all(v is not None for v in values):
            result[end] = math.fsum(values)
    return result


def acquire(event, model, start, end):
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(dict(
        latitude=12.97, longitude=77.59, start_date=start, end_date=end,
        hourly="precipitation", models=model, timezone="GMT",
        cell_selection="nearest", elevation="nan"))
    path = RAW / f"{event}_{model}.json"
    manifest = path.with_suffix(".manifest.json")
    cached = path.exists()
    blob = path.read_bytes() if cached else subprocess.check_output(
        ["curl.exe", "-fsS", "--max-time", "35", "--max-filesize", "50000", url])
    digest = hashlib.sha256(blob).hexdigest()
    data = json.loads(blob)
    if data["utc_offset_seconds"] != 0 or data["hourly_units"] != {
        "time": "iso8601", "precipitation": "mm"
    }:
        raise ValueError("Expected hourly precipitation in mm, UTC")
    hours = {}
    for label, value in zip(data["hourly"]["time"], data["hourly"]["precipitation"], strict=True):
        stamp = datetime.fromisoformat(label)
        if stamp.tzinfo or stamp != stamp.replace(minute=0, second=0, microsecond=0) or stamp in hours:
            raise ValueError(f"Invalid hour label {label}")
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid precipitation at {label}")
        hours[stamp] = value
    expected = {datetime.fromisoformat(start) + i * HOUR for i in range(96)}
    if hours.keys() != expected:
        raise ValueError("Unexpected response time coverage")
    if cached:
        meta = json.loads(manifest.read_text())
        if meta["sha256"] != digest or meta["url"] != url:
            raise ValueError("Cached source differs from provenance")
    else:
        meta = dict(url=url, sha256=digest, access_utc=datetime.now(timezone.utc).isoformat(),
                    model=model, nominal_degrees=MODELS[model], latitude=data["latitude"],
                    longitude=data["longitude"], cadence="hourly UTC", units="mm preceding hour",
                    source="ECMWF Copernicus reanalysis via Open-Meteo",
                    license="CC BY 4.0", terms="https://open-meteo.com/en/terms")
        with path.open("xb") as file:
            file.write(blob)
        manifest.write_text(json.dumps(meta, indent=2))
    return hours, meta


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data/flood_dataset.npz") as baseline:
        synthetic = baseline["rainfall_mm"]
        used = set(baseline["city_seed"]) | {987654}
    assert len(set(DEV_SEEDS + HOLDOUT_SEEDS)) == 4
    assert not used.intersection(DEV_SEEDS + HOLDOUT_SEEDS)
    summaries, sensitivity, window_rows, unavailable = [], [], [], []
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)

    def ecdf(values, label):
        ranks = np.arange(1, len(values) + 1) / len(values)
        for panel in (ax, zoom):
            panel.step(np.sort(values), ranks, where="post", label=label)

    ecdf(synthetic, "V1 synthetic")
    for event, (start, end, reference) in EVENTS.items():
        for model in MODELS:
            hours, provenance = acquire(event, model, start, end)
            rolling = complete_sums(hours, 3)
            daily = complete_sums(hours, 24)
            if not rolling or not daily:
                unavailable.append(dict(event=event, model=model, missing_hours=sum(v is None for v in hours.values())))
                continue
            reference_end = datetime.fromisoformat(reference)
            aligned_peaks = [value for stamp, value in rolling.items()
                             if reference_end - 21 * HOUR <= stamp <= reference_end]
            aligned_peak = max(aligned_peaks) if len(aligned_peaks) == 22 else None
            end_peak = max(rolling, key=rolling.get)
            peak = rolling[end_peak]
            nonoverlap = []
            for stamp, total in rolling.items():
                if (stamp - datetime.fromisoformat(start)) % (3 * HOUR) == 2 * HOUR:
                    nonoverlap.append(total)
                    window_rows.append(dict(event=event, model=model,
                                            start_utc=(stamp-3*HOUR).isoformat()+"Z",
                                            end_utc=stamp.isoformat()+"Z", mm=total))
            ecdf(nonoverlap, f"{event} {model}")
            summaries.append(dict(event=event, model=model,
                                  point=[provenance["latitude"], provenance["longitude"]],
                                  aligned_24h_mm=daily.get(datetime.fromisoformat(reference)),
                                  maximum_24h_mm=max(daily.values()), aligned_peak_3h_mm=aligned_peak, peak_3h_mm=peak,
                                  peak_3h_end_utc=end_peak.isoformat()+"Z",
                                  disjoint_windows=len(nonoverlap),
                                  disjoint_quantiles_mm=np.quantile(nonoverlap, [0,.5,.95,1]).tolist()))
            for seed in DEV_SEEDS:
                for antecedent_mm in (0, 20):
                    for steps in (12, 48):
                        grid = CityMap(seed=seed).export_grid()
                        for row in grid:
                            for tile in row:
                                tile["water_level"] = antecedent_mm / 1000
                        result = run_flood_simulation(grid, peak, steps=steps)
                        land = np.array([tile["tile_type"] != "lake" for row in grid for tile in row]).reshape(15,15)
                        depth = np.asarray(result["final_depth_grid_m"])[land]
                        sensitivity.append(dict(event=event, model=model, seed=seed,
                                                rain_mm=peak, initial_mm=antecedent_mm, steps=steps,
                                                land_mean_mm=1000*depth.mean(), land_max_mm=1000*depth.max(),
                                                flooded=int(sum(depth >= result["flood_threshold_m"]))))
    for panel in (ax, zoom):
        panel.set(xlabel="Three-hour precipitation (mm)", ylim=(0, 1.03))
        panel.grid(alpha=.25)
    zoom.set_xlim(0, max(s["peak_3h_mm"] for s in summaries)*1.05)
    ax.set_ylabel("Cumulative fraction of scenarios")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rainfall_ecdf.png", dpi=180)
    plt.close(fig)
    for name, rows in (("windows", window_rows), ("simulator", sensitivity)):
        with (OUT / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(events=summaries, unavailable=unavailable, v1_count=len(synthetic),
                  v1_quantiles_mm=np.quantile(synthetic,[0,.5,.95,1]).tolist(),
                  development_seeds=DEV_SEEDS, reserved_seeds=HOLDOUT_SEEDS,
                  development_event_groups=list(EVENTS),
                  reserved_event={"id":"jun2024", "start_utc":"2024-06-01T00:00Z",
                                  "end_utc":"2024-06-05T00:00Z",
                                  "rule":"Exclude all overlapping intervals and source variants from development"})
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
