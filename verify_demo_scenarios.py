"""Reproduce the demonstration scenarios from the shipped model and simulator.

Prints (and optionally saves) the exact numbers used in docs/DEMO_SCRIPT.md so
the demonstration can be re-run and checked rather than trusting a screenshot.

Run from the project root:

    .venv\\Scripts\\python verify_demo_scenarios.py
"""
from __future__ import annotations

import json
from pathlib import Path

from ai.flood_predictor import FloodPredictor
from advisor import recommend
from game.city_map import CityMap
from scenario_tools import historical_peak
from simulation.flood_engine import run_flood_simulation

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "demo_scenarios.json"

RAINFALL_CASES = [0.0, 6.4, 9.7, 100.0, 300.0, 600.0, 1000.0]


def summary_of(prediction: dict) -> dict:
    summary = prediction["summary"]
    return {
        "flooded_cells": summary["flooded_cells"],
        "land_cells": summary["land_cells"],
        "flooded_roads": summary["flooded_roads"],
        "flooded_buildings": summary["flooded_buildings"],
        "affected_population": summary["affected_population"],
        "residential_population": summary["residential_population"],
        "mean_depth_m": round(summary["mean_depth_m"], 4),
        "max_depth_m": round(summary["max_depth_m"], 4),
        "inference_ms": round(prediction["performance"]["inference_ms"], 4),
    }


def main() -> None:
    predictor = FloodPredictor()
    report = {"backend": predictor.backend_name, "city_seed": 42,
              "rainfall_curve": [], "historical": {}, "intervention": {},
              "advisor": {}}

    for rainfall in RAINFALL_CASES:
        prediction = predictor.predict(CityMap(seed=42), rainfall)
        entry = {"rainfall_mm": rainfall, **summary_of(prediction)}
        report["rainfall_curve"].append(entry)
        print(f"{rainfall:7.1f} mm | flooded {entry['flooded_cells']:3d}/"
              f"{entry['land_cells']} | roads {entry['flooded_roads']:3d} | "
              f"residents {entry['affected_population']:5d} | mean "
              f"{entry['mean_depth_m']:.3f} m | {entry['inference_ms']:.3f} ms")

    for event in ("sep2022", "oct2024"):
        mm, end = historical_peak(event)
        prediction = predictor.predict(CityMap(seed=42), mm)
        report["historical"][event] = {
            "rainfall_mm": mm, "window_end_utc": end,
            **summary_of(prediction),
        }
        print(f"{event}: {mm} mm / 3 h to {end} -> "
              f"{prediction['summary']['flooded_cells']} flooded cells")

    # Documented intervention sequence at the demonstration storm.
    city = CityMap(seed=42)
    baseline = predictor.predict(city, 600)
    for x, y, action in ((1, 0, "clean_drain"), (6, 0, "relocate_residents")):
        city.get_tile(x, y).apply_intervention(action)
    modified = predictor.predict(city, 600)
    simulated_baseline = run_flood_simulation(CityMap(seed=42), 600)["summary"]
    simulated_modified = run_flood_simulation(city, 600)["summary"]

    report["intervention"] = {
        "actions": [{"x": 1, "y": 0, "action": "clean_drain", "cost": 2000},
                    {"x": 6, "y": 0, "action": "relocate_residents", "cost": 8000}],
        "spent": 10_000,
        "model_before": summary_of(baseline),
        "model_after": summary_of(modified),
        "simulator_before": simulated_baseline,
        "simulator_after": simulated_modified,
    }
    before, after = baseline["summary"], modified["summary"]
    print(f"intervention: flooded {before['flooded_cells']} -> "
          f"{after['flooded_cells']}, residents "
          f"{before['affected_population']} -> {after['affected_population']}, "
          f"mean {before['mean_depth_m']:.3f} -> {after['mean_depth_m']:.3f} m")

    plan = recommend(CityMap(seed=42), 600, 50_000, predictor)
    report["advisor"] = {"rainfall_mm": 600, "budget": 50_000, "plan": plan,
                         "total_cost": sum(a["cost"] for a in plan)}
    for action in plan:
        print(f"  A: {action['action']} ({action['x']},{action['y']}) "
              f"Rs.{action['cost']} exposure -{action['avoided_exposure']} "
              f"cells -{action['fewer_flooded']} "
              f"local +{action['max_local_increase_mm']:.3f} mm")

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
