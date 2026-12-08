
import numpy as np

from game.city_map import CityMap
from ai.flood_predictor import FloodPredictor
from simulation.flood_engine import run_flood_simulation


predictor = FloodPredictor()

city = CityMap(seed=987654)

rainfalls = [0, 100, 300, 600, 1000]

print("\nFLOODLINE AI - LIVE INFERENCE TEST")
print("=" * 65)

for rainfall in rainfalls:

    grid = city.export_grid()

    prediction = predictor.predict(
        grid,
        rainfall
    )

    simulation = run_flood_simulation(
        grid,
        rainfall_mm=rainfall,
        steps=12
    )

    predicted = np.asarray(
        prediction["final_depth_grid_m"]
    )

    actual = np.asarray(
        simulation["final_depth_grid_m"]
    )

    land = np.asarray([
        [
            tile["tile_type"] != "lake"
            for tile in row
        ]
        for row in grid
    ])

    error = predicted[land] - actual[land]

    mae = np.abs(error).mean()

    rmse = np.sqrt(
        np.square(error).mean()
    )

    summary = prediction["summary"]
    performance = prediction["performance"]

    print(f"\nRainfall: {rainfall} mm")
    print("-" * 45)

    print(f"AI MAE: {mae * 1000:.3f} mm")
    print(f"AI RMSE: {rmse * 1000:.3f} mm")

    print(
        f"Maximum depth: "
        f"{summary['max_depth_m']:.4f} m"
    )

    print(
        f"Flooded cells: "
        f"{summary['flooded_cells']}"
    )

    print(
        f"Flooded roads: "
        f"{summary['flooded_roads']}"
    )

    print(
        f"Affected residents: "
        f"{summary['affected_population']}"
    )

    print(
        f"Resilience score: "
        f"{summary['resilience_score']:.2f}/100"
    )

    print(
        f"OpenVINO inference: "
        f"{performance['inference_ms']:.4f} ms"
    )

    print(
        f"End-to-end prediction: "
        f"{performance['total_ms']:.4f} ms"
    )

    assert predicted.shape == (15, 15)
    assert np.isfinite(predicted).all()
    assert (predicted >= 0).all()
    assert (predicted[~land] == 0).all()

print("\nLIVE AI INFERENCE: PASSED")
