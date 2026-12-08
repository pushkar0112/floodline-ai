from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

city = CityMap(seed=42)

tests = [
    ("Zero rainfall", 0, 12),
    ("Minimum rainfall", 1, 12),
    ("Normal rainfall", 100, 12),
    ("Heavy rainfall", 600, 12),
    ("Extreme rainfall", 2000, 12),
]

print("FLOOD ENGINE BOUNDARY TEST")
print("-" * 55)

for name, rainfall, steps in tests:
    result = run_flood_simulation(
        city.export_grid(),
        rainfall_mm=rainfall,
        steps=steps
    )

    grid = result["final_depth_grid_m"]
    values = [value for row in grid for value in row]

    minimum = min(values)
    maximum = max(values)

    print(
        f"{name:20} | "
        f"Rain: {rainfall:4} mm | "
        f"Min: {minimum:.4f} m | "
        f"Max: {maximum:.4f} m"
    )

    assert minimum >= 0, "Negative water depth detected!"
    assert all(value == value for value in values), "NaN detected!"
    assert all(value != float("inf") for value in values), "Infinity detected!"

print("-" * 55)
print("RESULT: PASSED")