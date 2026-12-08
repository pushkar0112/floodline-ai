
from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

city = CityMap(seed=42).export_grid()

print("RAINFALL SENSITIVITY TEST")
print("-" * 65)

results = {}

for rain in (0, 100, 300, 600, 1000):
    result = run_flood_simulation(
        city,
        rainfall_mm=rain,
        steps=12
    )

    results[rain] = result
    summary = result["summary"]

    print(
        f"{rain:4} mm | "
        f"max={summary['maximum_land_depth_m']:.3f} m | "
        f"mean={summary['mean_land_depth_m']:.3f} m | "
        f"flooded={summary['flooded_land_tiles']}/"
        f"{summary['land_tiles']}"
    )

# Zero rainfall should produce zero water depth.
assert results[0]["summary"]["maximum_land_depth_m"] == 0

# More rainfall should not reduce maximum flood depth.
rainfall_levels = (0, 100, 300, 600, 1000)

for lower, higher in zip(rainfall_levels, rainfall_levels[1:]):
    lower_depth = results[lower]["summary"]["maximum_land_depth_m"]
    higher_depth = results[higher]["summary"]["maximum_land_depth_m"]

    assert lower_depth <= higher_depth, (
        f"Unexpected result: {higher} mm produced less "
        f"maximum depth than {lower} mm"
    )

# Same input must produce exactly the same output.
first = run_flood_simulation(city, rainfall_mm=600, steps=12)
second = run_flood_simulation(city, rainfall_mm=600, steps=12)

assert first["final_depth_grid_m"] == second["final_depth_grid_m"]

print("-" * 65)
print("Rainfall response: PASSED")
print("Determinism: PASSED")
