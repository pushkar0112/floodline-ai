from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

city = CityMap(seed=42)
rainfall = 100

print("TIMESTEP SENSITIVITY TEST")
print("-" * 55)

for steps in [1, 6, 12, 24, 48]:
    result = run_flood_simulation(
        city.export_grid(),
        rainfall_mm=rainfall,
        steps=steps
    )

    grid = result["final_depth_grid_m"]
    values = [
        value
        for row in grid
        for value in row
    ]

    print(
        f"Steps: {steps:2} | "
        f"Maximum: {max(values):.6f} m | "
        f"Mean: {sum(values)/len(values):.6f} m"
    )

print("-" * 55)