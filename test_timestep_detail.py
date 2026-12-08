from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

city = CityMap(seed=42)

print("DETAILED TIMESTEP COMPARISON")
print("-" * 65)

for steps in [1, 2, 3, 4, 6, 12, 24, 48, 96]:
    result = run_flood_simulation(
        city.export_grid(),
        rainfall_mm=100,
        steps=steps
    )

    values = [
        value
        for row in result["final_depth_grid_m"]
        for value in row
    ]

    print(
        f"Steps: {steps:3} | "
        f"Max: {max(values):.6f} m | "
        f"Mean: {sum(values)/len(values):.6f} m"
    )