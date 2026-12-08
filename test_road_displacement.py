
from game.city_map import CityMap
from game import settings
from simulation.flood_engine import run_flood_simulation

X, Y = 3, 0
RAINFALLS = [100, 300, 600, 1000]

def simulate(city, rainfall):
    return run_flood_simulation(
        city.export_grid(),
        rainfall_mm=rainfall,
        steps=12
    )

def inspect_neighbourhood(grid, x, y):
    for ny in range(y, min(15, y + 3)):
        row = []
        for nx in range(max(0, x - 1), min(15, x + 2)):
            row.append(f"{grid[ny][nx]:.3f}")
        print("  ".join(row))

def neighbourhood_sum(grid, x, y):
    total = 0.0
    for ny in range(y, min(15, y + 3)):
        for nx in range(max(0, x - 1), min(15, x + 2)):
            total += grid[ny][nx]
    return total

for rainfall in RAINFALLS:
    before_city = CityMap(seed=42)
    after_city = CityMap(seed=42)

    before = simulate(before_city, rainfall)

    tile = after_city.get_tile(X, Y)
    tile.apply_intervention(settings.INTERVENTION_RAISE_ROAD)

    after = simulate(after_city, rainfall)

    bg = before["final_depth_grid_m"]
    ag = after["final_depth_grid_m"]

    print("\n" + "=" * 65)
    print(f"RAINFALL: {rainfall} mm")
    print("Neighbourhood before:")
    inspect_neighbourhood(bg, X, Y)

    print("Neighbourhood after:")
    inspect_neighbourhood(ag, X, Y)

    before_sum = neighbourhood_sum(bg, X, Y)
    after_sum = neighbourhood_sum(ag, X, Y)

    print(f"Neighbourhood sum before: {before_sum:.4f} m")
    print(f"Neighbourhood sum after:  {after_sum:.4f} m")
    print(f"Difference:              {after_sum - before_sum:+.4f} m")
