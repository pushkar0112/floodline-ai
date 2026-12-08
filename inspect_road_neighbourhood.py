
from game.city_map import CityMap

city = CityMap(seed=42)

X, Y = 3, 0

print("ROAD INTERVENTION NEIGHBOURHOOD")
print("=" * 65)

for ny in range(Y, min(15, Y + 3)):
    for nx in range(max(0, X - 1), min(15, X + 2)):
        tile = city.get_tile(nx, ny)

        print(
            f"Cell ({nx:2}, {ny:2}) | "
            f"Type: {tile.tile_type:12} | "
            f"Elevation: {tile.elevation:.3f} | "
            f"Drainage: {tile.drainage_capacity:5.1f} | "
            f"Population: {tile.population}"
        )

    print("-" * 65)
