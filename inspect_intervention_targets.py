
from game.city_map import CityMap

city = CityMap(seed=42)

all_tiles = [
    tile for row in city.tiles for tile in row
]

checks = [
    ("DRAINS", "drain"),
    ("EMPTY LAND", "empty"),
    ("ROADS", "road"),
    ("HOUSES", "house"),
]

for label, tile_type in checks:
    candidates = [
        t for t in all_tiles
        if t.tile_type == tile_type
    ]

    print(f"\n{label}: {len(candidates)} tiles")
    print("-" * 75)

    if tile_type == "drain":
        candidates.sort(
            key=lambda t: t.drainage_blockage,
            reverse=True
        )
    elif tile_type == "empty":
        candidates.sort(
            key=lambda t: t.surface_permeability
        )
    elif tile_type == "house":
        candidates.sort(
            key=lambda t: t.population,
            reverse=True
        )

    for tile in candidates[:5]:
        print(
            f"({tile.x:2},{tile.y:2}) "
            f"elevation={tile.elevation:.2f} "
            f"drainage={tile.drainage_capacity:.1f} "
            f"blockage={tile.drainage_blockage:.2f} "
            f"permeability={tile.surface_permeability:.2f} "
            f"population={tile.population}"
        )
