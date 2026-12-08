
from game.city_map import CityMap
from game import settings
from simulation.flood_engine import run_flood_simulation

STEPS = 12

# Test interventions under different rainfall conditions.
RAINFALL_SCENARIOS = [
    ("Normal", 100),
    ("Moderate", 300),
    ("Heavy", 600),
    ("Extreme", 1000),
]

TARGETS = [
    ("Clean drain", settings.INTERVENTION_CLEAN_DRAIN, 9, 9),
    ("Retention pond", settings.INTERVENTION_RETENTION_POND, 13, 1),
    ("Raise road", settings.INTERVENTION_RAISE_ROAD, 3, 0),
    ("Relocate residents", settings.INTERVENTION_RELOCATE, 6, 0),
]


def simulate(city, rainfall_mm):
    return run_flood_simulation(
        city.export_grid(),
        rainfall_mm=rainfall_mm,
        steps=STEPS
    )


def neighbourhood_values(grid, x, y):
    values = []

    for ny in range(max(0, y - 1), min(15, y + 2)):
        for nx in range(max(0, x - 1), min(15, x + 2)):
            values.append(grid[ny][nx])

    return values


def mean(values):
    return sum(values) / len(values)


print("INTERVENTION TEST UNDER MULTIPLE RAINFALL CONDITIONS")
print("=" * 85)

for scenario_name, rainfall_mm in RAINFALL_SCENARIOS:

    print(f"\n{'#' * 85}")
    print(f"SCENARIO: {scenario_name} | Rainfall: {rainfall_mm} mm")
    print("#" * 85)

    for name, intervention_id, x, y in TARGETS:

        # Create identical city maps for a fair comparison.
        before_city = CityMap(seed=42)
        after_city = CityMap(seed=42)

        before = simulate(before_city, rainfall_mm)

        tile = after_city.get_tile(x, y)
        assert tile is not None

        tile.apply_intervention(intervention_id)

        after = simulate(after_city, rainfall_mm)

        before_grid = before["final_depth_grid_m"]
        after_grid = after["final_depth_grid_m"]

        before_local = neighbourhood_values(before_grid, x, y)
        after_local = neighbourhood_values(after_grid, x, y)

        before_target = before_grid[y][x]
        after_target = after_grid[y][x]

        before_local_mean = mean(before_local)
        after_local_mean = mean(after_local)

        before_city_mean = before["summary"]["mean_land_depth_m"]
        after_city_mean = after["summary"]["mean_land_depth_m"]

        before_population = before["summary"]["population_affected"]
        after_population = after["summary"]["population_affected"]

        print(f"\n{name} at ({x}, {y})")
        print("-" * 70)

        print(
            f"Target depth:       "
            f"{before_target:.4f} -> {after_target:.4f} m "
            f"(change: {after_target - before_target:+.4f} m)"
        )

        print(
            f"Local mean:         "
            f"{before_local_mean:.4f} -> {after_local_mean:.4f} m "
            f"(change: {after_local_mean - before_local_mean:+.4f} m)"
        )

        print(
            f"City mean:          "
            f"{before_city_mean:.4f} -> {after_city_mean:.4f} m"
        )

        print(
            f"Population affected: "
            f"{before_population} -> {after_population}"
        )

        # Relocation should change exposure, not water depth.
        if intervention_id == settings.INTERVENTION_RELOCATE:
            assert before_grid == after_grid, (
                "Relocation unexpectedly changed water depth!"
            )

            assert after_population <= before_population, (
                "Relocation increased affected population!"
            )

            print("Relocation check: PASSED")

print("\n" + "=" * 85)
print("MULTI-RAINFALL INTERVENTION TEST: COMPLETED")
