
import random

from simulation.flood_engine import _move_water, GRID_SIZE

rng = random.Random(42)

largest_loss = 0.0
largest_gain = 0.0
failed_cases = 0

print("WATER REDISTRIBUTION CONSERVATION TEST")
print("-" * 60)

for case in range(1000):
    depth = [
        [rng.uniform(0.0, 1.5) for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    elevation = [
        [rng.uniform(0.0, 5.0) for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    # No lakes: redistribution must conserve all water.
    lakes = [
        [False for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    before = sum(sum(row) for row in depth)

    updated = _move_water(depth, elevation, lakes)

    after = sum(sum(row) for row in updated)

    difference = after - before

    largest_loss = min(largest_loss, difference)
    largest_gain = max(largest_gain, difference)

    if abs(difference) > 1e-9:
        failed_cases += 1

print("Test cases:", 1000)
print("Cases with mass imbalance:", failed_cases)
print(f"Largest water loss: {-largest_loss:.12f} m-cell")
print(f"Largest water gain: {largest_gain:.12f} m-cell")

if failed_cases == 0:
    print("RESULT: PASSED")
else:
    print("RESULT: FAILED")
