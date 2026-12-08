import random
from simulation.flood_engine import _move_water, GRID_SIZE

rng = random.Random(123)
minimum_depth = 0.0
negative_cells = 0

for case in range(1000):
    depth = [
        [rng.uniform(0.0, 1.5) for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    elevation = [
        [rng.uniform(0.0, 5.0) for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    lakes = [
        [False for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]

    updated = _move_water(depth, elevation, lakes)

    for row in updated:
        for value in row:
            minimum_depth = min(minimum_depth, value)
            if value < -1e-9:
                negative_cells += 1

print("NEGATIVE WATER DEPTH TEST")
print("-" * 40)
print("Test cases:", 1000)
print("Negative cells:", negative_cells)
print(f"Minimum depth: {minimum_depth:.12f}")

if negative_cells == 0:
    print("RESULT: PASSED")
else:
    print("RESULT: FAILED")