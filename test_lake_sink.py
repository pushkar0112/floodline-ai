from simulation.flood_engine import _move_water, GRID_SIZE

depth = [
    [0.0 for _ in range(GRID_SIZE)]
    for _ in range(GRID_SIZE)
]

elevation = [
    [5.0 for _ in range(GRID_SIZE)]
    for _ in range(GRID_SIZE)
]

lakes = [
    [False for _ in range(GRID_SIZE)]
    for _ in range(GRID_SIZE)
]

# Put water beside a lake.
depth[7][6] = 1.0
elevation[7][6] = 1.0

# Mark the neighbouring cell as a lake.
lakes[7][7] = True
elevation[7][7] = 0.0

before = sum(sum(row) for row in depth)

updated = _move_water(depth, elevation, lakes)

after = sum(sum(row) for row in updated)

print("LAKE ABSORPTION TEST")
print("-" * 40)
print(f"Water before: {before:.6f}")
print(f"Water after:  {after:.6f}")
print(f"Water absorbed: {before - after:.6f}")
print("Source cell after:", updated[7][6])
print("Lake cell after:", updated[7][7])

if after < before and updated[7][7] == 0.0:
    print("RESULT: PASSED")
else:
    print("RESULT: FAILED")