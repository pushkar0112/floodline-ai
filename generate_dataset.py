"""Export paired city tensors and simulated final depths. Run from project root.
Synthetic prototype only; not measured flood observations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from game.city_map import CityMap
from game import settings
from simulation.flood_engine import run_flood_simulation

ROOT = Path(__file__).resolve().parent
CHANNELS = ['elevation', 'drainage_capacity', 'drainage_blockage',
            'retention_pond', 'raised_road', 'relocated_residents',
            'water_channel', 'residential', 'impervious_road', 'rainfall']
ELEVATION_SCALE = 10.0
DRAINAGE_SCALE = 100.0
RAINFALL_SCALE = 1000.0
STEPS = 12
DURATION_HOURS = 3.0
THRESHOLD_M = 0.45


def encode_city(grid, rainfall_mm):
    """Shared provisional preprocessing; use this exact function at inference."""
    if len(grid) != 15 or any(len(row) != 15 for row in grid):
        raise ValueError('Expected a 15x15 grid')
    x = np.zeros((10, 15, 15), dtype=np.float32)
    for row_id, row in enumerate(grid):
        for col_id, t in enumerate(row):
            typ, iv = t['tile_type'], t.get('intervention')
            x[:, row_id, col_id] = [
                t['elevation'] / ELEVATION_SCALE,
                t['drainage_capacity'] / DRAINAGE_SCALE,
                t['drainage_blockage'],
                iv == 'retention_pond', iv == 'raise_road',
                iv == 'relocate_residents', typ == 'lake',
                typ == 'house', typ == 'road', rainfall_mm / RAINFALL_SCALE,
            ]
            if t.get('water_level', 0) != 0:
                raise ValueError('Dataset requires a dry initial city')
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError('Input outside documented [0,1] range; do not silently clip')
    return x


def apply_random_interventions(city, rng):
    options = {'drain': settings.INTERVENTION_CLEAN_DRAIN,
               'empty': settings.INTERVENTION_RETENTION_POND,
               'road': settings.INTERVENTION_RAISE_ROAD,
               'house': settings.INTERVENTION_RELOCATE}
    candidates = [t for row in city.tiles for t in row if t.tile_type in options]
    rng.shuffle(candidates)
    budget = settings.STARTING_BUDGET
    placements = []
    for tile in candidates:
        iv = options[tile.tile_type]
        cost = settings.INTERVENTION_COSTS[iv]
        if cost > budget:
            continue
        tile.apply_intervention(iv)
        budget -= cost
        placements.append({'x': tile.x, 'y': tile.y, 'intervention': iv})
        if len(placements) >= 10:
            break
    return placements


def make_dataset(n_cities, seed, output):
    if n_cities < 20 or n_cities % 20:
        raise ValueError('--cities must be a positive multiple of 20 (at least 20)')
    rng = random.Random(seed)
    city_seeds = rng.sample(range(100000, 10000000), n_cities - 1) + [42]
    # Reserve the known game layout for testing; no seed crosses split boundaries.
    train_seeds = set(city_seeds[:n_cities * 70 // 100])
    val_seeds = set(city_seeds[n_cities * 70 // 100:n_cities * 85 // 100])
    n = n_cities * 10
    X = np.empty((n, 10, 15, 15), dtype=np.float32)
    y = np.empty((n, 15, 15), dtype=np.float32)
    seeds = np.empty(n, dtype=np.int64)
    rain = np.empty(n, dtype=np.float32)
    splits = {'train': [], 'val': [], 'test': []}
    records = []
    i = 0
    for j, city_seed in enumerate(city_seeds):
        split = 'train' if city_seed in train_seeds else 'val' if city_seed in val_seeds else 'test'
        # Five rainfall bands. Identical rain for paired baseline/intervention maps.
        rainfalls = [0.0, rng.uniform(1, 150), rng.uniform(150, 350),
                     rng.uniform(350, 650), rng.uniform(650, 1000)]
        for rainfall in rainfalls:
            rainfall = float(np.float32(rainfall))
            for modified in (False, True):
                city = CityMap(seed=city_seed)
                placements = apply_random_interventions(city, rng) if modified else []
                grid = city.export_grid()
                X[i] = encode_city(grid, rainfall)
                result = run_flood_simulation(grid, rainfall_mm=rainfall, steps=STEPS)
                depth = np.asarray(result['final_depth_grid_m'], dtype=np.float32)
                if depth.shape != (15, 15) or not np.isfinite(depth).all() or np.any(depth < 0):
                    raise ValueError(f'Invalid depth map at sample {i}')
                if np.any(depth[X[i, 6] == 1] != 0):
                    raise ValueError(f'Nonzero lake target at sample {i}')
                if rainfall == 0 and np.any(depth != 0):
                    raise ValueError(f'Nonzero dry-storm target at sample {i}')
                if result.get('simulation_duration_hours') != DURATION_HOURS:
                    raise ValueError('Expected updated three-hour flood engine')
                if result.get('flood_threshold_m') != THRESHOLD_M:
                    raise ValueError('Unexpected flood threshold')
                y[i], seeds[i], rain[i] = depth, city_seed, rainfall
                splits[split].append(i)
                records.append({'index': i, 'city_seed': city_seed, 'split': split,
                                'rainfall_mm': rainfall, 'interventions': placements})
                i += 1
        if (j + 1) % 25 == 0 or j + 1 == n_cities:
            print(f'Generated {i}/{n} samples', flush=True)
    idx = {k: np.asarray(v, dtype=np.int64) for k, v in splits.items()}
    groups = [set(seeds[v].tolist()) for v in idx.values()]
    if any(groups[a] & groups[b] for a in range(3) for b in range(a+1, 3)):
        raise RuntimeError('City seed leakage')
    output.mkdir(parents=True, exist_ok=True)
    npz = output / 'flood_dataset.npz'
    meta = output / 'flood_dataset.json'
    np.savez_compressed(npz, X=X, y=y, city_seed=seeds, rainfall_mm=rain,
                        train_idx=idx['train'], val_idx=idx['val'], test_idx=idx['test'])
    land = X[:, 6] == 0
    source_hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                     for p in ['simulation/flood_engine.py','game/city_map.py','game/tile.py','game/settings.py']}
    metadata = {'schema_version': 'prototype-1', 'sample_count': n, 'city_count': n_cities,
                'generator_seed': seed, 'source': 'synthetic numerical game simulator',
                'source_sha256': source_hashes,
                'npz_sha256': hashlib.sha256(npz.read_bytes()).hexdigest(),
                'channels': CHANNELS, 'input_shape': list(X.shape), 'target_shape': list(y.shape),
                'dtype': 'float32', 'target_units': 'metres', 'target_time': 'end of storm',
                'duration_hours': DURATION_HOURS, 'steps': STEPS, 'flood_threshold_m': THRESHOLD_M,
                'normalization': {'elevation_divisor_m': ELEVATION_SCALE,
                                  'drainage_capacity_divisor': DRAINAGE_SCALE,
                                  'rainfall_divisor_mm': RAINFALL_SCALE,
                                  'blockage': 'unchanged [0,1]', 'masks': '0 or 1', 'target': 'unscaled metres'},
                'split_counts': {k: len(v) for k,v in idx.items()},
                'land_depth_statistics': {'min_m': float(y[land].min()), 'max_m': float(y[land].max()),
                                          'mean_m': float(y[land].mean()),
                                          'flooded_fraction': float((y[land] >= THRESHOLD_M).mean())},
                'limitations': ['Synthetic labels only; no measured real-world flood depth.',
                                'Normalization constants are proposed; align with deployment contract before training.',
                                'Lake is a proxy for water channel; lake target depth is zero.',
                                'Fixed road layout and terrain template; seed splits vary other city features.',
                                'Permeability and detailed land use are not explicit channels; some label variation is not identifiable from X.',
                                'Rainfall bands are game stress tests, not calibrated three-hour Bengaluru storms.'],
                'samples': records}
    meta.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    with np.load(npz, allow_pickle=False) as saved:
        assert saved['X'].shape == X.shape and saved['y'].shape == y.shape
        assert np.array_equal(saved['y'], y)
    print(f'Saved {npz}\nSaved {meta}')
    print('X:', X.shape, X.dtype, '| y:', y.shape, y.dtype)
    print('Splits:', metadata['split_counts'])
    print('Land depth statistics:', metadata['land_depth_statistics'])
    print('DATASET EXPORT: PASSED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cities', type=int, default=500, help='10 scenarios per city; multiple of 20')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', type=Path, default=ROOT/'data')
    args = parser.parse_args()
    make_dataset(args.cities, args.seed, args.output)
