"""Navapur-specific paired flood dataset generator and validator (Phase 3.2).

Generates strictly paired (baseline, intervened) 15x15 Navapur scenarios using
the Phase 1 schema adapter, Phase 2 numerical flood simulator, and Phase 3
11-channel V2.1 encoder (`ai.encoding_v2_1.encode_city_v2_1`).

Strict constraints:
- Preserves Navapur's exact fixed geometry, districts, tile layout, and costs.
- Does NOT overwrite V1 or general V2 datasets or any trained model checkpoints.
- Keeps every (baseline, intervened) pair in the same split with zero group leakage
  and zero exact scenario duplicates across splits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Optional, Sequence
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.encoding_v2_1 import CHANNELS_V2_1, SCHEMA_VERSION_V2_1, encode_city_v2_1
from game.game_state import CityState
from game.interventions_ui import InterventionSpec, apply_tile_intervention, load_interventions_config
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation
from simulation.numerical_solver_v1 import SIMULATION_DURATION_HOURS
from simulation.schema_adapter import city_state_to_reference_grid

SIMULATOR_VERSION = "NUMERICAL_SIMULATOR_V1"
DATASET_VERSION = "navapur-pilot-v1"
DEFAULT_OUTPUT_NPZ = Path("data/navapur_v1/navapur_dataset_pilot.npz")
DEFAULT_OUTPUT_JSON = Path("data/navapur_v1/navapur_dataset_pilot.json")

RAINFALL_BANDS = (
    "dry_or_light",
    "preset_100_195",
    "moderate_dense_100_300",
    "heavy_300_450",
    "extreme_450_600",
)
INTERVENTION_CATEGORIES = (
    "clean_drains",
    "build_retention_pond",
    "raise_road",
    "relocate_residents",
    "combined_sparse",
    "combined_large",
)


def _rainfall_band(rainfall_mm: float) -> str:
    if rainfall_mm < 100.0:
        return "dry_or_light"
    if rainfall_mm in (100.0, 145.0, 195.0):
        return "preset_100_195"
    if rainfall_mm <= 300.0:
        return "moderate_dense_100_300"
    if rainfall_mm <= 450.0:
        return "heavy_300_450"
    return "extreme_450_600"


def _sample_rainfall_for_band(band: str, rng: random.Random, index: int) -> float:
    if band == "dry_or_light":
        if index % 3 == 0:
            return 0.0
        return round(rng.uniform(10.0, 99.0), 2)
    if band == "preset_100_195":
        return float((100.0, 145.0, 195.0)[index % 3])
    if band == "moderate_dense_100_300":
        return round(rng.uniform(100.0, 300.0), 2)
    if band == "heavy_300_450":
        if index % 4 == 0:
            return 300.0
        if index % 4 == 1:
            return 450.0
        return round(rng.uniform(301.0, 449.0), 2)
    if band == "extreme_450_600":
        if index % 3 == 0:
            return 600.0
        return round(rng.uniform(451.0, 599.0), 2)
    raise ValueError(f"Unknown band: {band}")


def _build_navapur_base(
    variant_seed: Optional[int],
    rainfall_mm: float,
) -> tuple[CityState, str, tuple[tuple[int, int, bool], ...]]:
    """Create a fresh Navapur CityState preserving geometry, optionally varying initial drain clogging."""
    cs = CityState()
    cs.reset_water_depths()
    cs.rainfall_mm = float(rainfall_mm)

    if variant_seed is None:
        variant_tag = "canonical"
    else:
        rng = random.Random(variant_seed)
        variant_tag = f"clog_seed_{variant_seed}"
        # Keep exact Navapur drainage tile locations; vary clogged subset within 40%-80%
        drain_tiles = [t for row in cs.grid for t in row if t.tile_type == "drainage"]
        target_clogged = rng.randint(12, 24)
        chosen_ids = set(rng.sample(range(len(drain_tiles)), target_clogged))
        for idx, tile in enumerate(drain_tiles):
            clogged = idx in chosen_ids
            tile.drain_clogged = clogged
            tile.drainage_capacity = 0.32 if clogged else 0.78

    drain_sig = tuple(
        (t.row, t.col, t.drain_clogged)
        for row in cs.grid
        for t in row
        if t.tile_type == "drainage"
    )
    cs.baseline_grid_snapshot = [[t.to_dict() for t in row] for row in cs.grid]
    return cs, variant_tag, drain_sig


def _select_intervention_plan(
    cs: CityState,
    category: str,
    specs: dict[str, InterventionSpec],
    rng: random.Random,
    prefer_park_pond: bool = False,
) -> list[tuple[int, int, str]]:
    """Choose deterministic, budget-legal interventions matching Navapur gameplay rules."""
    if category == "clean_drains":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged]
        if not candidates:
            return []
        t = rng.choice(candidates)
        return [(t.row, t.col, "clean_drains")]

    if category == "build_retention_pond":
        if prefer_park_pond:
            candidates = [t for row in cs.grid for t in row if t.tile_type == "park" and not t.has_retention_pond]
        else:
            candidates = [
                t for row in cs.grid for t in row if t.tile_type in ("empty", "park") and not t.has_retention_pond
            ]
        if not candidates:
            return []
        t = rng.choice(candidates)
        return [(t.row, t.col, "build_retention_pond")]

    if category == "raise_road":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "road" and not t.road_raised]
        t = rng.choice(candidates)
        return [(t.row, t.col, "raise_road")]

    if category == "relocate_residents":
        candidates = [
            t for row in cs.grid for t in row if t.tile_type == "residential" and not t.residents_relocated
        ]
        t = rng.choice(candidates)
        return [(t.row, t.col, "relocate_residents")]

    if category in ("combined_sparse", "combined_large"):
        target_count = rng.randint(2, 4) if category == "combined_sparse" else rng.randint(5, 8)
        all_tiles = [t for row in cs.grid for t in row if t.tile_type != "water"]
        rng.shuffle(all_tiles)

        sim_cs = deepcopy(cs)
        chosen: list[tuple[int, int, str]] = []
        # Favor variety across all 4 intervention types
        iv_order = ["clean_drains", "build_retention_pond", "raise_road", "relocate_residents"]
        for _pass in range(3):
            rng.shuffle(iv_order)
            for iv_id in iv_order:
                if len(chosen) >= target_count:
                    break
                spec = specs[iv_id]
                for tile in all_tiles:
                    ok, _ = apply_tile_intervention(sim_cs, tile.row, tile.col, spec)
                    if ok:
                        chosen.append((tile.row, tile.col, iv_id))
                        break
            if len(chosen) >= target_count:
                break
        return chosen

    raise ValueError(f"Unknown intervention category: {category}")


def _simulate_and_encode(
    cs: CityState,
    rainfall_mm: float,
    steps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strict V2.1 encoding and NUMERICAL_SIMULATOR_V1 target evaluation."""
    ref_grid = city_state_to_reference_grid(cs)
    x = encode_city_v2_1(ref_grid, rainfall_mm)
    if x.shape != (11, 15, 15) or x.dtype != np.float32:
        raise ValueError(f"Invalid V2.1 tensor shape/dtype: {x.shape} {x.dtype}")
    if not np.all(x[5] == 0.0):
        raise ValueError("V2.1 contract error: channel 5 must remain identically zero")

    sim = run_flood_simulation(cs, rainfall_mm=rainfall_mm, steps=steps)
    if sim.get("is_demo", True) or sim.get("source") != SIMULATOR_VERSION:
        raise RuntimeError(
            f"Refusing non-numerical simulator source={sim.get('source')!r} is_demo={sim.get('is_demo')!r}"
        )
    y = np.asarray(sim["final_depth_grid_m"], dtype=np.float32)
    if y.shape != (15, 15) or not np.isfinite(y).all() or float(y.min()) < 0.0:
        raise ValueError("Invalid target depth grid from numerical simulator")

    water_mask = x[6] >= 0.5
    if np.any(y[water_mask] != 0.0):
        raise ValueError("Simulator returned non-zero depth on Navapur water channel cell")
    if rainfall_mm == 0.0 and np.any(y != 0.0):
        raise ValueError("Simulator returned non-zero depth for 0.0 mm rainfall")

    return x, y


def generate_navapur_dataset(
    n_pairs: int = 600,
    seed: int = 202612,
    output_npz: Optional[Path] = DEFAULT_OUTPUT_NPZ,
    output_json: Optional[Path] = DEFAULT_OUTPUT_JSON,
    steps: int = 12,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic paired Navapur pilot dataset (`2 * n_pairs` samples)."""
    if n_pairs < 30:
        raise ValueError("n_pairs must be >= 30 to allow stratified train/val/test splitting")

    rng = random.Random(seed)
    specs = {s.id: s for s in load_interventions_config()}

    # Build stratified schedule targeting ~55% in 100-300 mm and balanced categories
    band_weights = [
        ("dry_or_light", 0.10),
        ("preset_100_195", 0.25),
        ("moderate_dense_100_300", 0.30),
        ("heavy_300_450", 0.20),
        ("extreme_450_600", 0.15),
    ]
    pair_specs: list[tuple[str, str]] = []
    for band, frac in band_weights:
        cnt = max(1, round(n_pairs * frac))
        for k in range(cnt):
            pair_specs.append((band, INTERVENTION_CATEGORIES[k % len(INTERVENTION_CATEGORIES)]))
    while len(pair_specs) < n_pairs:
        idx = len(pair_specs)
        pair_specs.append(("moderate_dense_100_300", INTERVENTION_CATEGORIES[idx % len(INTERVENTION_CATEGORIES)]))
    pair_specs = pair_specs[:n_pairs]

    total_samples = n_pairs * 2
    X = np.empty((total_samples, len(CHANNELS_V2_1), 15, 15), dtype=np.float32)
    y = np.empty((total_samples, 15, 15), dtype=np.float32)
    rainfalls = np.empty(total_samples, dtype=np.float32)
    group_ids = np.empty(total_samples, dtype=np.int64)
    is_baseline_arr = np.empty(total_samples, dtype=bool)

    seen_signatures: set[tuple[Any, ...]] = set()
    stratum_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    pair_metadata: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    sample_idx = 0
    for gid, (band, iv_category) in enumerate(pair_specs):
        # Attempt until unique (drain_signature, rain, sorted_interventions) is drawn
        for attempt in range(40):
            rain = _sample_rainfall_for_band(band, rng, gid + attempt)
            use_canonical = ((gid + attempt) % 3 == 0)
            variant_seed = None if use_canonical else (100000 + gid * 97 + attempt)
            base_cs, variant_tag, drain_sig = _build_navapur_base(variant_seed, rain)

            prefer_park = (gid % 2 == 1)
            plan = _select_intervention_plan(
                base_cs,
                iv_category,
                specs,
                rng,
                prefer_park_pond=prefer_park,
            )
            if not plan:
                continue
            sig = (drain_sig, round(rain, 3), tuple(sorted(plan)))
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                break
        else:
            raise RuntimeError(f"Could not sample unique Navapur scenario for group {gid}")

        # Construct prepared city strictly from identical base_cs copy
        prep_cs = deepcopy(base_cs)
        applied_records: list[dict[str, Any]] = []
        for row, col, iv_id in plan:
            ok, msg = apply_tile_intervention(prep_cs, row, col, specs[iv_id])
            if not ok:
                raise RuntimeError(f"Intervention failed unexpectedly for group {gid}: {msg}")
            tile = prep_cs.grid[row][col]
            applied_records.append(
                {
                    "row": row,
                    "col": col,
                    "district_id": tile.district_id,
                    "intervention_type": iv_id,
                }
            )

        x_base, y_base = _simulate_and_encode(base_cs, rain, steps=steps)
        x_prep, y_prep = _simulate_and_encode(prep_cs, rain, steps=steps)

        # Strict hydrological relocation invariance check
        if iv_category == "relocate_residents" and not np.array_equal(y_base, y_prep):
            raise AssertionError(f"Relocation altered simulated depth in group {gid}")

        X[sample_idx] = x_base
        y[sample_idx] = y_base
        rainfalls[sample_idx] = rain
        group_ids[sample_idx] = gid
        is_baseline_arr[sample_idx] = True

        X[sample_idx + 1] = x_prep
        y[sample_idx + 1] = y_prep
        rainfalls[sample_idx + 1] = rain
        group_ids[sample_idx + 1] = gid
        is_baseline_arr[sample_idx + 1] = False

        stratum_groups[(band, iv_category)].append(gid)
        pair_metadata.append(
            {
                "group_id": gid,
                "band": band,
                "iv_category": iv_category,
                "baseline_idx": sample_idx,
                "prepared_idx": sample_idx + 1,
            }
        )
        records.append(
            {
                "index": sample_idx,
                "scenario_group_id": gid,
                "split": "",
                "variant": variant_tag,
                "is_baseline": True,
                "rainfall_mm": float(rain),
                "rainfall_band": band,
                "intervention_category": "baseline",
                "interventions": [],
            }
        )
        records.append(
            {
                "index": sample_idx + 1,
                "scenario_group_id": gid,
                "split": "",
                "variant": variant_tag,
                "is_baseline": False,
                "rainfall_mm": float(rain),
                "rainfall_band": band,
                "intervention_category": iv_category,
                "interventions": applied_records,
            }
        )
        sample_idx += 2

    # Stratified group-based split (70% train / 15% val / 15% test), keeping pairs together
    split_for_group: dict[int, str] = {}
    for _stratum, gids in sorted(stratum_groups.items()):
        shuffled = list(gids)
        rng.shuffle(shuffled)
        n_g = len(shuffled)
        if n_g >= 3:
            n_val = max(1, round(n_g * 0.15))
            n_test = max(1, round(n_g * 0.15))
            n_train = max(1, n_g - n_val - n_test)
        elif n_g == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0

        for gid in shuffled[:n_train]:
            split_for_group[gid] = "train"
        for gid in shuffled[n_train : n_train + n_val]:
            split_for_group[gid] = "val"
        for gid in shuffled[n_train + n_val :]:
            split_for_group[gid] = "test"

    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for rec in records:
        sp = split_for_group[rec["scenario_group_id"]]
        rec["split"] = sp
        splits[sp].append(rec["index"])

    train_idx = np.asarray(splits["train"], dtype=np.int64)
    val_idx = np.asarray(splits["val"], dtype=np.int64)
    test_idx = np.asarray(splits["test"], dtype=np.int64)

    # Leakage guard across splits
    split_group_sets = {
        k: set(group_ids[idx].tolist())
        for k, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx))
    }
    if (
        (split_group_sets["train"] & split_group_sets["val"])
        or (split_group_sets["train"] & split_group_sets["test"])
        or (split_group_sets["val"] & split_group_sets["test"])
    ):
        raise RuntimeError("Scenario group leakage detected across dataset splits")

    land_mask = X[:, 6] == 0
    band_counts = dict(Counter(r["rainfall_band"] for r in records))
    iv_counts = dict(Counter(r["intervention_category"] for r in records))
    variant_counts = dict(Counter("canonical" if r["variant"] == "canonical" else "drain_clog_variant" for r in records))

    metadata: dict[str, Any] = {
        "dataset_version": DATASET_VERSION,
        "schema_version": SCHEMA_VERSION_V2_1,
        "simulator_version": SIMULATOR_VERSION,
        "geography": "Navapur fixed 15x15 grid (scenario generalization only, not unseen city topology)",
        "generator_seed": seed,
        "steps": steps,
        "duration_hours": SIMULATION_DURATION_HOURS,
        "flood_threshold_m": FLOOD_THRESHOLD_M,
        "sample_count": total_samples,
        "pair_count": n_pairs,
        "unique_group_count": n_pairs,
        "channels": list(CHANNELS_V2_1),
        "input_shape": list(X.shape),
        "target_shape": list(y.shape),
        "dtype": "float32",
        "split_counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "rainfall_band_counts": band_counts,
        "intervention_category_counts": iv_counts,
        "variant_counts": variant_counts,
        "land_depth_statistics": {
            "min_m": float(y[land_mask].min()),
            "max_m": float(y[land_mask].max()),
            "mean_m": float(y[land_mask].mean()),
            "flooded_fraction": float((y[land_mask] >= FLOOD_THRESHOLD_M).mean()),
        },
        "records": records,
    }

    if not dry_run and output_npz is not None and output_json is not None:
        output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_npz,
            X=X,
            y=y,
            rainfall_mm=rainfalls,
            group_ids=group_ids,
            is_baseline=is_baseline_arr,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )
        metadata["npz_sha256"] = hashlib.sha256(output_npz.read_bytes()).hexdigest()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "dry_run": dry_run,
        "X": X,
        "y": y,
        "rainfall_mm": rainfalls,
        "group_ids": group_ids,
        "is_baseline": is_baseline_arr,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "metadata": metadata,
    }


def validate_navapur_dataset(
    npz_path: Path = DEFAULT_OUTPUT_NPZ,
    json_path: Path = DEFAULT_OUTPUT_JSON,
) -> dict[str, Any]:
    """Validate generated Navapur dataset NPZ & JSON artifacts strictly."""
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing dataset NPZ: {npz_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"Missing dataset metadata JSON: {json_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if meta.get("npz_sha256") != actual_sha:
        raise ValueError("NPZ SHA-256 mismatch against JSON metadata")
    if meta.get("simulator_version") != SIMULATOR_VERSION:
        raise ValueError(f"Unexpected simulator_version: {meta.get('simulator_version')}")
    if meta.get("channels") != list(CHANNELS_V2_1):
        raise ValueError("Channel list mismatch against V2.1 11-channel contract")

    with np.load(npz_path) as data:
        X = data["X"]
        y = data["y"]
        rain = data["rainfall_mm"]
        group_ids = data["group_ids"]
        is_base = data["is_baseline"]
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
        test_idx = data["test_idx"]

    n = int(meta["sample_count"])
    if X.shape != (n, 11, 15, 15) or X.dtype != np.float32:
        raise ValueError(f"Invalid X shape/dtype: {X.shape} {X.dtype}")
    if y.shape != (n, 15, 15) or y.dtype != np.float32:
        raise ValueError(f"Invalid y shape/dtype: {y.shape} {y.dtype}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Dataset contains non-finite values")
    if float(X.min()) < 0.0 or float(X.max()) > 1.0:
        raise ValueError("X values outside normalized [0.0, 1.0] bounds")
    if not np.all(X[:, 5] == 0.0):
        raise ValueError("V2.1 contract violation: channel 5 must be zero across all samples")
    if float(y.min()) < 0.0:
        raise ValueError("y contains negative depths")

    water_mask = X[:, 6] >= 0.5
    if np.any(y[water_mask] != 0.0):
        raise ValueError("Non-zero water depth on lake/water channel cells")

    # Dry-storm check
    dry_mask = rain == 0.0
    if np.any(dry_mask) and np.any(y[dry_mask] != 0.0):
        raise ValueError("Non-zero depth on 0.0 mm rainfall sample")

    # Split disjointness & pair preservation check
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    if len(all_idx) != n or len(set(all_idx.tolist())) != n:
        raise ValueError("Split indices do not form an exact partition of [0..N-1]")

    split_groups = {
        sp: set(group_ids[idx].tolist())
        for sp, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx))
    }
    if (
        (split_groups["train"] & split_groups["val"])
        or (split_groups["train"] & split_groups["test"])
        or (split_groups["val"] & split_groups["test"])
    ):
        raise ValueError("Group leakage detected between splits")

    # Verify every group_id has exactly one baseline and one intervened sample at identical rainfall
    groups_map: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids.tolist()):
        groups_map[int(g)].append(i)
    for gid, idxs in groups_map.items():
        if len(idxs) != 2:
            raise ValueError(f"Group {gid} does not contain exact pair of 2 samples")
        i0, i1 = idxs
        if bool(is_base[i0]) == bool(is_base[i1]):
            raise ValueError(f"Group {gid} missing paired baseline/intervened distinction")
        if float(rain[i0]) != float(rain[i1]):
            raise ValueError(f"Group {gid} has mismatched rainfall across baseline and intervened")

    # Verify relocation pairs preserve exact 0.0m depth equivalence
    reloc_checked = 0
    for rec in meta["records"]:
        if rec["intervention_category"] == "relocate_residents":
            gid = rec["scenario_group_id"]
            i0, i1 = groups_map[gid]
            if not np.array_equal(y[i0], y[i1]):
                raise ValueError(f"Relocation altered target depth in group {gid}")
            reloc_checked += 1

    return {
        "valid": True,
        "sample_count": n,
        "pair_count": len(groups_map),
        "split_counts": {k: int(len(v)) for k, v in (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "relocation_pairs_verified": reloc_checked,
        "npz_sha256": actual_sha,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Navapur paired dataset for FLOODLINE AI")
    parser.add_argument("--pairs", type=int, default=600, help="Number of paired scenarios (default 600 -> 1200 samples)")
    parser.add_argument("--seed", type=int, default=202612, help="Deterministic RNG seed")
    parser.add_argument("--output-npz", type=Path, default=DEFAULT_OUTPUT_NPZ)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--dry-run", action="store_true", help="Generate in-memory without writing files")
    args = parser.parse_args(argv)

    res = generate_navapur_dataset(
        n_pairs=args.pairs,
        seed=args.seed,
        output_npz=args.output_npz,
        output_json=args.output_json,
        dry_run=args.dry_run,
    )
    print(f"Generated {res['metadata']['sample_count']} samples ({res['metadata']['pair_count']} pairs)")
    if not args.dry_run:
        summary = validate_navapur_dataset(args.output_npz, args.output_json)
        print("Validation PASSED:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
