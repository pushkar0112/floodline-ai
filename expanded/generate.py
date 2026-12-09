"""Resumable, sharded, parallel generation of the expanded dataset.

Design constraints handled here:
  * only ~2 GB RAM is free on the demo machine, so nothing large is held in memory;
    each shard is written by the worker that produced it and read back lazily later
  * Windows uses spawn, so all worker state is created by an initializer and the
    entry point is guarded by ``if __name__ == "__main__"``
  * a shard is atomic: written to ``.tmp`` files and moved into place, so an
    interrupted run never leaves a half-trusted shard
  * the plan is deterministic, so re-running with a larger ``--target`` only adds
    shards and never regenerates completed ones

Usage:
    python -m expanded.generate --target 20000 --workers 6
    python -m expanded.generate --target 100000 --workers 6
    python -m expanded.generate --target 100000 --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .plan import build_plan, summarize
from .scenario import CHANNEL_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "expanded"
SHARD_DIR = DATA_DIR / "shards"
MANIFEST = DATA_DIR / "manifest.json"
LOG = DATA_DIR / "generation_log.jsonl"

SHARD_SIZE = 2000
SCHEMA_VERSION = "expanded-2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_files(index: int) -> tuple[Path, Path, Path]:
    return (SHARD_DIR / f"shard_{index:04d}_X.npy",
            SHARD_DIR / f"shard_{index:04d}_y.npy",
            SHARD_DIR / f"shard_{index:04d}_meta.npz")


def shard_is_complete(index: int, expected_rows: int) -> bool:
    x_path, y_path, meta_path = shard_files(index)
    if not (x_path.exists() and y_path.exists() and meta_path.exists()):
        return False
    try:
        with np.load(meta_path, allow_pickle=False) as meta:
            return int(meta["n"]) == expected_rows
    except Exception:
        return False


def _write_shard(index: int, rows: list[dict]) -> dict:
    """Generate and persist one shard (runs inside a worker process)."""
    from .scenario import CHANNELS, build_scenario

    started = time.perf_counter()
    count = len(rows)
    x = np.empty((count, CHANNELS, 15, 15), dtype=np.float32)
    y = np.empty((count, 15, 15), dtype=np.float32)

    terrain = np.empty(count, dtype=np.int16)
    city = np.empty(count, dtype=np.int16)
    rainfall = np.empty(count, dtype=np.float32)
    n_interventions = np.empty(count, dtype=np.int8)
    intervention_code = np.empty(count, dtype=np.int32)
    antecedent_mm = np.empty(count, dtype=np.float32)
    flooded_fraction = np.empty(count, dtype=np.float32)
    mean_depth = np.empty(count, dtype=np.float32)
    max_depth = np.empty(count, dtype=np.float32)
    scenario_seed = np.empty(count, dtype=np.int64)

    records = []
    for position, row in enumerate(rows):
        inputs, depth, meta = build_scenario(row)
        x[position] = inputs
        y[position] = depth
        terrain[position] = meta["terrain_id"]
        city[position] = meta["city_id"]
        rainfall[position] = meta["rainfall_mm"]
        n_interventions[position] = meta["n_interventions"]
        intervention_code[position] = meta["intervention_code"]
        antecedent_mm[position] = meta["antecedent_mm"]
        flooded_fraction[position] = meta["flooded_fraction"]
        mean_depth[position] = meta["mean_depth_m"]
        max_depth[position] = meta["max_depth_m"]
        scenario_seed[position] = meta["scenario_seed"]
        records.append({
            "row": row["index"], "split": row["split"], "terrain": meta["terrain_id"],
            "city": meta["city_id"], "rain": meta["rainfall_mm"],
            "band": meta["rainfall_band"], "source": meta["rainfall_source"],
            "n_iv": meta["n_interventions"], "antecedent_mm": meta["antecedent_mm"],
            "placement": meta["placement"],
        })

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    x_path, y_path, meta_path = shard_files(index)

    tmp_x = x_path.with_name(x_path.name + ".tmp")
    tmp_y = y_path.with_name(y_path.name + ".tmp")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    # File handles are used so numpy does not append its own extension.
    with tmp_x.open("wb") as handle:
        np.save(handle, x, allow_pickle=False)
    with tmp_y.open("wb") as handle:
        np.save(handle, y, allow_pickle=False)
    with tmp_meta.open("wb") as handle:
        np.savez(
            handle,
            n=np.int32(count),
            split=np.array([row["split"] for row in rows]),
            partition=np.array([row["partition"] for row in rows]),
            terrain=terrain, city=city, rainfall=rainfall,
            n_interventions=n_interventions, intervention_code=intervention_code,
            band=np.array([row["rainfall_band"] for row in rows]),
            source=np.array([row["rainfall_source"] for row in rows]),
            antecedent_mm=antecedent_mm, flooded_fraction=flooded_fraction,
            mean_depth=mean_depth, max_depth=max_depth, scenario_seed=scenario_seed,
            plan_index=np.array([row["index"] for row in rows], dtype=np.int64),
        )
    os.replace(tmp_x, x_path)
    os.replace(tmp_y, y_path)
    os.replace(tmp_meta, meta_path)

    elapsed = time.perf_counter() - started
    return {
        "shard": index, "rows": count, "seconds": elapsed,
        "rows_per_second": count / elapsed if elapsed else 0.0,
        "x_sha256": _sha256(x_path), "y_sha256": _sha256(y_path),
        "x_bytes": x_path.stat().st_size, "y_bytes": y_path.stat().st_size,
        "records": records,
    }


def _log(entry: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def _simulator_fingerprint() -> dict:
    files = ["simulation/flood_engine.py", "game/tile.py", "game/settings.py",
             "expanded/terrain.py", "expanded/scenario.py", "expanded/plan.py"]
    return {name: _sha256(ROOT / name) for name in files}


def verify(target: int, plan: list[dict]) -> dict:
    """Validate the generated dataset: shapes, ranges, masks, splits, duplicates."""
    from .scenario import CHANNELS

    report = {"target": target, "channels": CHANNELS, "shards": 0, "rows": 0,
              "problems": [], "split_counts": {}, "duplicate_rows": 0,
              "water_body_violations": 0, "negative_values": 0,
              "non_finite_values": 0, "terrain_families": set(), "city_families": set()}
    signatures = set()

    for start in range(0, len(plan), SHARD_SIZE):
        index = start // SHARD_SIZE
        rows = plan[start:start + SHARD_SIZE]
        if not shard_is_complete(index, len(rows)):
            report["problems"].append(f"shard {index} incomplete")
            continue
        x_path, y_path, meta_path = shard_files(index)
        x = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        with np.load(meta_path, allow_pickle=False) as meta:
            splits = meta["split"]
            terrain = meta["terrain"]
            city = meta["city"]
            plan_index = meta["plan_index"]
            rainfall_meta = meta["rainfall"]
            n_iv_meta = meta["n_interventions"]
            antecedent_meta = meta["antecedent_mm"]
            scenario_seed_meta = meta["scenario_seed"]

        if x.shape[1:] != (CHANNELS, 15, 15) or y.shape[1:] != (15, 15):
            report["problems"].append(f"shard {index} shape {x.shape} {y.shape}")
        if len(x) != len(rows) or len(y) != len(rows):
            report["problems"].append(f"shard {index} row count mismatch")

        x_block = np.asarray(x)
        y_block = np.asarray(y)

        report["non_finite_values"] += int((~np.isfinite(x_block)).sum()
                                           + (~np.isfinite(y_block)).sum())
        report["negative_values"] += int((x_block < -1e-6).sum()
                                         + (y_block < 0).sum())
        if x_block.max() > 1.0 + 1e-6 or x_block.min() < -1e-6:
            report["problems"].append(f"shard {index} input range "
                                      f"{x_block.min():.4f}..{x_block.max():.4f}")

        lake = x_block[:, 6] > 0.5
        report["water_body_violations"] += int((y_block[lake] != 0).sum())

        for position, plan_row in enumerate(rows):
            if splits[position] != plan_row["split"]:
                report["problems"].append(f"shard {index} split mismatch")
            # plan_index is a global index; this plan only defines 0..len-1.
            global_index = int(plan_index[position])
            if global_index >= len(plan):
                report["problems"].append(f"shard {index} index {global_index} "
                                          f"outside a {len(plan)}-row plan")
            elif plan_row["index"] != global_index:
                report["problems"].append(f"shard {index} plan mismatch")
            signature = (int(terrain[position]), int(city[position]),
                         round(float(rainfall_meta[position]), 2),
                         int(n_iv_meta[position]),
                         int(antecedent_meta[position] * 10),
                         int(scenario_seed_meta[position]))
            if signature in signatures:
                report["duplicate_rows"] += 1
            signatures.add(signature)
            report["terrain_families"].add(int(terrain[position]))
            report["city_families"].add(int(city[position]))
            key = plan_row["partition"]
            report["split_counts"][key] = report["split_counts"].get(key, 0) + 1

        report["shards"] += 1
        report["rows"] += len(rows)

    # Split independence: no (terrain, city) family pair may span partitions.
    pairs = {}
    for row in plan:
        key = (row["terrain_id"], row["city_id"])
        pairs.setdefault(key, set()).add(row["partition"])
    crossing = [key for key, parts in pairs.items() if len(parts) > 1]
    if crossing:
        report["problems"].append(f"{len(crossing)} family pairs cross partitions")

    report["terrain_families"] = sorted(report["terrain_families"])
    report["city_families"] = sorted(report["city_families"])
    report["ok"] = not report["problems"] and report["duplicate_rows"] == 0
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=100_000,
                        help="total rows (multiple of 100)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    plan = build_plan(args.target)
    summary = summarize(plan)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"plan rows: {len(plan)} | splits: {summary['split_counts']}")
    print(f"terrain families: {summary['terrain_families']}")
    print(f"city families: {len(summary['city_families'])} | "
          f"bands: {summary['rainfall_bands']}")
    print(f"rainfall sources: {summary['rainfall_sources']} | "
          f"mean interventions: {summary['mean_interventions']:.2f}")

    if args.verify_only:
        report = verify(args.target, plan)
        (ROOT / "results" / "expanded").mkdir(parents=True, exist_ok=True)
        (ROOT / "results" / "expanded" / "dataset_verification.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "records"},
                         indent=2, default=str))
        return 0 if report["ok"] else 1

    pending = []
    for start in range(0, len(plan), SHARD_SIZE):
        index = start // SHARD_SIZE
        rows = plan[start:start + SHARD_SIZE]
        if not shard_is_complete(index, len(rows)):
            pending.append((index, rows))

    print(f"shards: {len(plan) // SHARD_SIZE} total | {len(pending)} to generate")
    if not pending:
        print("Nothing to do: all shards already complete.")
    else:
        started = time.perf_counter()
        completed = 0
        generated = 0
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_write_shard, index, rows): index
                       for index, rows in pending}
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                generated += result["rows"]
                results.append({key: value for key, value in result.items()
                                if key != "records"})
                elapsed = time.perf_counter() - started
                rate = generated / elapsed
                remaining = sum(len(rows) for _, rows in pending) - generated
                print(f"[{completed}/{len(pending)}] shard {result['shard']:04d} "
                      f"{result['rows']} rows in {result['seconds']:.1f}s | "
                      f"{rate:.1f} rows/s | eta {remaining / max(rate, 1e-9) / 60:.1f} min",
                      flush=True)
                _log({"utc": datetime.now(timezone.utc).isoformat(),
                      "shard": result["shard"], "rows": result["rows"],
                      "seconds": round(result["seconds"], 2),
                      "x_sha256": result["x_sha256"],
                      "y_sha256": result["y_sha256"]})
        print(f"generated {generated} rows in "
              f"{(time.perf_counter() - started) / 60:.2f} min")

    # Manifest is rewritten every run so partial progress is always documented.
    completed_shards = []
    for start in range(0, len(plan), SHARD_SIZE):
        index = start // SHARD_SIZE
        rows = plan[start:start + SHARD_SIZE]
        if shard_is_complete(index, len(rows)):
            x_path, y_path, _ = shard_files(index)
            completed_shards.append({
                "shard": index, "rows": len(rows),
                "x_bytes": x_path.stat().st_size, "y_bytes": y_path.stat().st_size,
                "x_sha256": _sha256(x_path), "y_sha256": _sha256(y_path),
            })

    done_rows = sum(item["rows"] for item in completed_shards)
    manifest = {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_rows": args.target,
        "completed_rows": done_rows,
        "complete": done_rows == len(plan),
        "shard_size": SHARD_SIZE,
        "shards_completed": len(completed_shards),
        "channels": list(CHANNEL_NAMES),
        "input_shape": [12, 15, 15],
        "target_shape": [15, 15],
        "dtype": "float32",
        "label_source": "simulation/flood_engine.py (V1 simulator, unmodified)",
        "label_note": "Simulator-generated depths. No measured flood depth is used.",
        "flood_threshold_m": 0.45,
        "duration_hours": 3.0,
        "steps": 12,
        "split_design": "split is a pure function of (terrain_family, city_family)",
        "plan_summary": summary,
        "simulator_sha256": _simulator_fingerprint(),
        "shards": completed_shards,
        "total_bytes": sum(item["x_bytes"] + item["y_bytes"]
                           for item in completed_shards),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {MANIFEST.relative_to(ROOT)} "
          f"({done_rows}/{len(plan)} rows, "
          f"{manifest['total_bytes'] / 2**20:.1f} MiB)")
    return 0 if manifest["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
