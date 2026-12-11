"""Dataset-generation integration interface consuming the teammate's flood simulator.

IMPORTANT:
- Uses `ai.inference.build_model_input_tensor` directly so training inputs match
  the 10-channel inference contract identically.
- Enforces strict guards rejecting `is_demo=True`, `source="DEMO_PLACEHOLDER"`,
  missing/invalid simulation outputs, wrong tensor dimensions, and NaN/Inf/negative depths.
- Supports `--dry-run` to test scenario creation, tensor preprocessing, group IDs,
  and simulator readiness checks without saving production training data.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional, Sequence
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.inference import MODEL_FEATURE_CHANNELS, MODEL_FEATURE_NAMES, build_model_input_tensor
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from simulation.flood_engine import run_flood_simulation, validate_simulation_output


class SimulatorUnavailableError(RuntimeError):
    """Raised when attempting dataset generation without a real non-demo flood simulator."""


def build_scenario_city_state(
    base_seed: int,
    rainfall_mm: float,
    intervention_plan: Sequence[tuple[str, int]] = (),
) -> CityState:
    """Create a fresh, deterministic city configuration variant for a given base seed and rainfall.

    All variations sharing the same `base_seed` start from a fresh `CityState()`,
    derive identical base topology/drainage from `base_seed`, and share the same
    `group_id` so train/validation/test splitting cannot leak related scenarios.
    """
    cs = CityState()
    cs.reset_water_depths()
    rng = np.random.default_rng(base_seed)

    elev_jitter = rng.normal(0.0, 0.35, size=(cs.grid_size, cs.grid_size))
    drain_jitter = rng.uniform(-0.12, 0.12, size=(cs.grid_size, cs.grid_size))

    for r in range(cs.grid_size):
        for c in range(cs.grid_size):
            tile = cs.grid[r][c]
            if tile.tile_type != "water":
                tile.elevation_m = round(max(0.4, tile.elevation_m + float(elev_jitter[r, c])), 2)
                tile.drainage_capacity = round(
                    float(np.clip(tile.drainage_capacity + drain_jitter[r, c], 0.10, 0.95)),
                    2,
                )
                if tile.tile_type == "drainage":
                    tile.drain_clogged = bool(rng.random() < 0.6)
                    tile.drainage_capacity = 0.32 if tile.drain_clogged else 0.78

    cs.rainfall_mm = float(rainfall_mm)
    cs.baseline_grid_snapshot = [[t.to_dict() for t in row] for row in cs.grid]

    specs = {s.id: s for s in load_interventions_config()}
    for intervention_id, count in intervention_plan:
        spec = specs.get(intervention_id)
        if spec is None or count <= 0:
            continue
        applied = 0
        candidates = [t for row in cs.grid for t in row]
        rng.shuffle(candidates)
        for tile in candidates:
            ok, _ = apply_tile_intervention(cs, tile.row, tile.col, spec)
            if ok:
                applied += 1
                if applied >= count:
                    break

    return cs


def _validate_simulator_response(sim_out: Any, grid_size: int, group_id: str) -> np.ndarray:
    """Strictly validate simulator output before accepting it as a training target."""
    if not isinstance(sim_out, dict):
        raise SimulatorUnavailableError("Simulator returned non-dict output")

    source = str(sim_out.get("source", "")).strip()
    if bool(sim_out.get("is_demo", True)) or source.upper().startswith("DEMO"):
        raise SimulatorUnavailableError(
            f"Refusing to generate training labels from demo/placeholder simulator "
            f"(is_demo={sim_out.get('is_demo')}, source='{source}'). "
            "Connect the teammate's real numerical flood simulator first."
        )

    if "final_depth_grid_m" not in sim_out or sim_out["final_depth_grid_m"] is None:
        raise ValueError(f"Simulator output missing required 'final_depth_grid_m' for {group_id}")

    ok, reason = validate_simulation_output(sim_out, grid_size=grid_size)
    if not ok:
        raise ValueError(f"Simulator output failed validation for {group_id}: {reason}")

    target_grid = np.asarray(sim_out["final_depth_grid_m"], dtype=np.float32)
    if target_grid.shape != (grid_size, grid_size):
        raise ValueError(
            f"Target shape mismatch for {group_id}: {target_grid.shape} != ({grid_size}, {grid_size})"
        )
    if not np.all(np.isfinite(target_grid)):
        raise ValueError(f"Target depth grid contains NaN or Inf for {group_id}")
    if float(target_grid.min()) < 0.0:
        raise ValueError(f"Target depth grid contains negative values for {group_id}")

    return target_grid


def _validate_input_tensor(tensor_4d: np.ndarray, grid_size: int) -> np.ndarray:
    """Verify exact (1, 10, 15, 15) float32 finite normalized input tensor."""
    if not isinstance(tensor_4d, np.ndarray) or tensor_4d.dtype != np.float32:
        raise ValueError("Input tensor must be a float32 numpy ndarray")
    if tensor_4d.shape != (1, MODEL_FEATURE_CHANNELS, grid_size, grid_size):
        raise ValueError(
            f"Invalid input tensor shape {tensor_4d.shape}; expected (1, {MODEL_FEATURE_CHANNELS}, {grid_size}, {grid_size})"
        )
    if not np.all(np.isfinite(tensor_4d)):
        raise ValueError("Input tensor contains NaN or Inf")
    if float(tensor_4d.min()) < 0.0 or float(tensor_4d.max()) > 1.0:
        raise ValueError(
            f"Input tensor values outside [0.0, 1.0]: [{float(tensor_4d.min())}, {float(tensor_4d.max())}]"
        )
    return tensor_4d[0].astype(np.float32)


def generate_dataset_from_simulator(
    output_npz: str | Path = "data/flood_dataset.npz",
    output_meta: Optional[str | Path] = None,
    simulator_fn: Callable[..., dict[str, Any]] = run_flood_simulation,
    base_seeds: Sequence[int] = tuple(range(100, 300)),
    rainfall_levels_mm: Sequence[float] = (75.0, 110.0, 145.0, 180.0, 220.0),
    intervention_plans: Sequence[Sequence[tuple[str, int]]] = (
        (),
        (("clean_drains", 3),),
        (("build_retention_pond", 2),),
        (("raise_road", 2),),
        (("relocate_residents", 2),),
        (("clean_drains", 2), ("build_retention_pond", 1), ("raise_road", 1)),
    ),
    steps: int = 12,
    dataset_version: str = "1.0.0",
    simulator_version: str = "FLOOD_ENGINE_V1",
) -> dict[str, Any]:
    """Generate paired (N, 10, 15, 15) / (N, 15, 15) dataset using `simulator_fn`.

    Strictly rejects `is_demo=True`, `source="DEMO_PLACEHOLDER"`, missing/invalid
    simulator outputs, wrong tensor dimensions, and NaN/Inf/negative depths.
    """
    inputs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    groups_list: list[str] = []
    scenarios_meta: list[dict[str, Any]] = []

    sample_idx = 0
    for seed in base_seeds:
        group_id = f"city_seed_{int(seed):04d}"
        for idx, rain_mm in enumerate(rainfall_levels_mm):
            plan = intervention_plans[(seed + idx) % len(intervention_plans)]
            city_state = build_scenario_city_state(
                base_seed=int(seed),
                rainfall_mm=float(rain_mm),
                intervention_plan=plan,
            )

            # Exact 10-channel preprocessing from ai/inference.py
            tensor_4d = build_model_input_tensor(city_state, rainfall_mm=float(rain_mm))
            tensor_3d = _validate_input_tensor(tensor_4d, city_state.grid_size)

            sim_out = simulator_fn(deepcopy(city_state), rainfall_mm=float(rain_mm), steps=steps)
            target_grid = _validate_simulator_response(sim_out, city_state.grid_size, group_id)

            inputs_list.append(tensor_3d)
            targets_list.append(target_grid)
            groups_list.append(group_id)
            scenarios_meta.append(
                {
                    "index": sample_idx,
                    "city_seed": int(seed),
                    "group_id": group_id,
                    "rainfall_mm": float(rain_mm),
                    "interventions": [
                        {"id": iid, "requested_count": int(cnt)} for iid, cnt in plan
                    ],
                    "applied_interventions_count": len(city_state.intervention_history),
                    "steps": int(steps),
                    "simulator_version": str(sim_out.get("source", simulator_version)),
                }
            )
            sample_idx += 1

    inputs_arr = np.stack(inputs_list, axis=0).astype(np.float32)
    targets_arr = np.stack(targets_list, axis=0).astype(np.float32)
    groups_arr = np.asarray(groups_list)

    npz_path = Path(output_npz)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(output_meta) if output_meta is not None else npz_path.with_suffix(".json")

    np.savez_compressed(
        npz_path,
        inputs=inputs_arr,
        targets=targets_arr,
        group_ids=groups_arr,
    )

    metadata = {
        "dataset_version": dataset_version,
        "simulator_version": simulator_version,
        "is_demo_generated": False,
        "sample_count": int(inputs_arr.shape[0]),
        "unique_group_count": int(len(np.unique(groups_arr))),
        "steps": int(steps),
        "input_shape": list(inputs_arr.shape),
        "target_shape": list(targets_arr.shape),
        "feature_names": list(MODEL_FEATURE_NAMES),
        "rainfall_levels_mm": [float(r) for r in rainfall_levels_mm],
        "scenarios": scenarios_meta,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "npz_path": str(npz_path),
        "metadata_path": str(meta_path),
        "sample_count": int(inputs_arr.shape[0]),
        "unique_group_count": int(len(np.unique(groups_arr))),
        "metadata": metadata,
    }


def run_dataset_dry_run(
    simulator_fn: Callable[..., dict[str, Any]] = run_flood_simulation,
    base_seeds: Sequence[int] = (101, 102, 103),
    rainfall_levels_mm: Sequence[float] = (90.0, 145.0),
    steps: int = 6,
) -> dict[str, Any]:
    """Test scenario creation, 10-channel tensor validation, and simulator readiness without writing files."""
    scenario_tensors: list[np.ndarray] = []
    group_ids: list[str] = []
    scenarios_preview: list[dict[str, Any]] = []
    plans: tuple[Sequence[tuple[str, int]], ...] = (
        (),
        (("clean_drains", 2),),
        (("build_retention_pond", 1), ("raise_road", 1)),
    )

    for seed in base_seeds:
        gid = f"city_seed_{int(seed):04d}"
        for idx, rain_mm in enumerate(rainfall_levels_mm):
            plan = plans[(seed + idx) % len(plans)]
            cs = build_scenario_city_state(base_seed=int(seed), rainfall_mm=float(rain_mm), intervention_plan=plan)
            t3d = _validate_input_tensor(build_model_input_tensor(cs, float(rain_mm)), cs.grid_size)
            scenario_tensors.append(t3d)
            group_ids.append(gid)
            scenarios_preview.append(
                {
                    "city_seed": int(seed),
                    "group_id": gid,
                    "rainfall_mm": float(rain_mm),
                    "interventions": [iid for iid, _ in plan],
                    "steps": int(steps),
                }
            )

    # Probe simulator on the first scenario to report readiness cleanly
    probe_cs = build_scenario_city_state(base_seed=int(base_seeds[0]), rainfall_mm=float(rainfall_levels_mm[0]))
    probe_out = simulator_fn(deepcopy(probe_cs), rainfall_mm=float(rainfall_levels_mm[0]), steps=steps)
    simulator_ready = True
    blocker_reason = None
    try:
        _validate_simulator_response(probe_out, probe_cs.grid_size, f"city_seed_{int(base_seeds[0]):04d}")
    except (SimulatorUnavailableError, ValueError) as exc:
        simulator_ready = False
        blocker_reason = str(exc)

    batch_arr = np.stack(scenario_tensors, axis=0)
    return {
        "dry_run": True,
        "files_written": False,
        "scenarios_checked": len(scenarios_preview),
        "unique_groups": len(set(group_ids)),
        "input_batch_shape": list(batch_arr.shape),
        "input_dtype": str(batch_arr.dtype),
        "simulator_ready": simulator_ready,
        "simulator_source": probe_out.get("source") if isinstance(probe_out, dict) else None,
        "simulator_is_demo": probe_out.get("is_demo") if isinstance(probe_out, dict) else None,
        "blocker_reason": blocker_reason,
        "scenarios_preview": scenarios_preview,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate FLOODLINE AI dataset from real flood simulator.")
    parser.add_argument("--output-npz", default="data/flood_dataset.npz")
    parser.add_argument("--output-meta", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate scenario/tensor generation without saving.")
    args = parser.parse_args(argv)

    if args.dry_run:
        res = run_dataset_dry_run()
        print(json.dumps(res, indent=2))
        return 0

    try:
        res = generate_dataset_from_simulator(
            output_npz=args.output_npz,
            output_meta=args.output_meta,
        )
        print(f"Generated dataset: {res['npz_path']} ({res['sample_count']} samples, {res['unique_group_count']} groups)")
        return 0
    except (SimulatorUnavailableError, ValueError) as exc:
        print(f"Dataset generation blocked: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
