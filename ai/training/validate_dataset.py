"""Dataset validation, leakage check, and readiness report generator for FLOODLINE AI.

Usage:
    python -m ai.training.validate_dataset
    python -m ai.training.validate_dataset --dataset data/flood_dataset.npz --report-out docs/DATASET_READINESS_REPORT.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.training.dataset import (
    RECOMMENDED_MIN_SAMPLES,
    DatasetSplit,
    DatasetValidationError,
    load_and_validate_dataset,
    split_dataset_by_group,
)
from ai.training.evaluate import DRY_THRESHOLD_M, FLOODED_THRESHOLD_M


def verify_split_leakage(split: DatasetSplit) -> dict[str, Any]:
    """Verify zero group overlap and check whether identical base elevations cross splits."""
    tr_g = set(split.train_groups.tolist())
    va_g = set(split.val_groups.tolist())
    te_g = set(split.test_groups.tolist())

    group_overlap = (
        len(tr_g & va_g)
        + len(tr_g & te_g)
        + len(va_g & te_g)
    )

    # Also check base elevation topology signatures (channel 0) across splits
    def _topo_hashes(arr: np.ndarray) -> set[bytes]:
        return {np.round(arr[i, 0], 4).tobytes() for i in range(arr.shape[0])}

    tr_h = _topo_hashes(split.train_inputs)
    va_h = _topo_hashes(split.val_inputs)
    te_h = _topo_hashes(split.test_inputs)
    topo_overlap = len(tr_h & va_h) + len(tr_h & te_h) + len(va_h & te_h)

    return {
        "group_leakage_free": group_overlap == 0,
        "group_overlap_count": group_overlap,
        "topology_leakage_free": topo_overlap == 0,
        "topology_overlap_count": topo_overlap,
        "train_groups": len(tr_g),
        "val_groups": len(va_g),
        "test_groups": len(te_g),
    }


def compute_dataset_statistics(
    inputs: np.ndarray,
    targets: np.ndarray,
    group_ids: np.ndarray,
    split: DatasetSplit,
) -> dict[str, Any]:
    """Compute sample, group, rainfall, intervention, and target-depth distributions."""
    rain_mm = inputs[:, 9, 0, 0] * 300.0
    rain_dist = {
        "min_mm": round(float(np.min(rain_mm)), 2),
        "max_mm": round(float(np.max(rain_mm)), 2),
        "mean_mm": round(float(np.mean(rain_mm)), 2),
        "std_mm": round(float(np.std(rain_mm)), 2),
        "light_lt_100mm": int(np.sum(rain_mm < 100.0)),
        "moderate_100_to_160mm": int(np.sum((rain_mm >= 100.0) & (rain_mm <= 160.0))),
        "severe_gt_160mm": int(np.sum(rain_mm > 160.0)),
    }

    has_pond = np.any(inputs[:, 3] > 0.5, axis=(1, 2))
    has_raised_road = np.any(inputs[:, 4] > 0.5, axis=(1, 2))
    has_relocated = np.any(inputs[:, 5] > 0.5, axis=(1, 2))
    non_water_non_pond = (inputs[:, 6] < 0.5) & (inputs[:, 3] < 0.5)
    has_clean_drain = np.any((inputs[:, 1] >= 0.90) & (inputs[:, 2] < 0.5) & non_water_non_pond, axis=(1, 2))
    no_intervention = ~(has_pond | has_raised_road | has_relocated | has_clean_drain)

    intervention_dist = {
        "no_intervention": int(np.sum(no_intervention)),
        "clean_drains": int(np.sum(has_clean_drain)),
        "build_retention_pond": int(np.sum(has_pond)),
        "raise_road": int(np.sum(has_raised_road)),
        "relocate_residents": int(np.sum(has_relocated)),
    }

    flat_t = targets.ravel()
    target_stats = {
        "min_m": round(float(np.min(flat_t)), 4),
        "max_m": round(float(np.max(flat_t)), 4),
        "mean_m": round(float(np.mean(flat_t)), 4),
        "std_m": round(float(np.std(flat_t)), 4),
        "p50_m": round(float(np.percentile(flat_t, 50)), 4),
        "p95_m": round(float(np.percentile(flat_t, 95)), 4),
        "dry_cell_pct": round(float(np.mean(flat_t < DRY_THRESHOLD_M) * 100.0), 2),
        "flooded_cell_pct": round(float(np.mean(flat_t >= FLOODED_THRESHOLD_M) * 100.0), 2),
    }

    return {
        "sample_count": int(inputs.shape[0]),
        "unique_group_count": int(len(np.unique(group_ids))),
        "split_counts": {
            "train": int(len(split.train_inputs)),
            "val": int(len(split.val_inputs)),
            "test": int(len(split.test_inputs)),
        },
        "rainfall_distribution": rain_dist,
        "intervention_distribution": intervention_dist,
        "target_depth_stats": target_stats,
    }


def validate_dataset_and_build_report(
    dataset_path: str | Path = "data/flood_dataset.npz",
    metadata_path: Optional[str | Path] = None,
    min_samples: int = RECOMMENDED_MIN_SAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate dataset files, check group-split leakage, and assemble report payload."""
    npz_file = Path(dataset_path)
    meta_file = Path(metadata_path) if metadata_path is not None else npz_file.with_suffix(".json")

    if not npz_file.exists() or not meta_file.exists():
        missing = []
        if not npz_file.exists():
            missing.append(str(npz_file))
        if not meta_file.exists():
            missing.append(str(meta_file))
        return {
            "status": "PENDING_DATASET",
            "dataset_path": str(npz_file),
            "metadata_path": str(meta_file),
            "reason": f"Missing required dataset file(s): {', '.join(missing)}",
            "statistics": None,
            "leakage": None,
            "metadata": None,
        }

    try:
        inputs, targets, group_ids, metadata = load_and_validate_dataset(
            npz_file,
            metadata_path=meta_file,
            min_samples=min_samples,
        )
        split = split_dataset_by_group(inputs, targets, group_ids, metadata, seed=seed)
        leakage = verify_split_leakage(split)
        stats = compute_dataset_statistics(inputs, targets, group_ids, split)
    except DatasetValidationError as exc:
        return {
            "status": "FAILED_VALIDATION",
            "dataset_path": str(npz_file),
            "metadata_path": str(meta_file),
            "reason": str(exc),
            "statistics": None,
            "leakage": None,
            "metadata": None,
        }

    status = "VALIDATED" if leakage["group_leakage_free"] else "FAILED_LEAKAGE_CHECK"
    return {
        "status": status,
        "dataset_path": str(npz_file),
        "metadata_path": str(meta_file),
        "reason": "All schema, numerical, metadata, and grouped split checks passed.",
        "statistics": stats,
        "leakage": leakage,
        "metadata": metadata,
    }


def format_dataset_readiness_report(result: dict[str, Any]) -> str:
    """Format a clear Markdown dataset readiness report."""
    status = result["status"]
    lines = [
        "# FLOODLINE AI — Dataset Readiness Report",
        "",
        f"**Status:** `{status}`",
        f"**Dataset NPZ Path:** `{result['dataset_path']}`",
        f"**Metadata JSON Path:** `{result['metadata_path']}`",
        "",
    ]

    if status == "PENDING_DATASET":
        lines.extend(
            [
                "## Dataset Availability",
                f"- **Finding:** {result['reason']}",
                "- Production dataset generation remains blocked because `simulation/flood_engine.py` currently returns `DEMO_PLACEHOLDER` (`is_demo=True`).",
                "- No fake flood-depth labels were generated, and production training has NOT started.",
                "",
                "## Generator Readiness Summary",
                "- **10-Channel Preprocessing:** Reuses `ai.inference.build_model_input_tensor` directly.",
                "- **Strict Guards Active:** Rejects `is_demo=True`, `source='DEMO_PLACEHOLDER'`, missing/invalid outputs, wrong dimensions, `NaN`, `Inf`, and negative depths.",
                "- **Dry-Run Verified:** `python -m ai.training.generate_dataset --dry-run` validates scenario isolation, `(6, 10, 15, 15) float32` tensors, and shared `group_id` assignment without writing files.",
                "- **Ready for Real Simulator:** **Yes** — awaiting teammate hydrodynamic simulator (`is_demo=False`).",
                "",
                "## Required Before Production Training",
                "1. Connect the teammate's real flood simulator in `simulation/flood_engine.py` (`is_demo=False`).",
                "2. Generate `data/flood_dataset.npz` and `data/flood_dataset.json` (`1,000–5,000` scenarios) via `python -m ai.training.generate_dataset`.",
                "3. Re-run `python -m ai.training.validate_dataset` to verify `VALIDATED` status.",
            ]
        )
        return "\n".join(lines) + "\n"

    if status != "VALIDATED":
        lines.extend(
            [
                "## Validation Error",
                f"- **Reason:** {result['reason']}",
            ]
        )
        return "\n".join(lines) + "\n"

    meta = result["metadata"]
    stats = result["statistics"]
    leak = result["leakage"]
    rain = stats["rainfall_distribution"]
    interv = stats["intervention_distribution"]
    tstats = stats["target_depth_stats"]
    sc = stats["split_counts"]

    lines.extend(
        [
            "## 1. Provenance & Schema Verification",
            f"- **Dataset Version:** `{meta['dataset_version']}`",
            f"- **Simulator Version:** `{meta['simulator_version']}`",
            f"- **Sample Count:** `{stats['sample_count']:,}` • **Unique Group IDs:** `{stats['unique_group_count']}`",
            "- **Tensor Shapes & Dtypes:** `inputs (N, 10, 15, 15) float32` in `[0, 1]`, `targets (N, 15, 15) float32 >= 0.0` (finite)",
            "",
            "## 2. Grouped Split & Leakage Check (70 / 15 / 15)",
            f"- **Sample Counts:** Train `{sc['train']}` • Validation `{sc['val']}` • Test `{sc['test']}`",
            f"- **Group Counts:** Train `{leak['train_groups']}` • Validation `{leak['val_groups']}` • Test `{leak['test_groups']}`",
            f"- **Group Leakage-Free:** `{leak['group_leakage_free']}` (overlap `{leak['group_overlap_count']}`)",
            f"- **Base Topology Leakage-Free:** `{leak['topology_leakage_free']}` (overlap `{leak['topology_overlap_count']}`)",
            "",
            "## 3. Rainfall Distribution",
            f"- **Range:** `{rain['min_mm']} mm` – `{rain['max_mm']} mm` (Mean `{rain['mean_mm']} mm`, Std `{rain['std_mm']} mm`)",
            f"- **Buckets:** Light `<100 mm`: `{rain['light_lt_100mm']}` • Moderate `100–160 mm`: `{rain['moderate_100_to_160mm']}` • Severe `>160 mm`: `{rain['severe_gt_160mm']}`",
            "",
            "## 4. Intervention Distribution",
            f"- `no_intervention`: `{interv['no_intervention']}`",
            f"- `clean_drains`: `{interv['clean_drains']}`",
            f"- `build_retention_pond`: `{interv['build_retention_pond']}`",
            f"- `raise_road`: `{interv['raise_road']}`",
            f"- `relocate_residents`: `{interv['relocate_residents']}`",
            "",
            "## 5. Target Flood-Depth Statistics",
            f"- **Min / Max:** `{tstats['min_m']} m` / `{tstats['max_m']} m`",
            f"- **Mean / Std:** `{tstats['mean_m']} m` / `{tstats['std_m']} m`",
            f"- **Median (P50) / P95:** `{tstats['p50_m']} m` / `{tstats['p95_m']} m`",
            f"- **Dry Cells (`<0.12 m`):** `{tstats['dry_cell_pct']}%` • **Flooded Cells (`>=0.45 m`):** `{tstats['flooded_cell_pct']}%`",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate FLOODLINE AI dataset and generate readiness report.")
    parser.add_argument("--dataset", default="data/flood_dataset.npz")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--min-samples", type=int, default=RECOMMENDED_MIN_SAMPLES)
    parser.add_argument("--report-out", default="docs/DATASET_READINESS_REPORT.md")
    args = parser.parse_args(argv)

    result = validate_dataset_and_build_report(
        dataset_path=args.dataset,
        metadata_path=args.metadata,
        min_samples=args.min_samples,
    )
    md = format_dataset_readiness_report(result)
    print(md)

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
