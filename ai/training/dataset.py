"""Dataset validation and grouped city-seed splitting for FLOODLINE AI CNN training."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional
import numpy as np

from ai.inference import MODEL_FEATURE_CHANNELS, MODEL_FEATURE_NAMES

RECOMMENDED_MIN_SAMPLES = 1000
RECOMMENDED_MAX_SAMPLES = 5000


class DatasetValidationError(ValueError):
    """Raised when a training dataset is missing or fails contract validation."""


@dataclass(frozen=True)
class DatasetSplit:
    """Container for grouped train / validation / test splits and provenance."""

    train_inputs: np.ndarray
    train_targets: np.ndarray
    train_groups: np.ndarray
    val_inputs: np.ndarray
    val_targets: np.ndarray
    val_groups: np.ndarray
    test_inputs: np.ndarray
    test_targets: np.ndarray
    test_groups: np.ndarray
    dataset_version: str
    simulator_version: str
    total_samples: int
    unique_group_count: int


def load_and_validate_dataset(
    npz_path: str | Path,
    metadata_path: Optional[str | Path] = None,
    min_samples: int = RECOMMENDED_MIN_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load an NPZ paired dataset + JSON metadata and enforce strict schema validation.

    Expected NPZ keys:
        - `inputs`: shape (N, 10, 15, 15), dtype float32, values in [0.0, 1.0]
        - `targets`: shape (N, 15, 15), dtype float32, finite, values >= 0.0
        - `group_ids`: shape (N,), base city configuration / scenario seed identifiers

    Expected JSON metadata keys:
        - `dataset_version`: str
        - `simulator_version`: str
    """
    npz_file = Path(npz_path)
    if not npz_file.exists():
        raise DatasetValidationError(f"Dataset NPZ file not found: {npz_file}")

    meta_file = Path(metadata_path) if metadata_path is not None else npz_file.with_suffix(".json")
    if not meta_file.exists():
        raise DatasetValidationError(f"Dataset metadata JSON file not found: {meta_file}")

    try:
        with open(meta_file, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Failed to read metadata JSON ({meta_file}): {exc}") from exc

    if not isinstance(metadata, dict):
        raise DatasetValidationError("Dataset metadata JSON must be an object")

    for req_meta in ("dataset_version", "simulator_version"):
        val = metadata.get(req_meta)
        if not isinstance(val, str) or not val.strip():
            raise DatasetValidationError(f"Metadata missing non-empty '{req_meta}'")

    if "feature_names" in metadata:
        if list(metadata["feature_names"]) != list(MODEL_FEATURE_NAMES):
            raise DatasetValidationError(
                f"Metadata feature_names mismatch: {metadata['feature_names']} != {list(MODEL_FEATURE_NAMES)}"
            )

    try:
        npz = np.load(npz_file, allow_pickle=False)
    except Exception as exc:
        raise DatasetValidationError(f"Failed to load NPZ ({npz_file}): {exc}") from exc

    for key in ("inputs", "targets", "group_ids"):
        if key not in npz.files:
            raise DatasetValidationError(f"NPZ dataset missing required array '{key}'")

    inputs = np.asarray(npz["inputs"])
    targets = np.asarray(npz["targets"])
    group_ids = np.asarray(npz["group_ids"])

    if inputs.dtype != np.float32:
        raise DatasetValidationError(f"'inputs' dtype must be float32, got {inputs.dtype}")
    if targets.dtype != np.float32:
        raise DatasetValidationError(f"'targets' dtype must be float32, got {targets.dtype}")

    if inputs.ndim != 4 or inputs.shape[1:] != (MODEL_FEATURE_CHANNELS, 15, 15):
        raise DatasetValidationError(
            f"'inputs' shape must be (N, {MODEL_FEATURE_CHANNELS}, 15, 15), got {inputs.shape}"
        )
    n = inputs.shape[0]
    if targets.shape != (n, 15, 15):
        raise DatasetValidationError(
            f"'targets' shape must be ({n}, 15, 15), got {targets.shape}"
        )
    if group_ids.shape != (n,):
        raise DatasetValidationError(
            f"'group_ids' shape must be ({n},), got {group_ids.shape}"
        )

    if n < min_samples:
        raise DatasetValidationError(
            f"Dataset has {n} samples, below required minimum {min_samples}"
        )

    if "sample_count" in metadata and int(metadata["sample_count"]) != n:
        raise DatasetValidationError(
            f"Metadata sample_count ({metadata['sample_count']}) != NPZ N ({n})"
        )

    if "scenarios" in metadata:
        scenarios = metadata["scenarios"]
        if not isinstance(scenarios, list) or len(scenarios) != n:
            raise DatasetValidationError(
                f"Metadata 'scenarios' must be a list of length {n}"
            )
        for idx, sc in enumerate(scenarios):
            if not isinstance(sc, dict):
                raise DatasetValidationError(f"Scenario metadata entry {idx} must be an object")
            for req_sc in ("city_seed", "group_id", "rainfall_mm", "interventions", "steps", "simulator_version"):
                if req_sc not in sc:
                    raise DatasetValidationError(f"Scenario metadata entry {idx} missing '{req_sc}'")
            if str(sc["group_id"]) != str(group_ids[idx]):
                raise DatasetValidationError(
                    f"Scenario {idx} group_id '{sc['group_id']}' != NPZ group_ids[{idx}] '{group_ids[idx]}'"
                )

    if not np.all(np.isfinite(inputs)):
        raise DatasetValidationError("'inputs' contains NaN or Inf values")
    if float(inputs.min()) < 0.0 or float(inputs.max()) > 1.0:
        raise DatasetValidationError(
            f"'inputs' values must be normalized to [0.0, 1.0], got [{float(inputs.min())}, {float(inputs.max())}]"
        )

    if not np.all(np.isfinite(targets)):
        raise DatasetValidationError("'targets' contains NaN or Inf values")
    if float(targets.min()) < 0.0:
        raise DatasetValidationError(
            f"'targets' cannot contain negative flood depths, got min={float(targets.min())}"
        )

    unique_groups = np.unique(group_ids)
    if len(unique_groups) < 3:
        raise DatasetValidationError(
            f"At least 3 independent city/seed groups required for train/val/test splitting, found {len(unique_groups)}"
        )

    return inputs, targets, group_ids, metadata


def split_dataset_by_group(
    inputs: np.ndarray,
    targets: np.ndarray,
    group_ids: np.ndarray,
    metadata: dict[str, Any],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Split paired scenarios 70/15/15 by independent group_ids without leakage."""
    unique_groups = np.unique(group_ids)
    num_groups = len(unique_groups)
    if num_groups < 3:
        raise DatasetValidationError("Need >= 3 unique groups to produce non-empty train/val/test splits")

    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)

    n_val = max(1, int(round(num_groups * val_ratio)))
    n_test = max(1, int(round(num_groups * (1.0 - train_ratio - val_ratio))))
    n_train = num_groups - n_val - n_test
    if n_train < 1:
        n_train = 1
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1

    train_grp_set = set(shuffled[:n_train].tolist())
    val_grp_set = set(shuffled[n_train : n_train + n_val].tolist())
    test_grp_set = set(shuffled[n_train + n_val :].tolist())

    # Guarantee zero overlap across splits
    assert train_grp_set.isdisjoint(val_grp_set)
    assert train_grp_set.isdisjoint(test_grp_set)
    assert val_grp_set.isdisjoint(test_grp_set)

    train_mask = np.isin(group_ids, list(train_grp_set))
    val_mask = np.isin(group_ids, list(val_grp_set))
    test_mask = np.isin(group_ids, list(test_grp_set))

    return DatasetSplit(
        train_inputs=inputs[train_mask],
        train_targets=targets[train_mask],
        train_groups=group_ids[train_mask],
        val_inputs=inputs[val_mask],
        val_targets=targets[val_mask],
        val_groups=group_ids[val_mask],
        test_inputs=inputs[test_mask],
        test_targets=targets[test_mask],
        test_groups=group_ids[test_mask],
        dataset_version=str(metadata["dataset_version"]),
        simulator_version=str(metadata["simulator_version"]),
        total_samples=int(inputs.shape[0]),
        unique_group_count=num_groups,
    )
