"""Simulator-agreement evaluation and simple baseline comparison for FLOODLINE AI CNN."""

from __future__ import annotations

from typing import Any
import numpy as np

FLOODED_THRESHOLD_M = 0.45
DRY_THRESHOLD_M = 0.12

DISTRICT_ROW_SLICES = {
    "NORTH": (0, 5),
    "CENTRAL": (5, 10),
    "SOUTH": (10, 15),
}


class SimpleSpatialRainBaseline:
    """Leak-free baseline predicting per-cell training mean depth scaled by rainfall ratio."""

    def __init__(self) -> None:
        self.mean_depth_grid: np.ndarray | None = None
        self.mean_rain_norm: float = 0.4833

    def fit(self, train_inputs: np.ndarray, train_targets: np.ndarray) -> "SimpleSpatialRainBaseline":
        self.mean_depth_grid = np.mean(train_targets, axis=0).astype(np.float32)
        self.mean_rain_norm = max(0.05, float(np.mean(train_inputs[:, 9, 0, 0])))
        return self

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        if self.mean_depth_grid is None:
            raise RuntimeError("Baseline must be fit on training data before predicting")
        rain_norms = inputs[:, 9, 0, 0]
        scale = np.clip(rain_norms / self.mean_rain_norm, 0.25, 2.5)[:, None, None]
        preds = self.mean_depth_grid[None, :, :] * scale
        return np.maximum(0.0, preds).astype(np.float32)


def _mae_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float | None, float | None, int]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0:
        return None, None, 0
    err = yp - yt
    return round(float(np.mean(np.abs(err))), 4), round(float(np.sqrt(np.mean(err ** 2))), 4), int(yt.size)


def evaluate_simulator_agreement(
    inputs: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute simulator-agreement metrics across cells, rainfall, districts, and interventions."""
    yt = np.asarray(y_true, dtype=np.float32)
    yp = np.asarray(y_pred, dtype=np.float32)
    if yp.ndim == 4 and yp.shape[1] == 1:
        yp = yp[:, 0, :, :]
    if yt.shape != yp.shape:
        raise ValueError(f"Target shape {yt.shape} != prediction shape {yp.shape}")

    overall_mae, overall_rmse, n_cells = _mae_and_rmse(yt, yp)

    flooded_mask = yt >= FLOODED_THRESHOLD_M
    dry_mask = yt < DRY_THRESHOLD_M
    flooded_mae, _, flooded_count = _mae_and_rmse(yt[flooded_mask], yp[flooded_mask])
    dry_mae, _, dry_count = _mae_and_rmse(yt[dry_mask], yp[dry_mask])
    dry_max_err = round(float(np.max(np.abs(yp[dry_mask] - yt[dry_mask]))), 4) if dry_count > 0 else None

    # Rainfall range breakdown (channel 9 = rainfall_mm / 300.0)
    rain_mm = inputs[:, 9, 0, 0] * 300.0
    rain_ranges = {
        "light (<100 mm)": rain_mm < 100.0,
        "moderate (100-160 mm)": (rain_mm >= 100.0) & (rain_mm <= 160.0),
        "severe (>160 mm)": rain_mm > 160.0,
    }
    by_rainfall: dict[str, dict[str, Any]] = {}
    for label, mask in rain_ranges.items():
        mae, rmse, _ = _mae_and_rmse(yt[mask], yp[mask])
        by_rainfall[label] = {"samples": int(np.sum(mask)), "mae_m": mae, "rmse_m": rmse}

    # District breakdown
    by_district: dict[str, dict[str, Any]] = {}
    for did, (r0, r1) in DISTRICT_ROW_SLICES.items():
        mae, rmse, cells = _mae_and_rmse(yt[:, r0:r1, :], yp[:, r0:r1, :])
        by_district[did] = {"cells": cells, "mae_m": mae, "rmse_m": rmse}

    # Intervention-type breakdown detected from normalized input channels
    has_pond = np.any(inputs[:, 3] > 0.5, axis=(1, 2))
    has_raised_road = np.any(inputs[:, 4] > 0.5, axis=(1, 2))
    has_relocated = np.any(inputs[:, 5] > 0.5, axis=(1, 2))
    # Clean drains detected by high drainage capacity (>= 0.90) on non-water, non-pond tiles
    non_water_non_pond = (inputs[:, 6] < 0.5) & (inputs[:, 3] < 0.5)
    has_cleaned_drain = np.any((inputs[:, 1] >= 0.90) & (inputs[:, 2] < 0.5) & non_water_non_pond, axis=(1, 2))
    no_intervention = ~(has_pond | has_raised_road | has_relocated | has_cleaned_drain)

    intervention_masks = {
        "no_intervention": no_intervention,
        "clean_drains": has_cleaned_drain,
        "build_retention_pond": has_pond,
        "raise_road": has_raised_road,
        "relocate_residents": has_relocated,
    }
    by_intervention: dict[str, dict[str, Any]] = {}
    for name, mask in intervention_masks.items():
        mae, rmse, _ = _mae_and_rmse(yt[mask], yp[mask])
        by_intervention[name] = {"samples": int(np.sum(mask)), "mae_m": mae, "rmse_m": rmse}

    return {
        "metric_scope": "SIMULATOR_AGREEMENT_ONLY",
        "disclaimer": "All metrics measure agreement with simulator targets, not real-world accuracy.",
        "samples": int(yt.shape[0]),
        "total_cells": n_cells,
        "mae_m": overall_mae,
        "rmse_m": overall_rmse,
        "flooded_cell_mae_m": flooded_mae,
        "flooded_cell_count": flooded_count,
        "dry_cell_mae_m": dry_mae,
        "dry_cell_max_error_m": dry_max_err,
        "dry_cell_count": dry_count,
        "by_rainfall_range": by_rainfall,
        "by_district": by_district,
        "by_intervention_type": by_intervention,
    }


def assess_overfitting(train_losses: list[float], val_losses: list[float], best_epoch: int) -> dict[str, Any]:
    """Summarize generalization gap between training and validation curves."""
    if not train_losses or not val_losses:
        return {"status": "UNAVAILABLE", "gap": None}
    idx = max(0, min(best_epoch - 1, len(val_losses) - 1))
    best_train = float(train_losses[idx])
    best_val = float(val_losses[idx])
    gap = round(best_val - best_train, 6)
    ratio = best_val / max(1e-8, best_train)
    if ratio > 1.35 and gap > 0.01:
        status = "MODERATE_OVERFITTING_RISK"
    elif ratio > 1.15 and gap > 0.005:
        status = "MILD_GENERALIZATION_GAP"
    else:
        status = "WELL_GENERALIZED"
    return {
        "status": status,
        "best_epoch": best_epoch,
        "best_train_loss": round(best_train, 6),
        "best_val_loss": round(best_val, 6),
        "val_minus_train_loss": gap,
    }
