"""Evaluation metrics for depth regression and flood classification.

Everything is computed on land cells only: water bodies are a hard zero in both
the simulator and the surrogate, so including them would inflate every score.

The flood threshold is fixed at 0.45 m before any test evaluation and is never
tuned against test results.
"""
from __future__ import annotations

import numpy as np

FLOOD_THRESHOLD_M = 0.45


def land_mask(x: np.ndarray) -> np.ndarray:
    """Boolean land mask from channel 6 (water body)."""
    return x[:, 6] <= 0.5


def regression_metrics(prediction: np.ndarray, target: np.ndarray,
                       land: np.ndarray) -> dict:
    error = (prediction - target)[land]
    absolute = np.abs(error)
    return {
        "mae_m": float(absolute.mean()),
        "mae_mm": float(absolute.mean() * 1000.0),
        "rmse_m": float(np.sqrt((error ** 2).mean())),
        "rmse_mm": float(np.sqrt((error ** 2).mean()) * 1000.0),
        "mse": float((error ** 2).mean()),
        "max_error_m": float(absolute.max()),
        "p95_error_mm": float(np.percentile(absolute, 95) * 1000.0),
        "cells": int(land.sum()),
    }


def classification_metrics(prediction: np.ndarray, target: np.ndarray,
                           land: np.ndarray,
                           threshold: float = FLOOD_THRESHOLD_M) -> dict:
    predicted = (prediction >= threshold)[land]
    actual = (target >= threshold)[land]
    true_positive = int((predicted & actual).sum())
    false_positive = int((predicted & ~actual).sum())
    false_negative = int((~predicted & actual).sum())
    true_negative = int((~predicted & ~actual).sum())

    # A subset with no flooded cells in the truth has undefined recall, F1 and
    # IoU. Reporting 0.0 there would look like a catastrophic failure rather
    # than "no positives to find", so those scores are returned as null.
    has_positives = (true_positive + false_negative) > 0
    has_predictions = (true_positive + false_positive) > 0

    if not has_positives:
        precision = 0.0 if has_predictions else None
        recall = None
        f1 = None
        iou = None
    else:
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        iou = true_positive / max(true_positive + false_positive + false_negative, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "f1_defined": f1 is not None,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "flood_cells": int(actual.sum()),
        "predicted_flood_cells": int(predicted.sum()),
        "threshold_m": threshold,
    }


def full_metrics(prediction: np.ndarray, target: np.ndarray,
                 land: np.ndarray) -> dict:
    result = regression_metrics(prediction, target, land)
    result.update(classification_metrics(prediction, target, land))
    return result
