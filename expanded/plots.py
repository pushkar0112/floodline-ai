"""Figures for the expanded experiment: training curves, scaling, heatmaps."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "expanded"
FIGURES = RESULTS / "figures"


def _ensure() -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES


def plot_training_curves(history_paths: list[Path], out_name: str,
                         title: str = "Training curves") -> Path:
    _ensure()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for path in history_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data["records"]
        if not records:
            continue
        epochs = [record["epoch"] for record in records]
        label = data.get("tag", path.stem)
        axes[0].plot(epochs, [record["train_loss"] for record in records], label=label)
        axes[1].plot(epochs, [record["val_mae_mm"] for record in records], label=label)
        axes[2].plot(epochs, [record["val_f1"] for record in records], label=label)
    axes[0].set_title("Training loss (masked MSE)")
    axes[0].set_xlabel("epoch")
    axes[0].set_yscale("log")
    axes[1].set_title("Validation MAE (mm)")
    axes[1].set_xlabel("epoch")
    axes[2].set_title("Validation flood F1 @ 0.45 m")
    axes[2].set_xlabel("epoch")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    path = _ensure() / out_name
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def plot_scaling(summary_paths: list[Path], out_name: str = "scaling.png") -> Path:
    """Validation MAE and F1 against training-set size."""
    points = []
    for path in summary_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        points.append((data["train_rows"], data["best_val_mae_mm"],
                       data.get("duration_minutes", 0.0), data.get("tag", "")))
    points.sort()
    sizes = [point[0] for point in points]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(sizes, [point[1] for point in points], "o-", color="#1f77b4")
    axes[0].set_title("Validation MAE vs training-set size")
    axes[0].set_xlabel("training scenarios")
    axes[0].set_ylabel("MAE (mm)")
    axes[1].plot(sizes, [point[2] for point in points], "s-", color="#d62728")
    axes[1].set_title("Training time vs training-set size")
    axes[1].set_xlabel("training scenarios")
    axes[1].set_ylabel("minutes")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.set_xscale("log")
    figure.tight_layout()
    path = _ensure() / out_name
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def save_heatmaps(data, count: int = 6, prefix: str = "heatmap",
                  arch: str = "") -> list[Path]:
    """Prediction, truth and error maps for the largest-error test rows."""
    prediction, target, features = data
    error = np.abs(prediction - target)
    order = np.argsort(error.reshape(len(error), -1).max(1))[::-1]
    land = features[:, 6] <= 0.5
    chosen = []
    for index in order:
        if land[index].sum() == 0:
            continue
        chosen.append(int(index))
        if len(chosen) >= count:
            break

    paths = []
    for rank, index in enumerate(chosen):
        figure, axes = plt.subplots(1, 4, figsize=(16, 3.8))
        panels = [
            (features[index, 0], "Elevation (/10)"),
            (target[index], "Simulator depth (m)"),
            (prediction[index], f"Prediction (m) {arch}"),
            (prediction[index] - target[index], "Prediction - truth (m)"),
        ]
        for axis, (image, title) in zip(axes, panels):
            if title.startswith("Prediction - truth"):
                limit = max(float(np.abs(image).max()), 1e-6)
                mesh = axis.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit)
            else:
                mesh = axis.imshow(image, cmap="viridis")
            axis.set_title(title, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
            figure.colorbar(mesh, ax=axis, fraction=0.046)
        figure.suptitle(f"Test scenario {index} - largest errors, rank {rank + 1} "
                        f"(abs err {error[index].max():.3f} m)")
        figure.tight_layout()
        path = _ensure() / f"{prefix}_{rank + 1}.png"
        figure.savefig(path, dpi=110)
        plt.close(figure)
        paths.append(path)
    return paths
