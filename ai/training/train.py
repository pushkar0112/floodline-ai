"""PyTorch training pipeline for FLOODLINE AI ResidualFloodCNN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ai.training.dataset import (
    RECOMMENDED_MIN_SAMPLES,
    DatasetSplit,
    load_and_validate_dataset,
    split_dataset_by_group,
)
from ai.training.evaluate import (
    SimpleSpatialRainBaseline,
    assess_overfitting,
    evaluate_simulator_agreement,
)
from ai.training.model import ResidualFloodCNN, count_parameters


@dataclass(frozen=True)
class TrainingConfig:
    """Agreed CNN training hyperparameters."""

    hidden_channels: int = 32
    num_residual_blocks: int = 3
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 32
    max_epochs: int = 100
    early_stopping_patience: int = 10
    seed: int = 42
    min_dataset_samples: int = RECOMMENDED_MIN_SAMPLES


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_training_device() -> torch.device:
    """Use Apple MPS if available; otherwise CPU."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_loader(inputs: np.ndarray, targets: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x_t = torch.from_numpy(inputs.astype(np.float32))
    y_t = torch.from_numpy(targets.astype(np.float32)).unsqueeze(1)
    return DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_with_pytorch_model(
    model: nn.Module,
    inputs: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched inference in eval mode and return (N, 15, 15) float32 numpy array."""
    model.eval()
    preds: list[np.ndarray] = []
    for i in range(0, len(inputs), batch_size):
        xb = torch.from_numpy(inputs[i : i + batch_size].astype(np.float32)).to(device)
        out = model(xb).squeeze(1).detach().cpu().numpy()
        preds.append(out)
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_flood_cnn(
    npz_path: str | Path,
    checkpoint_path: str | Path,
    metadata_path: Optional[str | Path] = None,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Validate dataset, split by city/seed group, train ResidualFloodCNN, and evaluate."""
    # 1. Refuse to start training until a validated dataset exists
    inputs, targets, group_ids, metadata = load_and_validate_dataset(
        npz_path=npz_path,
        metadata_path=metadata_path,
        min_samples=config.min_dataset_samples,
    )
    split: DatasetSplit = split_dataset_by_group(
        inputs,
        targets,
        group_ids,
        metadata=metadata,
        seed=config.seed,
    )

    set_deterministic_seed(config.seed)
    device = get_training_device()

    model = ResidualFloodCNN(
        in_channels=10,
        hidden_channels=config.hidden_channels,
        num_residual_blocks=config.num_residual_blocks,
    ).to(device)
    param_counts = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.HuberLoss()

    train_loader = _make_loader(split.train_inputs, split.train_targets, config.batch_size, shuffle=True)
    val_loader = _make_loader(split.val_inputs, split.val_targets, config.batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_epoch = 1
    patience_counter = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * xb.size(0)
            train_count += xb.size(0)

        avg_train_loss = train_loss_sum / max(1, train_count)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
                val_count += xb.size(0)

        avg_val_loss = val_loss_sum / max(1, val_count)
        train_losses.append(round(avg_train_loss, 6))
        val_losses.append(round(avg_val_loss, 6))

        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "in_channels": 10,
                        "hidden_channels": config.hidden_channels,
                        "num_residual_blocks": config.num_residual_blocks,
                    },
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "dataset_version": split.dataset_version,
                    "simulator_version": split.simulator_version,
                    "seed": config.seed,
                },
                ckpt_file,
            )
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                break

    # Load best validation checkpoint for test evaluation
    best_ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_preds = predict_with_pytorch_model(model, split.test_inputs, device=device)
    cnn_test_metrics = evaluate_simulator_agreement(split.test_inputs, split.test_targets, test_preds)

    baseline = SimpleSpatialRainBaseline().fit(split.train_inputs, split.train_targets)
    baseline_preds = baseline.predict(split.test_inputs)
    baseline_test_metrics = evaluate_simulator_agreement(split.test_inputs, split.test_targets, baseline_preds)

    overfitting = assess_overfitting(train_losses, val_losses, best_epoch)

    return {
        "device": str(device),
        "dataset_version": split.dataset_version,
        "simulator_version": split.simulator_version,
        "total_samples": split.total_samples,
        "unique_groups": split.unique_group_count,
        "split_counts": {
            "train": int(len(split.train_inputs)),
            "val": int(len(split.val_inputs)),
            "test": int(len(split.test_inputs)),
        },
        "parameter_count": param_counts,
        "epochs_ran": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "overfitting_assessment": overfitting,
        "cnn_test_metrics": cnn_test_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "checkpoint_path": str(ckpt_file),
    }
