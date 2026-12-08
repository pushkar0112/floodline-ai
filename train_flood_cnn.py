
import time
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from ai.flood_cnn import FloodCNN


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 10

DATA_PATH = Path("data/flood_dataset.npz")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(8)

DEVICE = torch.device("cpu")


# ==========================================
# LOAD AND VERIFY DATASET
# ==========================================

print("=" * 65)
print("FLOODLINE AI - CNN TRAINING")
print("=" * 65)

print("Device:", DEVICE)
print("CPU threads:", torch.get_num_threads())

with np.load(DATA_PATH, allow_pickle=False) as data:

    X = torch.from_numpy(
        data["X"].astype(np.float32)
    )

    y = torch.from_numpy(
        data["y"].astype(np.float32)
    ).unsqueeze(1)

    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]

    city_seeds = data["city_seed"]


assert X.shape[1:] == (10, 15, 15)
assert y.shape[1:] == (1, 15, 15)
assert len(X) == len(y)

assert torch.isfinite(X).all()
assert torch.isfinite(y).all()
assert (y >= 0).all()

all_idx = np.concatenate(
    [train_idx, val_idx, test_idx]
)

assert np.array_equal(
    np.sort(all_idx),
    np.arange(len(X))
)

train_seeds = set(city_seeds[train_idx])
val_seeds = set(city_seeds[val_idx])
test_seeds = set(city_seeds[test_idx])

assert train_seeds.isdisjoint(val_seeds)
assert train_seeds.isdisjoint(test_seeds)
assert val_seeds.isdisjoint(test_seeds)

print("Dataset verification: PASSED")
print("Input shape:", X.shape)
print("Target shape:", y.shape)

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Testing samples:", len(test_idx))


# ==========================================
# DATA LOADERS
# ==========================================

train_dataset = TensorDataset(
    X[train_idx],
    y[train_idx]
)

val_dataset = TensorDataset(
    X[val_idx],
    y[val_idx]
)

test_dataset = TensorDataset(
    X[test_idx],
    y[test_idx]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# MODEL AND OPTIMIZER
# ==========================================

model = FloodCNN().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=4
)

parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", parameters)


# ==========================================
# LAND MASK
# ==========================================

def predict(inputs):

    predictions = model(inputs)

    # Channel 6 identifies water-body cells.
    land_mask = 1.0 - inputs[:, 6:7]

    return predictions * land_mask, land_mask


# ==========================================
# EVALUATION
# ==========================================

def evaluate(loader):

    model.eval()

    squared_error = 0.0
    absolute_error = 0.0
    total_cells = 0

    tp = 0
    fp = 0
    fn = 0

    with torch.no_grad():

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions, mask = predict(inputs)

            error = predictions - targets

            squared_error += (
                error.square() * mask
            ).sum().item()

            absolute_error += (
                error.abs() * mask
            ).sum().item()

            total_cells += int(mask.sum().item())

            land = mask.bool()

            predicted_flood = predictions >= 0.45
            actual_flood = targets >= 0.45

            tp += (
                predicted_flood & actual_flood & land
            ).sum().item()

            fp += (
                predicted_flood & ~actual_flood & land
            ).sum().item()

            fn += (
                ~predicted_flood & actual_flood & land
            ).sum().item()

    mse = squared_error / max(total_cells, 1)
    mae = absolute_error / max(total_cells, 1)
    rmse = mse ** 0.5

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-8)
    )

    return {
        "mse": mse,
        "mae_m": mae,
        "rmse_m": rmse,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ==========================================
# TRAINING LOOP
# ==========================================

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

start_time = time.perf_counter()

print("\nStarting training...\n")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    model.train()

    running_error = 0.0
    running_cells = 0

    for inputs, targets in train_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        predictions, mask = predict(inputs)

        squared_errors = (
            predictions - targets
        ).square() * mask

        loss = (
            squared_errors.sum()
            / mask.sum().clamp_min(1)
        )

        loss.backward()

        optimizer.step()

        running_error += squared_errors.sum().item()
        running_cells += int(mask.sum().item())

    train_loss = (
        running_error / max(running_cells, 1)
    )

    val_metrics = evaluate(val_loader)

    val_loss = val_metrics["mse"]

    scheduler.step(val_loss)

    epoch_time = time.perf_counter() - epoch_start

    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train_mse": train_loss,
        "val_mse": val_loss,
        "val_mae_m": val_metrics["mae_m"],
        "val_rmse_m": val_metrics["rmse_m"],
        "val_f1": val_metrics["f1"],
        "learning_rate": current_lr,
        "seconds": epoch_time
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train MSE: {train_loss:.6f} | "
        f"Val MSE: {val_loss:.6f} | "
        f"MAE: {val_metrics['mae_m']:.4f} m | "
        f"F1: {val_metrics['f1']:.4f} | "
        f"Time: {epoch_time:.1f}s",
        flush=True
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_DIR / "flood_cnn_best.pth"
        )

        print("  Best model saved.", flush=True)

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")
        break


# ==========================================
# FINAL TEST EVALUATION
# ==========================================

model.load_state_dict(
    torch.load(
        MODEL_DIR / "flood_cnn_best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

test_metrics = evaluate(test_loader)

total_time = time.perf_counter() - start_time

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(f"Test MSE:       {test_metrics['mse']:.6f}")
print(f"Test MAE:       {test_metrics['mae_m']:.6f} m")
print(f"Test RMSE:      {test_metrics['rmse_m']:.6f} m")
print(f"Flood precision:{test_metrics['precision']:.4f}")
print(f"Flood recall:   {test_metrics['recall']:.4f}")
print(f"Flood F1:       {test_metrics['f1']:.4f}")

print(f"Training time:  {total_time / 60:.2f} minutes")


# ==========================================
# SAVE TRAINING REPORT
# ==========================================

report = {
    "model": "FloodCNN",
    "device": str(DEVICE),
    "parameters": parameters,
    "epochs_completed": len(history),
    "batch_size": BATCH_SIZE,
    "initial_learning_rate": LEARNING_RATE,
    "best_validation_mse": best_val_loss,
    "training_time_seconds": total_time,
    "test_metrics": test_metrics,
    "history": history,
    "label_source": "numerical_flood_simulator",
    "depth_unit": "metres",
    "flood_threshold_m": 0.45
}

with open(
    MODEL_DIR / "training_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\nSaved: models/flood_cnn_best.pth")
print("Saved: models/training_report.json")

print("\nCNN TRAINING: COMPLETED")
