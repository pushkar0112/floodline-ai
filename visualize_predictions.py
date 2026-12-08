
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from ai.flood_cnn import FloodCNN


DATA_PATH = Path("data/flood_dataset.npz")
MODEL_PATH = Path("models/flood_cnn_best.pth")
OUTPUT_DIR = Path("results")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(8)

# Load dataset
with np.load(DATA_PATH, allow_pickle=False) as data:
    X = data["X"]
    y = data["y"]
    test_idx = data["test_idx"]
    rainfall = data["rainfall_mm"]

# Load trained CNN
model = FloodCNN()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Select test scenarios near four rainfall levels.
rainfall_targets = [100, 300, 600, 1000]

selected_indices = [
    int(test_idx[
        np.argmin(
            np.abs(rainfall[test_idx] - target)
        )
    ])
    for target in rainfall_targets
]

print("FLOODLINE AI - PREDICTION VISUALIZATION")
print("=" * 65)

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 17),
    constrained_layout=True
)

fig.suptitle(
    "FLOODLINE AI - CNN Flood Prediction",
    fontsize=20,
    fontweight="bold"
)

for row, idx in enumerate(selected_indices):

    input_tensor = torch.from_numpy(
        X[idx:idx + 1]
    ).float()

    with torch.no_grad():
        prediction = model(input_tensor)

        # Exclude water-body cells.
        prediction *= 1.0 - input_tensor[:, 6:7]

    predicted = prediction.squeeze().numpy()
    actual = y[idx]

    land = X[idx, 6] < 0.5

    error = np.abs(predicted - actual)

    mae = error[land].mean()
    rmse = np.sqrt(
        ((predicted - actual)[land] ** 2).mean()
    )

    actual_map = np.ma.masked_where(
        ~land, actual
    )

    predicted_map = np.ma.masked_where(
        ~land, predicted
    )

    error_map = np.ma.masked_where(
        ~land, error
    )

    vmax = max(
        float(actual[land].max()),
        float(predicted[land].max()),
        0.01
    )

    rain = float(rainfall[idx])

    print(
        f"Sample {idx} | "
        f"Rainfall: {rain:.1f} mm | "
        f"MAE: {mae:.5f} m | "
        f"RMSE: {rmse:.5f} m"
    )

    im1 = axes[row, 0].imshow(
        actual_map,
        cmap="Blues",
        vmin=0,
        vmax=vmax
    )

    axes[row, 0].set_title(
        f"Simulator | {rain:.1f} mm"
    )

    im2 = axes[row, 1].imshow(
        predicted_map,
        cmap="Blues",
        vmin=0,
        vmax=vmax
    )

    axes[row, 1].set_title(
        "CNN Prediction"
    )

    im3 = axes[row, 2].imshow(
        error_map,
        cmap="YlOrRd",
        vmin=0,
        vmax=max(
            float(error[land].max()),
            0.001
        )
    )

    axes[row, 2].set_title(
        f"Absolute Error | MAE: {mae * 1000:.2f} mm"
    )

    for col in range(3):
        axes[row, col].set_xlabel("Grid X")
        axes[row, col].set_ylabel("Grid Y")

    fig.colorbar(
        im1,
        ax=axes[row, 0],
        label="Depth (m)"
    )

    fig.colorbar(
        im2,
        ax=axes[row, 1],
        label="Depth (m)"
    )

    fig.colorbar(
        im3,
        ax=axes[row, 2],
        label="Error (m)"
    )

output_path = OUTPUT_DIR / "flood_predictions.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nSaved:", output_path)
print("VISUALIZATION: COMPLETED")

plt.show()
