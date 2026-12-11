# FLOODLINE AI — CNN Training & ONNX Export Report

**Pipeline Status:** `PENDING_VALIDATED_DATASET`
**Selected Training Device:** `cpu`

## 1. Model Architecture
- **Class:** `ResidualFloodCNN` (`in_channels=10`, `hidden_channels=32`, `num_residual_blocks=3`)
- **Spatial Dimensions:** Preserved `15×15` (initial `3×3` conv, residual `3×3` blocks, final `3×3` conv + ReLU; zero pooling/downsampling)
- **Parameter Count:** `58,881` total (`58,881` trainable)

## 2. Training Configuration
- Optimizer: `AdamW` (`lr=0.001`, `weight_decay=0.0001`)
- Loss: `HuberLoss` • Batch size: `32` • Max epochs: `100` • Early stopping patience: `10` • Seed: `42`

## 3. Dataset & Training Execution
- **Training Halted Before Start:** Dataset NPZ file not found: data/flood_dataset.npz
- No training curves, simulator-agreement metrics, or ONNX export metrics were generated or fabricated.

## 4. Remaining Limitations
- Waiting for validated teammate hydrodynamic simulator dataset (`1,000–5,000` paired `(N, 10, 15, 15)` / `(N, 15, 15)` NPZ + JSON metadata).
- OpenVINO IR conversion and Intel Windows CPU verification remain pending until a real model checkpoint is trained and exported.
