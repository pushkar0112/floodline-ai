# Model card — FLOODLINE AI FloodCNN V1

## What this model is

A small fully convolutional network that reproduces the output of a **game-scale
numerical flood simulator** for a fictional 15 × 15 city under a synthetic
three-hour storm. It is a fast surrogate for that simulator, deployed with Intel
OpenVINO on CPU.

> **It does not forecast real floods.** Every training label is simulator output.
> No observed flood depth or extent was used for training, calibration or
> validation, and no independent real-world validation exists.

## Model details

| Item | Value |
|---|---|
| Architecture | 4 × (3×3 conv + ReLU) with 32/64/64/32 channels, padded; 1×1 conv → 1 channel; ReLU output |
| Parameters | 76,833 |
| Input | `(1, 10, 15, 15)` float32, dry initial city, see `docs/ARCHITECTURE.md` |
| Output | `(1, 1, 15, 15)` float32, final storm depth in metres |
| Loss / optimiser | MSE / AdamW, batch 64, initial LR 1e-3, plateau scheduler |
| Training | 50 epochs, 75.3 s, CPU, deterministic seed |
| Artefacts | `models/flood_cnn_best.pth`, `models/flood_cnn.onnx`, `models/flood_cnn.xml` + `.bin`, `models/training_report.json`, `models/benchmark_report.json`, `results/benchmark_v2.json` |
| Deployed size | OpenVINO FP32 IR 318.2 KiB; FP16 variant 174 KiB (measured, not default) |
| Runtime | Intel OpenVINO 2026.5.0, CPU, FP32, 4 threads, latency hint |
| Threshold | ≥ 0.45 m depth on land cells = "flooded" |

## Training data

`data/flood_dataset.npz` + `data/flood_dataset.json` (schema `prototype-1`):

- 500 cities × 5 rainfall bands × {baseline, up to 10 random interventions} = 5,000 samples.
- Rainfall bands 0, 1–150, 150–350, 350–650, 650–1000 mm per 3 h; the upper bands
  are **stress tests**, not Bengaliuru climate statistics.
- Split by city seed: 3,500 train / 750 validation / 750 test, no seed overlap.
- Labels: `simulation/flood_engine.py`, 12 steps over 3 h, final depth.
- Land depth statistics: mean 0.2786 m, max 1.2283 m, flooded fraction 0.2698.

Source-code hashes of the simulator and city generator are stored in the dataset
JSON, so the label contract is identifiable.

## Measured performance

Against **held-out simulator labels** (750 samples, 210 land cells each):

| Metric | Value |
|---|---|
| MAE | 5.872 mm |
| RMSE | 9.369 mm |
| MSE | 8.7777e-5 m² |
| Precision | 0.9901 |
| Recall | 0.9870 |
| F1 | 0.9885 |
| IoU | 0.9773 |
| Max absolute error | 81.976 mm |
| Baseline: uniform depth = rainfall | MAE 58.259 mm, IoU 0.7687 |

MAE by rainfall band (increasing): 0.060, 4.161, 5.535, 8.174, 11.431 mm.

**How to read the 98.85% F1:** it is agreement with a toy simulator on held-out
*random city layouts*, not real-world forecasting accuracy. Road and lake
positions and most terrain are shared across seeds, so the effective spatial
diversity is smaller than 500 independent cities suggests. Expect materially
worse performance on any scenario the simulator did not generate.

Backend equivalence (all 750 samples): maximum absolute difference vs batched
PyTorch was ≤ 5.37e-7 m for ONNX Runtime and OpenVINO. The current 4-thread FP32
default is bit-identical to the previous 8-thread output (max difference 0.0 m).

## Intended use

- Teaching and demonstrating simulator-surrogate deployment on Intel CPU.
- Comparing budget-constrained intervention strategies inside the game, where the
  simulator itself is the reference.
- Exploring how a CNN surrogate behaves when rainfall and city state change.

## Out of scope / not supported

- Operational flood forecasting, evacuation, insurance or infrastructure design.
- Real Bengaluru geometry, real drainage capacity, real population, real rainfall
  timing (the Bellandur layer is a separate offline sensitivity experiment).
- Wet initial conditions, spatially varying rainfall, storm histories, tides,
  outfall stage, sediment, buildings as obstacles, sewer dynamics.
- Any claim that the model is validated against observed flooding.

## Limitations and risk

1. **Circular supervision.** Labels come from a prototype engine with uncalibrated
   drainage/infiltration constants, so "accuracy" measures imitation only.
2. **Limited spatial independence.** Fixed road layout and terrain template.
3. **Unidentifiable inputs.** Permeability and some land-use variation are not
   channels, so distinct cities can share an input.
4. **Threshold sensitivity.** At 300 mm the model reports no cells ≥ 0.45 m while
   mean land depth is already 0.252 m, so binary flood counts move abruptly.
5. **No uncertainty estimate.** A single deterministic output; no conformal or
   ensemble bounds.
6. **V2 deferred.** A geographic surrogate was not trained: one 750 m footprint,
   labels that change materially with resolution, terrain product and assumed
   losses, and no second catchment or observed depths. Training would have
   produced a plausible-looking model without a defensible label contract, so it
   was deliberately not done.

## Ethical and disclosure notes

- The interface states "simulator-trained estimate, not a real-world forecast" in
  the AI panel, the impact dashboard, the bottom bar and the help screen.
- Intervention results disclose local depth *increases* rather than reporting only
  aggregate improvement.
- Relocation is presented as exposure reduction, explicitly not as depth reduction.
- Suspect station observations are quality-flagged and never used as labels.

## Reproduction

```
.venv\Scripts\python generate_dataset.py --cities 500   # regenerates labels (~25 min)
.venv\Scripts\python train_flood_cnn.py                 # ~75 s CPU
.venv\Scripts\python export_flood_model.py              # ONNX + OpenVINO IR
.venv\Scripts\python audit_surrogate.py                 # results/v1_readonly_audit.json
.venv\Scripts\python benchmark_openvino.py              # results/benchmark_v2.json
```
The shipped artefacts are the ones these commands produce; retraining is not
required to run the demo.
