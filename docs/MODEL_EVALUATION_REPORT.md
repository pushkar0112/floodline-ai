# FLOODLINE AI — OpenVINO Model Verification & Evaluation Report

## 1. Environment & Device Check
- **Python**: `3.11.17`
- **Platform**: `macOS-26.6-arm64-arm-64bit` (`arch=arm64`)
- **Intel x86 CPU Detected**: `False`
- **OpenVINO Runtime Installed**: `False`

## 2. 10-Channel Input Tensor Verification
- **Contract Valid**: `True`
- **Shape / Dtype**: `(1, 10, 15, 15)` / `float32` (expected `(1, 10, 15, 15)`)

| Ch | Feature Name | Min | Max | Mean |
|---:|---|---:|---:|---:|
| 0 | `elevation_norm` | 0.0400 | 0.7240 | 0.3997 |
| 1 | `drainage_capacity` | 0.3000 | 0.8500 | 0.4635 |
| 2 | `drain_clogged` | 0.0000 | 1.0000 | 0.0800 |
| 3 | `has_retention_pond` | 0.0000 | 0.0000 | 0.0000 |
| 4 | `road_raised` | 0.0000 | 0.0000 | 0.0000 |
| 5 | `residents_relocated` | 0.0000 | 0.0000 | 0.0000 |
| 6 | `is_water_channel` | 0.0000 | 1.0000 | 0.1022 |
| 7 | `is_residential` | 0.0000 | 1.0000 | 0.2667 |
| 8 | `is_impervious_road` | 0.0000 | 1.0000 | 0.3244 |
| 9 | `rainfall_norm` | 0.4833 | 0.4833 | 0.4833 |

## 3. OpenVINO Model Loading & Inference Check
- **Model Found**: `False` (`None`)
- **Status**: `PENDING_MODEL`
- **Details**: No OpenVINO/ONNX model file present in ai/models/

## 4. End-to-End Prediction & Fallback Check
- **Contract Valid**: `True` (OK)
- **Active Source**: `DEMO_PLACEHOLDER` (`is_demo=True`)
- **Fallback Reason**: `No OpenVINO/ONNX model file present in ai/models/`

## 5. Ground-Truth Evaluation Metrics
- **Metrics Not Calculated**: Real trained OpenVINO/ONNX model inference did not run (active source: DEMO_PLACEHOLDER; reason: No OpenVINO/ONNX model file present in ai/models/). MAE, RMSE, and classification metrics are NOT computed on demo fallback data.
