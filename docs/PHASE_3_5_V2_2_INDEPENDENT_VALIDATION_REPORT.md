# FLOODLINE AI — Phase 3.5: V2.2 Independent Validation & Deployment Readiness Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` was not accessed or modified; live game, checkpoints, and `ai/inference.py` remain untouched).  
**Final Classification:** **Ready with limitations** (ready for controlled opt-in selection alongside General V2.1 and Numerical Simulator fallback; Intel OpenVINO IR export + Intel Windows hardware verification remain pending, and one borderline `195 mm` clogged-drain cell reached `0.4564 m`).

---

## 1. Model Artifact & Contract Verification

All model files were loaded read-only without modification or retraining:

| Artifact | Purpose | Status | SHA-256 |
| --- | --- | --- | --- |
| `ai/models/v2_2/flood_cnn_v2_2_best.pth` | Candidate Navapur V2.2 PyTorch (`77,121` params) | Verified | `9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163` |
| `ai/models/v2_2/flood_cnn_v2_2.onnx` | Candidate Navapur V2.2 ONNX (`onnx.checker` passed) | Verified | `eb1a4874e71538d0c918920c2c51a0e2d9339e91ba486b4a9875e95b38c6c46d` |
| `ai/models/v2_1/flood_cnn_v2_1_best.pth` | Frozen General V2.1 PyTorch (`77,121` params) | Preserved | `e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582` |
| `ai/models/v2_1/flood_cnn_v2_1.onnx` | General V2.1 ONNX | Preserved | `4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e` |
| `ai/models/v2_1/flood_cnn_v2_1.xml` | General V2.1 OpenVINO IR | Preserved | `862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5` |
| `ai/models/v2_1/flood_cnn_v2_1.bin` | General V2.1 OpenVINO Weights | Preserved | `11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5` |

### Tensor & Determinism Contract Checks (`480` challenge samples)

- **Input shape & dtype:** `(480, 11, 15, 15)` `float32`; **Channel 5 (`reserved_zero_relocation`) identically zero:** `True`.
- **Output shape:** `(480, 15, 15)` `float32`; **Finite / Nonnegative / Water-channel `== 0.0`:** `True` for both V2.2 PyTorch and V2.2 ONNX Runtime.
- **Deterministic inference:** `max_diff = 0.0 m` across repeated passes.
- **PyTorch vs ONNX Runtime parity:** `max_abs_diff = 4.977e-06 m`, `mean_abs_diff = 2.433e-07 m`.

---

## 2. Independent Navapur Challenge Dataset (`navapur-v2_2-challenge-v1`)

Generated via `ai/training/validate_navapur_v2_2_challenge.py` (`seed=99035`) and stored strictly separately from `data/navapur_v1/` as evaluation-only data:

- **Files:** `data/navapur_v2_2_challenge/navapur_challenge_dataset.npz` (`SHA-256: 667f6f342744b7e4c6a0f0cb7398f8c3fd7a8db208adbeb8d021fede5b0fc26c`) and `navapur_challenge_dataset.json`.
- **Size & Pairing:** `480` samples / `240` baseline-prepared pairs (`CityState` → `schema_adapter` → `NUMERICAL_SIMULATOR_V1` 12 steps → `encode_city_v2_1`), retaining Navapur's fixed `15×15` geography (no unseen-topology generalization claimed).
- **Zero-Leakage Audit against ALL `1,200` Phase 3.4 samples:**
  - Overlap on `(X, y)` fingerprints: **`0`**
  - Overlap on `X` input fingerprints: **`0`**
  - Rejected candidates: `0`
  - *Canonical `100.0 mm` note:* Canonical `CityState()` baseline at `100.0 mm` already appears `36` times in Phase 3.4 `train`; therefore deduplicated `100.0 mm` challenge pairs use unseen drain-clogging variants (`48` samples), while canonical `145.0 mm` and `195.0 mm` + continuous canonical rainfalls (`124` canonical samples total, `356` drain-clog variant samples) have zero pilot overlap. All `3 × 6 = 18` canonical scenarios (`100/145/195 mm` × baseline + 5 interventions) are additionally evaluated in Section 4 (`canonical_preset_probe`).
- **Category Breakdown (`240` pairs = `480` samples):** `baseline` (`240`), `retention_pond_empty` (`40`), `retention_pond_park` (`40`), `clean_drains` (`40`), `raise_road` (`40`), `relocate_residents` (`40`), `combined_multi` (`40`).
- **Rainfall Distribution:** `dry_or_light` (`48`), `preset_100` (`48`), `preset_145` (`48`), `preset_195` (`48`), `moderate_dense_100_300` (`132`), `heavy_300_450` (`84`), `extreme_450_600` (`72`).

---

## 3. General V2.1 vs V2.2 Comparison (`n=480` Challenge Samples, `0.45 m` Threshold)

### 3.1 Overall, District, Boundary, and Latency Metrics

| Metric | General V2.1 (PyTorch CPU) | V2.2 (PyTorch CPU) | V2.2 (ONNX Runtime CPU) |
| --- | --- | --- | --- |
| MAE / RMSE (`mm`) | `51.69` / `81.16` | **`3.05` / `4.34`** | **`3.05` / `4.34`** |
| Max Abs Error / Bias (`mm`) | `555.87` / `+5.20` | **`127.12` / `+0.17`** | **`127.12` / `+0.17`** |
| Flooded TP / FP / FN | `8483` / `3622` / `1255` | **`9676` / `90` / `62`** | **`9676` / `90` / `62`** |
| Precision / Recall / F1 / IoU | `0.7008` / `0.8711` / `0.7767` / `0.6350` | **`0.9908` / `0.9936` / `0.9922` / `0.9845`** | **`0.9908` / `0.9936` / `0.9922` / `0.9845`** |
| `NORTH` MAE / Bias (`mm`) | `40.30` / `-31.19` | **`2.84` / `+0.15`** | **`2.84` / `+0.15`** |
| `CENTRAL` MAE / Bias (`mm`) | `66.68` / `+16.83` | **`3.30` / `+0.28`** | **`3.30` / `+0.28`** |
| `SOUTH` MAE / Bias (`mm`) | `47.99` / `+30.72` | **`3.01` / `+0.08`** | **`3.01` / `+0.08`** |
| District MAE Spread (`mm`) | `26.38` | **`0.46`** | **`0.46`** |
| Water-Channel Boundary MAE / Bias (`mm`) | `41.27` / `-10.97` | **`2.97` / `+0.10`** | **`2.97` / `+0.10`** |
| Batch (`480` samples) / Single Mean (`p50`/`p95`) | `76.20 ms` / `0.1611 ms` (`0.1606`/`0.1669`) | `67.98 ms` / `0.1611 ms` (`0.1601`/`0.1676`) | `71.63 ms` / **`0.1388 ms` (`0.1377`/`0.1458`)** |

### 3.2 Per-Rainfall Performance (`n=480`)

| Band | Samples | V2.1 MAE / FP / F1 | V2.2 (PyTorch & ONNX) MAE / FP / F1 |
| --- | --- | --- | --- |
| `dry_or_light` (`0–99 mm`) | `48` | `18.12 mm` / `34` / `0.0000` | **`2.98 mm` / `0` / `1.0000`** |
| `preset_100` (`100.0 mm`) | `48` | `36.73 mm` / `164` / `0.0000` | **`2.84 mm` / `0` / `1.0000`** |
| `preset_145` (`145.0 mm`) | `48` | `43.07 mm` / `240` / `0.0000` | **`2.61 mm` / `0` / `1.0000`** |
| `preset_195` (`195.0 mm`) | `48` | `48.46 mm` / `418` / `0.0000` | **`2.79 mm` / `1` / `0.0000`** (`sim flooded = 0`) |
| `moderate_dense_100_300` | `132` | `51.07 mm` / `1131` / `0.4333` | **`2.84 mm` / `13` / `0.9733`** (`IoU 0.9480`) |
| `heavy_300_450` | `84` | `68.04 mm` / `898` / `0.7824` | **`3.58 mm` / `44` / `0.9913`** (`IoU 0.9828`) |
| `extreme_450_600` | `72` | `74.02 mm` / `737` / `0.8907` | **`3.48 mm` / `32` / `0.9945`** (`IoU 0.9891`) |

---

## 4. Critical Validation Cases

### 4.1 Low Rainfall (`100`, `145`, `195 mm`, and `0 < R <= 200 mm`)

- **Challenge Set (`all_gt0_le200mm`, `n=236`, `sim_flooded_cells = 0`, `max_sim_m = 0.4347 m`):**
  - **General V2.1:** `1,145` false-positive cells (`max_pred_m = 0.8202 m`), `0` FN.
  - **V2.2:** **`1` false-positive cell** (`max_pred_m = 0.4564 m`), `0` FN — a `99.9%` reduction in false positives, with `100 mm` (`48` samples: `0` FP, `max_pred 0.3578 m` vs sim `0.2741 m`) and `145 mm` (`48` samples: `0` FP, `max_pred 0.3500 m` vs sim `0.3461 m`) completely clean, and **one** isolated `South` cell at `195 mm` on a clogged-drain variant reaching `0.4564 m` (`6.4 mm` above `0.45 m`, vs `max_sim 0.4335 m`, whereas V2.1 had `418` FPs (`239` Central, `179` South) and `max_pred 0.7834 m`).
- **Canonical Preset Probe (`CityState()`, `18` cases across `100 / 145 / 195 mm` baseline + all 5 interventions):**
  - Simulator flooded cells = `0` across all `18` cases (`max_sim = 0.2415 / 0.3458 / 0.4329 m`).
  - **General V2.1:** `3` FP per `100 mm` case (`0.6282 m`), `5` FP per `145 mm` case (`0.6808 m`), `9` FP per `195 mm` case (`0.7780 m`).
  - **V2.2:** **`0` FP across all `18` canonical cases**, with `max_pred = 0.2432 / 0.3401 / 0.4327 m` and MAE `2.28–2.61 mm`.

### 4.2 Empty-Site vs Park-Site Retention Ponds (`40` Empty Pairs + `40` Park Pairs)

| Intervention Subset (`n=40` pairs each) | Simulator Local / Neighbor Delta (`mm`) | V2.1 Pred Local / Neighbor Delta (Delta MAE `mm`) | V2.2 Pred Local / Neighbor Delta (Delta MAE `mm`) |
| --- | --- | --- | --- |
| `retention_pond_empty` (previously unvalidated in pilot) | `-16.50` / `-4.24` | `-5.08` (`11.68`) / `-6.06` (`5.82`) | **`-14.15` (`5.73`) / `-3.75` (`4.44`)** |
| `retention_pond_park` | `-5.35` / `-0.95` | `+0.37` (`6.43`) / `-2.82` (`3.33`) | **`-5.21` (`3.13`) / `-2.06` (`3.07`)** |

V2.2 generalized cleanly onto standalone `empty`-tile ponds (`MAE 3.06 mm`, `F1 0.9950`, `IoU 0.9900`) and preserved accurate negative local & neighbor drawdown on `park`-tile ponds (`MAE 3.03 mm`, `F1 0.9945`, `IoU 0.9890`).

### 4.3 Raised Roads (`40` Pairs), Clean Drains (`40` Pairs), and Relocation (`40` Pairs)

- **`raise_road`:** Simulator local delta `-99.74 mm`, 4-neighbor spillover `+16.83 mm`. V2.1 predicted `-122.84 mm` (local MAE `37.60 mm`, neighbor MAE `28.70 mm`, downhill spillover MAE `33.19 mm`). **V2.2 predicted `-106.48 mm` (local MAE `19.52 mm`), 4-neighbor spillover `+16.76 mm` (neighbor MAE `16.91 mm`), and downhill spillover MAE `19.75 mm`.**
- **`clean_drains`:** Local delta MAE `4.75 → 3.42 mm` (`-3.44` vs sim `-5.48 mm`), neighbor delta MAE `3.00 → 2.62 mm`.
- **`relocate_residents`:** Exact **`0.0 m`** prediction difference across all `40` pairs for both PyTorch and ONNX Runtime.

---

## 5. Runtime Export, Environment & Failure-Handling Audit

- **ONNX Runtime (`onnxruntime 1.32.0`, `CPUExecutionProvider`):** Verified on `ai/models/v2_2/flood_cnn_v2_2.onnx` (`onnx.checker` passed, batch `480` = `71.63 ms`, single-sample CPU mean `0.1388 ms`, max PyTorch parity diff `4.977e-06 m`).
- **OpenVINO IR Conversion (`flood_cnn_v2_2.xml` / `.bin`):**
  - `openvino` is **NOT installed** in `.venv` (`macOS-26.6-arm64`, Python `3.11.17`), although `requirements-ml.txt` declares `openvino>=2026.5.0`.
  - Per Phase 3.5 constraints, **no placeholder `.xml`/`.bin` artifacts were created** (`v2_2_ir_xml_exists = false`, `v2_2_ir_bin_exists = false`).
  - OpenVINO IR conversion, ONNX-vs-OpenVINO parity, and Intel CPU execution remain **explicitly pending** on Intel Windows hardware.
- **Model-Load & Inference Failure Handling:**
  - `FloodPredictorV2_1(..., backend="onnx")` raises `FileNotFoundError` for missing `.onnx` paths, `ValueError` for unsupported backends, and `InvalidProtobuf` (cleanly caught exception) on corrupted ONNX bytes.
  - Legacy `ai/inference.py::predict_flood_depth(..., model_path="nonexistent")` safely falls back to `DEMO_PLACEHOLDER` (`is_demo=True`).

---

## 6. Production Integration Readiness Blueprint (Not Yet Applied)

Inspecting `ai/inference.py`, `ai/flood_predictor_v2_1.py`, `simulation/flood_engine.py`, `game/main.py`, `game/intelligence_centre.py`, and `game/what_if_screen.py` identifies the exact minimal changes needed in a dedicated future integration phase while keeping `ai/inference.py`'s legacy 10-channel contract, General V2.1, Numerical Simulator fallback, UI layout, and save/load format intact:

1. **Generalize `ai/flood_predictor_v2_1.py` (or add a thin router wrapper):** Currently `FloodPredictorV2_1` hardcodes `BACKEND_SOURCES` (`OPENVINO_V2_1`/`ONNX_V2_1`/`PYTORCH_V2_1`) and `"CNN V2.1"` labels. Parameterizing `model_version="v2_2"` / `source` / `model_name` alongside `ai/models/v2_2/` default paths lets V2.2 use ONNX Runtime on Mac/CPU (`flood_cnn_v2_2.onnx`), PyTorch fallback, or OpenVINO IR once `.xml`/`.bin` exist on Intel Windows — without mutating V2.1 or V1 paths.
2. **Router with Explicit Mode Selection & Fallback Chain:** Add a selectable predictor router (e.g. `ai/predictor_router.py` callable by `game/intelligence_centre.py` & `game/what_if_screen.py` or opt-in mode in `ai/inference.py`) preserving:
   - Explicit selectable mode (`v2_2_navapur` → `v2_1_general` → `NUMERICAL_SIMULATOR_V1` / `DEMO_PLACEHOLDER`),
   - Visible `source`, `model_name`, and `fallback_reason` badges in UI (`V2.2 ONNX` vs `V2.1` vs `DEMO`),
   - Unchanged `predict_flood_depth(city_state, rainfall_mm)` return contract (`validate_prediction_output` compatible — note `FloodPredictorV2_1.predict` already accepts both `CityState` and `to_baseline_city_state_dict()` dicts used by `WhatIfComparisonScreen`),
   - Zero change to `simulation/flood_engine.py` (`StormSimulationScreen` and `ResultsScreen` continue calling `run_flood_simulation`), zero change to `CityState` JSON save/load schema, and zero change to V1 `10`-channel `build_model_input_tensor()`.

---

## 7. Automated Verification & Regression Results

- `tests/test_navapur_v2_2_challenge.py`: **3 passed** (verifies untouched V2.1 & V2.2 SHA-256s, evaluation-only `480`-sample challenge dataset with `0` overlap against all `1,200` Phase 3.4 samples, empty/park retention ponds, raised-road local + neighbor spillover, `0.0 m` relocation invariance, PyTorch/ONNX parity, and failure-handling behavior without fake OpenVINO IR files).
- Full sandboxed project regression suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`): **`101 passed, 2 skipped`** (`14` warnings from Pygame dummy renderer and legacy ONNX TorchScript exporter; the 2 existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible).

---

## 8. Final Decision: **Ready with limitations**

- **Supporting evidence for readiness:** On `480` strictly unseen challenge scenarios (`0` overlap with Phase 3.4), V2.2 improved MAE from `51.69 → 3.05 mm`, RMSE from `81.16 → 4.34 mm`, F1 from `0.7767 → 0.9922`, IoU from `0.6350 → 0.9845`, district spread from `26.38 → 0.46 mm`, empty-pond local delta MAE from `11.68 → 5.73 mm`, park-pond local delta from `+0.37` (wrong sign) to `-5.21 mm` (`MAE 3.13 mm`), raised-road downhill spillover MAE from `33.19 → 19.75 mm`, low-rainfall (`0 < R <= 200 mm`) FPs from `1,145 → 1`, ONNX CPU latency to `0.1388 ms`/sample (`4.98e-06 m` parity), and kept exact `0.0 m` relocation invariance.
- **Explicit limitations preventing unconditional sign-off:**
  1. **OpenVINO IR + Intel Windows Pending:** `flood_cnn_v2_2.xml`/`.bin` conversion and Intel CPU verification have not yet run (`openvino` absent on current Apple Silicon environment).
  2. **Borderline `195 mm` Clogged-Drain Cell:** One South clogged-drain variant at `195 mm` predicted `0.4564 m` (`1` FP cell across `236` low-rainfall challenge samples, `0` FPs on all canonical presets).
  3. **Navapur Fixed-Geography Scope:** V2.2 is valid strictly for Navapur's fixed `15×15` city layout; General V2.1 and Numerical Simulator must remain available as fallback.
