# FLOODLINE AI — Phase 3.4: Navapur CNN V2.2 Fine-Tuning Report

**Date:** 2026-12-10  
**Scope:** Strictly inside `/Users/pushkarbhuyar/Documents/floodline-ai` (`floodline-friend-review` was not accessed or modified).  
**Status Classification:** **Improvement with limitations** (experimental Navapur checkpoint trained and evaluated; **not** integrated into live gameplay, General V2.1 preserved intact as fallback).

---

## 1. Executive Summary

Fine-tuning the frozen General CNN V2.1 checkpoint (`ai/models/v2_1/flood_cnn_v2_1_best.pth`, `77,121` parameters, 11-channel V2.1 input contract) on the Phase 3.2 Navapur pilot dataset (`1,200` samples / `600` scenario pairs) eliminated Navapur's domain-mismatch bias and low-rainfall false positives across a leakage-aware held-out test split (`n=180` samples, zero cross-split `(X, y)` fingerprint duplicates):

- **Held-out Test MAE / RMSE:** `52.05 mm` / `81.07 mm` (General V2.1) → **`3.15 mm` / `4.69 mm`** (Selected V2.2, Experiment A).
- **Held-out Test F1 / IoU at `0.45 m`:** `0.7268` / `0.5709` → **`0.9907` / `0.9815`**.
- **Low-Rainfall False Positives (`0 < rainfall <= 200 mm`, `n=92`, simulator flooded = `0`):** **`462` → `0` false-positive cells** (`max_pred` reduced from `0.8144 m` to `0.4427 m` vs simulator `0.4400 m`).
- **Central / South 145 mm & 195 mm Presets (Test):** `145 mm` FP `130 → 0` (`78` Central, `52` South); `195 mm` FP `133 → 0` (`80` Central, `53` South).
- **District Calibration (Test):** MAE spread across `NORTH` / `CENTRAL` / `SOUTH` fell from `27.50 mm` (`39.99 / 67.49 / 48.58 mm`) to **`0.44 mm`** (`2.95 / 3.39 / 3.11 mm`). Water-channel boundary MAE dropped from `41.93 mm` to **`2.95 mm`**.
- **Intervention Behaviour:** Retention-pond local depth delta on held-out park pairs flipped from erroneous `+1.85 mm` (`V2.1`) to **`-4.08 mm`** (vs simulator `-4.80 mm`); raised-road local delta MAE dropped from `47.45 mm` to **`22.01 mm`** and neighbor spillover MAE from `18.51 mm` to **`13.51 mm`**; resident relocation stayed **`0.0 m`** identical byte-for-byte.
- **Preservation & Export:** `ai/models/v2_1/*`, `data/navapur_v1/*`, `ai/inference.py`, V1 contracts, Phase 3.2/3.3 docs, and all game UI screens remain untouched. Selected V2.2 is saved separately at `ai/models/v2_2/flood_cnn_v2_2_best.pth` and exported to `ai/models/v2_2/flood_cnn_v2_2.onnx` (PyTorch vs ONNX max test diff `5.54e-06 m`). OpenVINO IR export (`.xml`/`.bin`) and Intel CPU verification remain pending because `openvino` is not installed in `.venv`.

All metrics below are **simulator-agreement metrics** measured against `NUMERICAL_SIMULATOR_V1` on Navapur's fixed `15×15` city grid, **not** unseen-topology generalization or real-world hydrological accuracy.

---

## 2. Pre-Training Verification & Artifact Preservation

- **Model Architecture (`ai/flood_cnn_v2_1.py`):** `FloodCNNv2_1(in_channels=11, hidden_channels=32)`, `77,121` trainable parameters, preserves `15×15` output grid, multiplies predictions by land mask `1.0 - x[:, 6:7]` (zero depth on water-channel cells), keeps channel `5` (`reserved_zero_relocation`) identically `0.0`.
- **Compute Environment:** Python `3.11.17`, PyTorch `2.15.0` (`torch.backends.mps.is_built() == True`, **`torch.backends.mps.is_available() == False`**, so training executed deterministically on **`cpu`**), ONNX Runtime `1.32.0`, `openvino` not installed (`openvino_installed=False`).

### Preserved Artifact Checksums (`SHA-256`)

| Artifact | Purpose | SHA-256 (Verified Pre- and Post-Training) |
| --- | --- | --- |
| `ai/models/v2_1/flood_cnn_v2_1_best.pth` | Frozen General V2.1 init & fallback | `e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582` |
| `ai/models/v2_1/flood_cnn_v2_1.onnx` | General V2.1 ONNX | `4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e` |
| `ai/models/v2_1/flood_cnn_v2_1.xml` | General V2.1 OpenVINO IR | `862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5` |
| `ai/models/v2_1/flood_cnn_v2_1.bin` | General V2.1 OpenVINO weights | `11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5` |
| `data/navapur_v1/navapur_dataset_pilot.npz` | Pilot tensors (`(1200, 11, 15, 15)` / `(1200, 15, 15)`) | `6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123` |
| `data/navapur_v1/navapur_dataset_pilot.json` | Pilot scenario metadata | `21a6e61a7ad5943a32249ca43237fdd5b774373731d2156a75600dd801841737` |

---

## 3. Leakage-Aware Split Manifest

The raw Phase 3.2 split placed exact canonical baseline `(X, y)` pairs (`0.0`, `100.0`, `300.0`, `450.0`, `600.0 mm`) across multiple splits. Without modifying `navapur_dataset_pilot.{npz,json}`, `ai/training/train_navapur_v2_2.py` built a connected-component manifest (`ai/training/runs/navapur_v2_2/split_manifest.json`, `seed=42`) that unions every baseline/prepared pair sharing an identical `(X.tobytes(), y.tobytes())` sample fingerprint into `509` atomic components across all `600` groups:

| Component Root | Paired Groups | Rainfall (`mm`) | Assigned Split |
| --- | --- | --- | --- |
| `195` | `36` | `100.0` | `train` |
| `597` | `25` | `600.0` | `train` |
| `57` | `18` | `0.0` | `train` |
| `501` | `9` | `450.0` | `val` |
| `504` | `8` | `300.0` | `test` |
| Remaining `504` | `1` each | Varied (`10–600`) | Distributed `70/15/15` |

### Resulting Split Distributions (Zero Cross-Split `(X, y)` Duplicates)

| Metric | Train | Validation | Held-Out Test | Total |
| --- | --- | --- | --- | --- |
| Samples (`groups` / `components`) | `840` (`420` / `344`) | `180` (`90` / `82`) | `180` (`90` / `83`) | `1,200` (`600` / `509`) |
| Canonical / Drain-clog variant | `258` / `582` | `52` / `128` | `42` / `138` | `352` / `848` |
| `dry_or_light` / `preset_100_195` | `90` / `216` | `14` / `42` | `16` / `42` | `120` / `300` |
| `moderate_dense_100_300` | `256` | `44` | `60` | `360` |
| `heavy_300_450` / `extreme_450_600` | `136` / `142` | `58` / `22` | `46` / `16` | `240` / `180` |
| `baseline` / `clean_drains` / `pond` | `420` / `73` / `64` | `90` / `10` / `17` | `90` / `17` / `19` | `600` / `100` / `100` |
| `raise_road` / `relocate` / `sparse` / `large` | `64` / `70` / `75` / `74` | `15` / `24` / `13` / `11` | `21` / `6` / `12` / `15` | `100` / `100` / `100` / `100` |
| Exact presets represented (`mm`) | `0, 100, 145, 195, 300, 450, 600` | `145, 195, 300, 450` | `145, 195, 300, 450` | — |

**Honest constraint noted:** Because all `36` canonical pairs at `100.0 mm`, `25` at `600.0 mm`, and `18` at `0.0 mm` each shared identical baseline arrays and collapsed into single connected components, assigning each component atomically meant `100.0 mm`, `600.0 mm`, and `0.0 mm` canonical components sit solely in `train`, while `val` and `test` still retain `88` and `92` non-zero low-rainfall samples (`0 < rainfall <= 200 mm`, including exact `145 mm` and `195 mm` plus dense `100–200 mm` variants) with zero duplicate leakage.

---

## 4. Training Configurations & Validation Selection

Both experiments initialized from `ai/models/v2_1/flood_cnn_v2_1_best.pth` using `AdamW(lr=2.5e-5, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=5)`, masked `SmoothL1(beta=0.05)` over land mask `1.0 - x[:, 6:7]`, `batch_size=32`, `max_epochs=80`, `early_stopping_patience=15`, `seed=42`, and **no** spatial flips or rotations:

- **Experiment A (`Experiment_A_Equal`):** Uniform `1.0×` weight on all `840` training samples.
- **Experiment B (`Experiment_B_CanonicalWeighted`):** `2.25×` loss weight on `258` canonical samples and `1.0×` on `582` drain-clogging variants, divided by `1.383929` so the mean training sample weight remained `1.0`.

| Validation (`n=180`, threshold `0.45 m`) | Frozen General V2.1 | Exp A (Equal Weight) | Exp B (`2.25×` Canonical Weighted) |
| --- | --- | --- | --- |
| Best epoch / total epochs | — | `80 / 80` (`40.16 s`) | `80 / 80` (`41.79 s`) |
| Best masked SmoothL1 val loss | — | **`1.03e-05`** | `1.15e-05` |
| Overall MAE / RMSE (`mm`) | `54.26` / `83.17` | **`3.11` / `4.55`** | `3.32` / `4.79` |
| Max Abs Error / Bias (`mm`) | `561.46` / `+4.42` | **`126.70`** / `+0.13` | `132.12` / **`+0.01`** |
| Flooded F1 / IoU (`Prec` / `Rec`) | `0.7815` / `0.6413` (`0.7133` / `0.8640`) | `0.9910` / `0.9823` (`0.9876` / **`0.9945`**) | **`0.9915` / `0.9832`** (**`0.9891`** / `0.9940`) |
| District MAE: NORTH / CENTRAL / SOUTH (`mm`) | `42.94` / `69.69` / `50.04` | **`2.88` / `3.33` / `3.13`** | `3.09` / `3.54` / `3.32` |
| District MAE Spread (`mm`) / Water Boundary MAE (`mm`) | `26.75` / `43.07` | **`0.45` / `2.87`** | **`0.45`** / not separately improved over A (`val_loss` higher) |
| Low-Rain `<=200 mm` (`n=88`) FP / `145 mm` FP / `195 mm` FP | `442` / `120` / `151` | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| Retention Pond (`17` park, `0` empty) Local Delta Mean / MAE (`mm`) | `+1.00` (sim `-5.56`) / `7.29` | **`-3.30` / `2.97`** | `-2.89` / `3.27` |
| Clean Drains (`10` pairs) Local Delta Mean / MAE (`mm`) | `-2.58` (sim `-6.06`) / `3.48` | **`-2.60` / `3.67`** | `-2.26` / `3.91` |
| Raise Road (`15` pairs) Local Delta MAE / Spillover MAE (`mm`) | `60.99` / `28.06` | **`31.68` / `16.98`** | `32.07` / `17.16` |
| Relocation Max Diff (`24` pairs, `m`) | `0.0` | `0.0` | `0.0` |

**Validation Selection Result:** Experiment A (`exp_a_equal_best.pth`, `SHA-256: 9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163`) won on the Phase 3.4 validation tuple `(0.0, 0, 3.1, 4.5, 0.5, 34.6)` vs Experiment B `(0.0, 0, 3.3, 4.8, 0.5, 35.3)`. Upweighting canonical baselines slightly improved mean validation bias (`+0.01` vs `+0.13 mm`) and val F1 (`0.9915` vs `0.9910`), but equal weighting yielded lower validation loss (`1.03e-5` vs `1.15e-5`), lower overall MAE/RMSE across all districts, and tighter intervention delta MAEs (`pond`, `clean_drains`, `raise_road`).

---

## 5. Held-Out Test Evaluation (`n=180` Samples, Single Final Check)

### 5.1 Overall, District, and Water-Channel Metrics

| Metric (`test_idx`, `n=180`) | Frozen General V2.1 | Selected V2.2 (`Exp A`) |
| --- | --- | --- |
| Overall MAE / RMSE (`mm`) | `52.05` / `81.07` | **`3.15` / `4.69`** |
| Max Abs Error / Bias (`mm`) | `448.14` / `+5.95` | **`126.84` / `+0.12`** |
| Flooded TP / FP / FN (`0.45 m`) | `2404` / `1431` / `376` | **`2762` / `34` / `18`** |
| Precision / Recall / F1 / IoU | `0.6269` / `0.8647` / `0.7268` / `0.5709` | **`0.9878` / `0.9935` / `0.9907` / `0.9815`** |
| `NORTH` MAE / RMSE / Bias (`mm`) | `39.99` / `59.82` / `-30.34` | **`2.95` / `4.42` / `+0.12`** |
| `CENTRAL` MAE / RMSE / Bias (`mm`) | `67.49` / `99.89` / `+17.70` | **`3.39` / `4.97` / `+0.22`** |
| `SOUTH` MAE / RMSE / Bias (`mm`) | `48.58` / `78.40` / `+31.25` | **`3.11` / `4.67` / `+0.02`** |
| District MAE Spread (`mm`) | `27.50` | **`0.44`** |
| Water-Channel Boundary MAE / Bias (`mm`) | `41.93` / `-10.49` | **`2.95` / `+0.09`** |
| PyTorch Latency (`180`-batch / per-sample) | `25.17 ms` / `0.164 ms` | `25.49 ms` / `0.158 ms` |

### 5.2 Rainfall Bands & Low-Rainfall False-Positive Audit

| Slice (`test_idx`) | Samples | V2.1 MAE (`mm`) | V2.2 MAE (`mm`) | V2.1 FP / F1 | V2.2 FP / F1 | Notes (`max_pred` vs `max_sim`) |
| --- | --- | --- | --- | --- | --- | --- |
| `dry_or_light` | `16` | `26.45` | **`3.60`** | `20` / `0.0000` | **`0` / `1.0000`** | Zero FPs in V2.2 |
| `preset_100_195` | `42` | `45.16` | **`2.78`** | `263` / `0.0000` | **`0` / `1.0000`** | Zero FPs in V2.2 |
| `moderate_dense_100_300` | `60` | `47.45` | **`2.87`** | `407` / `0.2897` | **`5` / `0.9556`** | Recall `0.9438 → 0.9663` |
| `heavy_300_450` | `46` | `65.67` | **`3.37`** | `578` / `0.7406` | **`21` / `0.9899`** | IoU `0.5880 → 0.9800` |
| `extreme_450_600` | `16` | `73.86` | **`4.07`** | `163` / `0.8886` | **`8` / `0.9941`** | IoU `0.7996 → 0.9882` |
| All `0 < R <= 200 mm` (`sim FP = 0`) | `92` | `41.01` | **`2.88`** | `462` / `0.0000` | **`0` / `1.0000`** | `max_pred 0.8144 → 0.4427 m` (sim `0.4400 m`) |
| Exact `145 mm` preset | `26` | `43.06` | **`2.62`** | `130` (`78C, 52S`) / `0.0` | **`0` (`0C, 0S`) / `1.0`** | `max_pred 0.6908 → 0.3502 m` (sim `0.3461 m`) |
| Exact `195 mm` preset | `16` | `48.57` | **`3.04`** | `133` (`80C, 53S`) / `0.0` | **`0` (`0C, 0S`) / `1.0`** | `max_pred 0.8144 → 0.4427 m` (sim `0.4335 m`) |
| Exact `300 mm` preset | `18` | `60.93` | **`2.66`** | `268` / `0.5657` | **`0` / `0.9979`** | FN `36 → 1`, `max_pred 0.9879 → 0.5953 m` (sim `0.5911 m`) |
| Exact `450 mm` preset | `6` | `71.57` | **`3.74`** | `53` / `0.8559` | **`6` / `0.9867`** | IoU `0.7481 → 0.9737`, `max_pred 1.1379 → 0.8094 m` (sim `0.8123 m`) |

Representative full-pilot `100 mm` canonical baseline diagnostic (sample `120`, in `train`): V2.1 `3` FP (`max_pred 0.6282 m`) → V2.2 **`0` FP** (`max_pred 0.2432 m` vs sim `0.2415 m`).

### 5.3 Per-Intervention Held-Out Evaluation (`test_idx`)

| Category (`n` test) | V2.1 MAE / F1 | V2.2 MAE / F1 | Intervention Delta Fidelity (Test) |
| --- | --- | --- | --- |
| `baseline` (`90`) | `52.01` / `0.7259` | **`2.87` / `0.9918`** | — |
| `build_retention_pond` (`19` park, `0` empty) | `48.22` / `0.6135` | **`2.85` / `0.9967`** | Local delta MAE `6.65 → 3.18 mm`; mean local delta `+1.85 → -4.08 mm` (sim `-4.80 mm`) |
| `clean_drains` (`17`) | `56.56` / `0.6305` | **`2.69` / `0.9909`** | Local delta MAE `3.21 → 2.62 mm`; mean local delta `-5.12 → -3.63 mm` (sim `-5.59 mm`) |
| `raise_road` (`21`) | `51.45` / `0.7519` | **`3.83` / `0.9882`** | Local delta MAE `47.45 → 22.01 mm` (`-134.47` vs sim `-130.49 mm`); neighbor spillover MAE `18.51 → 13.51 mm` |
| `relocate_residents` (`6`) | `50.67` / `0.6739` | **`2.73` / `0.9873`** | Exact `0.0 m` prediction diff (`max_relocation_pred_diff_m = 0.0`) |
| `combined_sparse` (`12`) | `51.97` / `0.7927` | **`3.68` / `0.9899`** | — |
| `combined_large` (`15`) | `53.55` / `0.8046` | **`4.47` / `0.9873`** | — |

---

## 6. Model Export & Automated Verification Results

### 6.1 Run & Exported Model Artifacts

- Training script: `ai/training/train_navapur_v2_2.py`
- Run directory (`ai/training/runs/navapur_v2_2/`):
  - `split_manifest.json` (`SHA-256: f9b7e9329f34340ca7c61c586cda33eba362f1f75ea8e15d29438e3c40099bee`)
  - `training_config.json` (`SHA-256: 807644dd8190175da4f14e8626240734cbb1c5bc67c65b75653aec608a35a845`)
  - `training.log` (`SHA-256: b2849ff1e8ac43818ccbad62548bee7ca210c1f2913d16afbf4178f719c90190`)
  - `evaluation_report.json` (`SHA-256: 0560dc88382d921bde72934c3d2d381849d3f938af0bbe1d449e8c398923b9a8`)
  - `exp_a_equal_best.pth` (`SHA-256: 9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163`)
  - `exp_b_canonical_weighted_best.pth` (`SHA-256: 6fb81185af7279390d6839fed0eab58b274a1e7bef8b4d0f2e7813f4563ecd8a`)
  - `flood_cnn_v2_2_selected.pth` (`SHA-256: 9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163`)
- Separate model folder (`ai/models/v2_2/`):
  - `flood_cnn_v2_2_best.pth` (`SHA-256: 9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163`)
  - `flood_cnn_v2_2.onnx` (`SHA-256: eb1a4874e71538d0c918920c2c51a0e2d9339e91ba486b4a9875e95b38c6c46d`), `onnx.checker` passed, PyTorch-vs-ONNX test max abs diff **`5.543231964111328e-06 m`**.

### 6.2 Regression & Preservation Tests

- `tests/test_navapur_v2_2_training.py`: **6 passed** (verifies untouched V2.1 & pilot SHA-256 checksums, V2.2 artifact integrity, deterministic leakage-aware split manifest with `0` cross-split duplicates, contract compliance across `0/100/145/195/300/450/600 mm` on Navapur `CityState` without mutation, exact `0.0 m` relocation invariance + ONNX parity, and held-out test improvement vs General V2.1).
- Full sandboxed project regression suite (`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q`): **`98 passed, 2 skipped`** (`3.72 s`, `14` warnings from Pygame dummy renderer and legacy ONNX TorchScript exporter). Two existing cross-repo checks skip gracefully inside the sandbox where `floodline-friend-review` is inaccessible.

---

## 7. Explicit Limitations & Next Gate

1. **Fixed Navapur Geography Only:** V2.2 fine-tuned exclusively on Navapur (`15×15` fixed layout) and cannot be claimed to generalize to unseen city topologies. General V2.1 (`ai/models/v2_1/*`) must stay intact as the general-topology baseline and fallback.
2. **Retention Pond Empty-Site Coverage Gap:** `standalone_empty_pairs == 0` in both validation (`17` park, `0` empty) and test (`19` park, `0` empty). Empty-tile retention pond performance is **unvalidated** independently.
3. **Atomic Component Preset Placement:** Canonical `0.0 mm`, `100.0 mm`, and `600.0 mm` components sit in `train` because identical `(X, y)` baselines cannot cross splits. Generalization near `100 mm` / `600 mm` in `val`/`test` is supported via nearby continuous `10–200 mm` and `450–600 mm` scenarios rather than duplicate canonical copies.
4. **OpenVINO IR & Intel CPU Pending:** `openvino` is not installed in `.venv` (`openvino_installed=False`), so `flood_cnn_v2_2.xml`/`.bin` conversion and Intel Windows OpenVINO parity/latency verification were not executed.
5. **Not Yet Live-Wired:** V2.2 is **not** connected to `ai/inference.py`, `game/main.py`, or any gameplay screen, matching Phase 3.4 boundaries.

**Decision Gate:** Classified as **`Improvement with limitations`**. Recommended next step before live Navapur game integration: add standalone `empty`-tile retention pond pairs in dataset V1.1 (optional) and convert `flood_cnn_v2_2.onnx` to OpenVINO IR + verify CPU inference on Intel Windows alongside an explicit V2.1 fallback router.
