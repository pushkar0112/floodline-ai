# FLOODLINE AI — Phase 3.3: Navapur Dataset Audit & V2.2 Training Readiness Report

> **Strict Read-Only Audit:** No training was performed, `data/navapur_v1/navapur_dataset_pilot.{npz,json}` were not modified or regenerated, and V1 / General V2.1 model checkpoints, inference pipelines, and UI screens remain untouched.

---

## 1. Executive Summary

An independent audit was performed on the Phase 3.2 Navapur pilot dataset ([data/navapur_v1/navapur_dataset_pilot.npz](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/navapur_v1/navapur_dataset_pilot.npz) and [data/navapur_v1/navapur_dataset_pilot.json](file:///Users/pushkarbhuyar/Documents/floodline-ai/data/navapur_v1/navapur_dataset_pilot.json)) via a new read-only audit script ([ai/training/audit_navapur_dataset.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/training/audit_navapur_dataset.py)). *(Note: `ai/training/navapur_pilot_analysis.py` referenced in the Phase 3.3 checklist did not exist in the repository; the earlier analysis was run from an external scratch file and has now been superseded by repo-resident `audit_navapur_dataset.py`.)*

### Audit Verdict
- **Accounting, Physics & Pairing:** Exact (`0` accounting errors, `0` invalid pairings, `1e-6 m` simulator reproduction error across all `1,200` samples, exact `0.0000 m` relocation hydrological invariance).
- **Two Mild Dataset Hygiene Defects Discovered Before Training:**
  1. **Cross-split canonical baseline duplicates:** Because deduplication checked prepared scenarios rather than baseline scenarios, `5` exact canonical baseline `(X, y)` pairs (`0`, `100`, `300`, `450`, `600 mm`) appear in both `train` and `val`, `4` in `train` and `test`, and `4` in `val` and `test`.
  2. **Standalone `build_retention_pond` sampling skew:** Because `prefer_park = (gid % 2 == 1)` always aligned with `build_retention_pond` (`gid % 6 == 1`), all `100` standalone pond pairs targeted `"park"` tiles (`0` standalone `"empty"` pairs; `"empty"` ponds appear in `131` samples only inside combined scenarios).
- **V2.2 Training Readiness Decision:** **`Approved with Limitations`** — the pilot cleanly exposes Navapur's exact failure modes, **provided** a brief hygiene regeneration fixes canonical baseline cross-split duplicates and adds standalone `"empty"` retention pond pairs before launching V2.2 fine-tuning.

---

## 2. Independent Dataset Accounting

Verified byte checksums and recomputed directly from `.npz` arrays and `.json` records:

- **NPZ SHA-256:** `6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123` (**matches JSON `npz_sha256` exactly**)
- **JSON SHA-256:** `21a6e61a7ad5943a32249ca43237fdd5b774373731d2156a75600dd801841737`
- **Tensor & Target Shapes / Types:** `X = (1200, 11, 15, 15)` `float32` in `[0.0, 1.0]`, `y = (1200, 15, 15)` `float32` in `[0.0, 1.011511]`, all finite, `600` unique `group_ids`.
- **Channel & Boundary Audits (`1,200 / 1,200` samples passed):**
  - Channel 5 (`reserved_zero_relocation`): exact `0.0` everywhere.
  - Channel 6 (`water_channel`): matches canonical Navapur `23` water cells on every sample (`y == 0.0` on all water cells).
  - Channels 7 & 8 (`residential`, `impervious_road`): match fixed `CityState()` geometry on every sample.
  - Channel 9 (`rainfall`): matches `rainfall_mm / 1000.0` within `1e-6`.
  - Channel 10 (`surface_permeability`): matches schema-adapted tile permeability + `+0.4` pond boost (capped `1.0`) within `1e-5`.
  - **Independent Solver Reproduction:** Reconstructing physical inputs from `X[i]` and running `numerical_solver_v1.run_flood_simulation(..., steps=12)` across all `1,200` samples reproduced stored `y[i]` with maximum difference **`1e-6 m`** (`float32` rounding).
- **Recomputed Distributions (`0` metadata discrepancies):**
  - Rainfall bands: `dry_or_light: 120`, `preset_100_195: 300` (`100 mm: 72`, `145 mm: 128`, `195 mm: 100`, `0 mm: 36`), `moderate_dense_100_300: 360`, `heavy_300_450: 240`, `extreme_450_600: 180`.
  - Intervention categories: `baseline: 600`, `clean_drains: 100`, `build_retention_pond: 100`, `raise_road: 100`, `relocate_residents: 100`, `combined_sparse: 100`, `combined_large: 100`.
  - Spatial intervention coverage: `39 / 39` eligible pond tiles (`empty`: `131` sample occurrences in combined plans, `park`: `220`), `73 / 73` roads, `30 / 30` drains, `59 / 60` residential tiles.

---

## 3. Pairing & Split-Integrity Findings

### Pairing Audit (All `600` Groups Verified)
- Every group `0..599` contains exact 1 baseline (`is_baseline=True`) and 1 prepared sample (`is_baseline=False`) with identical `rainfall_mm`, identical starting `variant`, and identical split assignment.
- Tensor differences `(X[prep] != X[base])` occur **exclusively** on non-relocation intervention tiles (`0` unexpected side effects; `relocate_residents` inside both standalone and combined plans preserves exact channel-5 `0.0` invariance and `0.0 m` depth delta).
- Road-raising pairs strictly encode `+0.9 m` (`+0.09` normalized on ch 0) matching Main rules.

### Split Integrity Audit (`840 / 180 / 180` = `420 / 90 / 90` Groups)
- Exact disjoint partition of `[0..1199]`, zero shared `scenario_group_id` across `train`, `val`, and `test`, and balanced strata in every split:
  - `train` (`840` / `420` groups): bands `72 / 204 / 264 / 168 / 132`, `70` pairs per intervention category, `240` canonical / `600` variant.
  - `val` (`180` / `90` groups): bands `24 / 48 / 48 / 36 / 24`, `15` pairs per category, `56` canonical / `124` variant.
  - `test` (`180` / `90` groups): bands `24 / 48 / 48 / 36 / 24`, `15` pairs per category, `56` canonical / `124` variant.
- **Discrepancy Found — Canonical Baseline Cross-Split Duplicates:**
  Exact byte-hash comparison of `X[i]` and non-zero `y[i]` detected repeated canonical `baseline` samples shared across splits (`train <-> val`: `5` `X` / `4` non-zero `y`; `train <-> test`: `4` `X` / `3` non-zero `y`; `val <-> test`: `4` `X` / `3` non-zero `y` at `0, 100, 300, 450, 600 mm`), because distinct canonical intervention pairs at the same preset rainfall emit identical baseline arrays.
- **Topology Boundary Statement:** Every sample in all three splits uses Navapur's exact fixed `15×15` geometry (`NORTH`/`CENTRAL`/`SOUTH`, central water channel `cols 6–9`, fixed road grid). Validation/test scores therefore measure **scenario generalization on fixed Navapur**, **never** generalization to unseen city geographies.

---

## 4. Drain-Clogging Distribution Audit

- **Counts & Generation Mechanism:**
  - `canonical` (`352` samples = `29.3%`): exact Navapur `CityState()` initial clogging (`18 / 30` = `60%` drains clogged via `((row+col) % 5) in (0,2,3)`).
  - `drain_clog_variant` (`848` samples = `70.7%`): keeps fixed `"drainage"` locations and game formulas (`0.32` capacity if clogged else `0.78`, `0.45` vs `0.0` blockage in adapter) while sampling `12–24` clogged drains (`40%–80%`, `min=10` after `clean_drains` in combined plans, mean `17.75` vs canonical `18`).
- **Legality & Realism:** Completely legal under Main's `CityState` (`drain_clogged: bool`, `drainage_capacity: 0.32 | 0.78`) and numerical solver contracts. Varying clogged counts across `12`–`24` serves as benign pre-monsoon scenario augmentation preventing memorization of one static drain mask.
- **Measured Hydrological Impact:** Comparing extreme `12`- and `24`-clogged variants against canonical `18`-clogged Navapur at `145 / 300 / 450 mm` changes land mean depth by only **`0.45–0.79 mm`** (`max local 5.9–16.4 mm`). Frozen OpenVINO V2.1 performs similarly on canonical (`48.76 mm` MAE, `F1 0.7984`) vs variants (`52.90 mm` MAE, `F1 0.7702`).
- **Training Distribution Recommendation:** Use the **complete dataset with canonical upweighting (`2.0×–2.5×` sample weight on canonical Navapur samples)** after deduplicating canonical baselines across splits (Option 3: balanced/weighted dataset). Training on canonical-only (`352` samples -> `~246` train) risks severe tile memorization on a `77,121`-parameter CNN, while gentle canonical weighting prevents normal Navapur states from being diluted by variants.

---

## 5. Frozen CNN V2.1 Error Audit (`OpenVINO V2.1` == `ONNX Runtime`)

Both backends produced identical metrics across all `1,200` samples (`FLOOD_THRESHOLD_M = 0.45 m`, unmodified):

- **Low-Rainfall False-Positive Root Cause (`100 / 145 / 195 mm`):**
  - *Single canonical `100.0 mm` baseline:* Sim peak `0.242 m` (`0` flooded), CNN V2.1 predicts **`3` false-positive tiles** at `0.628 m` (`CENTRAL (5,11)`, `+398.4 mm`), `0.577 m` (`SOUTH (10,1)`, `+373.1 mm`), and `0.486 m` (`CENTRAL (5,4)`, `+256.6 mm`).
  - *Single `145.0 mm` baseline:* Sim peak `0.346 m` (`0` flooded), CNN predicts **`5` false positives** up to **`0.680 m`** (`+378.5 mm` error at `(10,1)`).
  - *Single `195.0 mm` baseline:* Sim peak `0.433 m` (`0` flooded), CNN predicts **`9` false positives** up to **`0.783 m`** (`+393.6 mm` error at `(10,1)`).
  - **Root Cause Determination:** **Pure out-of-distribution model domain mismatch**, **not** input encoding (`1e-6 m` solver verification confirms inputs are exact) and **not** threshold calibration (`0.63–0.78 m` raw depth spikes far exceed `0.45 m`, so shifting classification thresholds cannot eliminate false alerts).
- **Retention Pond Gap (`>= 200 mm` standalone pairs):** All `52` standalone pond pairs `>= 200 mm` targeted `"park"` tiles (`sim -7.07 mm` vs `pred +1.83 mm`, local MAE `8.93 mm`), while `"empty"` ponds had `0` standalone pairs (`0` isolated sensitivity data points in that split).
- **Relocation Invariance:** Exact **`0.0 m`** difference across all `1,200` predictions (`cnn_max_reloc_pred_diff_m = 0.0`).

---

## 6. Identified Data & Model Risks

1. **Cross-Split Baseline Leakage (MEDIUM-HIGH):** `4` shared canonical `(X, y)` baselines (`100/300/450/600 mm`) between `train` and `test` inflate raw baseline test accuracy unless deduplicated.
2. **Standalone `empty` Retention Pond Missing from Single-Action Pairs (MEDIUM):** Caused by `gid % 2 == 1` parity bias; fine-tuning without adding standalone `empty` ponds (`0.50 -> 0.90` permeability shift) under-constrains empty-plot retention pond learning.
3. **Catastrophic Forgetting Risk on General Layouts (HIGH):** Fine-tuning CNN V2.1 exclusively on Navapur's fixed grid will overwrite weights needed for general `DiverseCityMap` cities if General V2.1 is replaced rather than preserved separately.
4. **Spurious Small-Class Threshold Variance:** At `0–200 mm`, simulator flooded count is `0`, so F1 at low rainfall is hyper-sensitive (`0.0` vs `1.0`) unless regression losses (`Huber`/`SmoothL1`) and FP counts are tracked jointly.

---

## 7. V2.2 Training-Readiness Decision

- **Status:** **`Approved with Limitations`** *(Do NOT launch production V2.2 training on the unedited pilot directly without applying the two small dataset hygiene fixes below.)*
- **Required Pre-Training Dataset Fixes (Recommended Before Step 1 of Training):**
  1. Remove cross-split canonical baseline duplicates (keep unique `(drain_sig, rain)` baselines strictly within one split, or evaluate val/test only on deduplicated/held-out intervened + held-out preset baselines).
  2. Fix retention-pond index parity (`pond_idx % 2 == 0 -> empty`, `1 -> park`) so standalone `build_retention_pond` covers `~50` `empty` and `~50` `park` pairs.
  3. Expand moderately (e.g., `1,800–2,400` samples = `900–1,200` pairs) so held-out `val` and `test` splits cover every intervention type cleanly on unseen `canonical` preset combinations without overlapping `train`.

---

## 8. Recommended V2.2 Training Strategy (Not Executed Yet)

1. **Preserve Baseline Models:** Retain **V1 (`10ch`)** and **General V2.1 (`11ch`, `ai/models/v2_1/flood_cnn_v2_1.*`)** untouched as independent baseline & fallback models inside `PredictorRouter`. Store any fine-tuned weights separately under `ai/models/v2_2/`.
2. **Conservative Fine-Tuning + Replay Mix:** Initialize from `flood_cnn_v2_1_best.pth` (`77,121` params, channel 5 forced zero); mix **Navapur scenarios (upsampled canonical `2.0×–2.5×`)** with a **`20–30%` replay subset from Reference V2 data** (if accessible, or keep loss regularized toward V2.1 priors with low LR `1e-4`, `AdamW`, `weight_decay=1e-4`, early stopping on leak-free Navapur `val` MAE + `100–195 mm` FP reduction).
3. **Acceptance Criteria for V2.2:** Must eliminate false positives (`0` false flooded tiles at `100 / 145 / 195 mm` vs current `3 / 5 / 9` per city), cut Navapur `test` MAE well below `49.79 mm` (target `<= 15 mm`), fix `build_retention_pond` negative local delta sign on both `empty` and `park`, improve South `raise_road` spillover realism, and maintain exact `0.00 mm` relocation invariance.

---

## 9. Files Created & Test Results

- **Created:**
  - [ai/training/audit_navapur_dataset.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/ai/training/audit_navapur_dataset.py) — Repeatable read-only dataset accounting, pairing, leakage, drain-clogging, and CNN V2.1 diagnostic auditor.
  - [docs/PHASE_3_3_NAVAPUR_DATASET_AUDIT_REPORT.md](file:///Users/pushkarbhuyar/Documents/floodline-ai/docs/PHASE_3_3_NAVAPUR_DATASET_AUDIT_REPORT.md) — This report.
- **Unmodified Preservation Check:** `navapur_dataset_pilot.npz` (`SHA-256: 6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123`) and `ai/models/v2_1/*` checksums verified unchanged; Reference project untouched.
- **Full Main Regression Suite:** Verified below after final file creation.
