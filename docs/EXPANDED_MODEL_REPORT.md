# FLOODLINE AI — expanded surrogate: dataset, training and evaluation report

Scope: dataset generation, model architecture, training and model evaluation only.
The game, renderer, `main.py`, the numerical simulator and every deployed V1
artefact are untouched; their SHA-256 values before and after this work are in
`results/expanded/protected_artifacts.json` and match.

This report describes a **game-simulator surrogate**, not a calibrated hydraulic
model. Every label is produced by `simulation/flood_engine.py` (the V1 simulator,
unmodified). No measured flood depth is used anywhere in this experiment.

---

## 1. What was generated

Progressive, resumable generation of game-simulator scenarios at 15×15 resolution
with a fixed 3-hour storm and 12 internal steps:

| Stage | Target rows | Wall time (8 workers) | Cumulative on disk |
|---|---:|---:|---:|
| 1 | 20,000 | 1.11 min | 223.2 MiB |
| 2 | 50,000 | +1.16 min (30,000 new rows) | 557.9 MiB |
| 3 | 100,000 | +2.28 min (50,000 new rows) | 1,115.8 MiB |

The plan is a deterministic prefix: stage 2 regenerated nothing from stage 1 and
stage 3 regenerated nothing from stages 1–2. Generation is sharded at 2,000 rows
per shard, each shard written to `.tmp` files and moved into place atomically, so
an interrupted run never leaves a shard that looks complete. 100,000 rows were
reached in roughly 4.6 minutes of worker time.

### Diversity

| Property | Value |
|---|---|
| Terrain families | 12 explicit families (see `expanded/terrain.py`) |
| City families | 60 generated layouts, seeded deterministically |
| Mean simultaneous interventions per scenario | 2.27 |
| Scenarios with a wet initial state | 19.9% |

Terrain varies elevation field shape (gradients, ridges, bowls, local depressions,
terracing), water-body size and count, road density and orientation, residential
and commercial distribution, drainage capacity, blockage and surface permeability.
City layouts vary district geometry, road network and building placement. Storm
and intervention variation is layered on top: rainfall band, antecedent depth,
intervention type, count (0–6) and location.

| Rainfall band | Rows |
|---|---:|
| dry | 4,609 |
| light | 13,438 |
| moderate | 19,695 |
| heavy | 18,123 |
| near_threshold | 14,131 |
| severe | 14,450 |
| extreme | 11,569 |
| historical_reanalysis | 3,985 |

| Rainfall source | Rows |
|---|---:|
| synthetic | 96,015 |
| historical_reanalysis | 3,985 |

**Rainfall provenance is explicit.** Synthetic bands are labelled `synthetic`.
The `historical_reanalysis` band uses the 64 disjoint 3-hour ERA5 windows already
verified in `results/phase2_v1/windows.csv` (source `historical_reanalysis`), so
they are reanalysis estimates, not gauge observations. No daily total was divided
into 3-hour values, no station data was used, and no flood depth was ever
fabricated — the depth labels are simulator output for every row.

The observed historical windows are small (0–9.7 mm per 3 h), so that band is
almost entirely non-flooding. It is included because it is the only real forcing
available, and because it keeps the model honest about dry storms. It is reported
separately and does not inflate F1.

### Excluded scenario types

The experimental Bellandur Simulator V2 was **not** used as a label source: its
resolution sensitivity and missing drainage observations are still unresolved, so
training on it would treat an unvalidated model as ground truth. The June 2024
reserved forcing and its seeds were not touched.

---

## 2. Input contract (12 channels)

Channels 0–9 are byte-identical to the deployed V1 contract and in the same order,
so a V1 model can be evaluated on these tensors by slicing `[:10]`. Channels 10–11
add the two dependencies the V1 contract omitted.

| # | Channel | Scaling | Notes |
|---:|---|---|---|
| 0 | elevation | /10 | includes +0.5 m road raises, capped so the normalised value stays ≤1.0 |
| 1 | drainage capacity | /100 | includes intervention bonuses, capped at 100 |
| 2 | drainage blockage | 0–1 | |
| 3 | retention pond flag | 0/1 | |
| 4 | raised road flag | 0/1 | |
| 5 | relocated residents flag | 0/1 | |
| 6 | water body (lake) | 0/1 | depth hard-masked to 0 here, as the simulator does |
| 7 | residential | 0/1 | |
| 8 | road | 0/1 | |
| 9 | rainfall | /1000 | storm total over the fixed 3 h |
| 10 | **surface permeability** | 0–1 | new; drives the simulator's infiltration term |
| 11 | **antecedent depth** | /0.1 m | new; initial ponding the V1 contract assumed was zero |

Every channel is asserted to lie in [0, 1] at generation time; the generator
raises rather than clipping silently.

**Deliberately excluded, with reasons:**

- **Storm duration** — fixed at 3.0 h inside the V1 simulator; it is not a free
  variable, so a constant channel would add nothing.
- **Rainfall intensity** — redundant while duration is fixed (intensity = total/3 h).
- **Impervious surface fraction** — the simulator's only infiltration control is
  `surface_permeability`, so impervious fraction is its complement and would be a
  duplicate channel. It is represented indirectly through channel 10.
- **Terrain gradient** — a 3×3 convolution on channel 0 derives local gradients;
  the dilated architecture additionally sees the whole 15×15 grid.

### Compatibility

This is a **different input contract from the deployed V1 model**. It is not
silently compatible: the deployed application still feeds 10 channels to the V1
ONNX/OpenVINO model and is unchanged. Using the expanded model in the app would
require a separate deployment path (build 12 channels, or retrain on 10) and was
out of scope here. What *was* verified is that the first 10 channels are
V1-compatible: reconstructing V1 test inputs through this encoder reproduces the
stored V1 tensors exactly for intervention-free rows, and the V1 model loaded here
reproduces the published V1 metrics exactly (section 7).

---

## 3. Leakage prevention

The split is a pure function of `(terrain_id, city_id)` — never of the sample
index or the rainfall draw — so every baseline/intervention variant of a family
lands in exactly one partition.

- Terrain families 0–7 → train, 8–9 → val, 10–11 → test.
- City families 0–41 → train, 42–50 → val, 51–59 → test.

| Partition | Rows | Share |
|---|---:|---:|
| train | 70,000 | 70.0% |
| val | 15,000 | 15.0% |
| test | 15,000 | 15.0% |

Validation and test each contain three named sub-populations of 5,000:

| Sub-population | Rows | Meaning |
|---|---:|---|
| train | 70,000 | seen terrain, seen layouts |
| val_unseen | 5,000 | unseen terrain + unseen layout (validation mirror) |
| val_terrain_only | 5,000 | unseen terrain, seen layouts |
| val_city_only | 5,000 | unseen layouts, seen terrain |
| test_unseen | 5,000 | unseen terrain **and** unseen layout — the challenge set |
| test_terrain_only | 5,000 | unseen terrain, seen layouts |
| test_city_only | 5,000 | unseen layouts, seen terrain |

Verified mechanically: no `(terrain, city)` pair occurs in more than one partition,
0 duplicate scenarios across all 100,000 rows, and every shard's stored split label
was re-checked against the regenerated plan during verification.

The original 750-sample V1 test set is preserved and is used only for the backward
compatibility comparison in section 7. Test data was not used for architecture
selection, hyperparameter choice, threshold choice or early stopping; model
selection used validation only.

---

## 4. Generation engineering

- **Parallelism**: `ProcessPoolExecutor` with one shard (2,000 rows) per task,
  guarded by `if __name__ == "__main__"` for Windows spawn. Workers import neither
  torch nor pygame.
- **Bounded memory**: workers write their own shard and return only metadata, so no
  large array crosses process boundaries. Training loads one 21 MB shard at a time
  (~24 MB resident), which matters because only ~1.7 GB RAM was free.
- **Reproducibility**: each scenario's RNG seed is derived from its plan index by a
  splitmix64 hash, so a row always regenerates identically regardless of worker
  count or scheduling.
- **Resume**: a shard counts as complete only if all three files exist and the
  stored row count matches the plan, so re-running with a larger target adds only
  the missing shards.

### Measured throughput

| Workers | Rows/s | Est. 100k |
|---:|---:|---:|
| 1 | 57.8 | 28.8 min |
| 2 | 125.5 | 13.3 min |
| 4 | 248.8 | 6.7 min |
| 6 | 325.4 | 5.1 min |
| 8 | 423.5 | 3.9 min |
| 10 | 417.0 | 4.0 min |

8 workers is the plateau (10 workers oversubscribes and is slightly slower).
Measured storage: 11,424 bytes/row → 1,115.8 MiB for 100,000 rows, matching the
1,116 MiB pre-run estimate.

### Reproducibility and verification

The full 100,000-scenario dataset was generated twice from scratch, independently.
**All 50 shards were byte-identical** in both X and y (`sha256` compared per shard
in the manifests). Verification over all 100,000 rows:

| Check | Result |
|---|---|
| Tensor dimensions | 12×15×15 inputs, 15×15 targets |
| Non-finite values | 0 |
| Negative values | 0 |
| Water-body mask violations (non-zero depth on a lake cell) | 0 |
| Duplicate scenarios | 0 |
| Split independence (families crossing partitions) | 0 |
| Input range outside [0, 1] | 0 |
| Stored split vs regenerated plan | matches for every row |

---

## 5. Architecture comparison (20,000-scenario dataset)

All three models preserve 15×15 output resolution, produce non-negative depth
through a softplus head, and hard-mask water bodies to exactly zero. Identical
training protocol: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, masked MSE
over land cells, batch 128, 8 threads, 25 epochs max, patience 7, seed 1234,
validation = 4,000 held-out rows.

| Architecture | Params | Val MAE (mm) | Val F1 | Epochs | Duration |
|---|---:|---:|---:|---:|---:|
| baseline_fcn | 77,409 | 21.199 | 0.9490 | 25 | 5.34 min |
| dilated_residual_cnn | 120,641 | 22.987 | 0.9460 | 25 | 11.91 min |
| light_unet | 28,369 | 45.540 | 0.8708 | 25 | 2.61 min |

**Selection: `baseline_fcn`** — the V1 topology widened to 12 inputs. It has the
lowest validation error and costs less than half the dilated model. The dilated
residual CNN never recovered its slower start within the equal budget, and on a
15×15 grid a five-convolution stack already has an 11×11 receptive field, so
dilation 8 mostly buys padding area rather than information. The two-level U-Net
loses too much spatial precision: max-pooling to 7×7 then bilinear upsampling
erases the fine depth structure that dominates the error, so it is 2× worse on MAE.

Selection used validation only. No test row was evaluated during this step.

---

## 6. Intel CPU evidence

Measured on the demo machine, not assumed:

| Item | Value |
|---|---|
| Processor | Intel Core i7-13650HX |
| Physical / logical cores | 14 / 20 |
| PyTorch | 2.15.0+cpu |
| oneDNN / MKLDNN available | True |
| Training threads used | 8 (`torch.set_num_threads(8)`, interop 1) |

Thread setting was measured, not defaulted to the logical core count. Across 18
architecture × batch × thread combinations, **8 threads beat 14 in 12 of 18**
configurations; 14 oversubscribes these memory-bound convolutions. Example
(`baseline_fcn`, batch 128): 1,278 samples/s at 4 threads, 2,155 at 8, 1,811 at 14.

Batch 128 was chosen over 64 after the same sweep. No NPU acceleration is claimed
or used; all computation is CPU.

| Architecture | Params | Samples/s (best config) | Seconds/epoch at 70k rows |
|---|---:|---:|---:|
| baseline_fcn | 77,409 | 2,155 | 32.5 |
| dilated_residual_cnn | 120,641 | 754 | 92.9 |
| light_unet | 28,369 | 3,719 | 18.8 |

The per-sample data loader was also a real bottleneck and was replaced: a
`DataLoader` over memory maps measured only ~890 samples/s because it reopened
shards constantly. Streaming one shard at a time into RAM raised the loader above
the model's own rate.

<!-- PENDING_RESULTS -->
