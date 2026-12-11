# FLOODLINE AI — Dataset Readiness Report

**Status:** `PENDING_DATASET`
**Dataset NPZ Path:** `data/flood_dataset.npz`
**Metadata JSON Path:** `data/flood_dataset.json`

## Dataset Availability
- **Finding:** Missing required dataset file(s): data/flood_dataset.npz, data/flood_dataset.json
- Production dataset generation remains blocked because `simulation/flood_engine.py` currently returns `DEMO_PLACEHOLDER` (`is_demo=True`).
- No fake flood-depth labels were generated, and production training has NOT started.

## Generator Readiness Summary
- **10-Channel Preprocessing:** Reuses `ai.inference.build_model_input_tensor` directly.
- **Strict Guards Active:** Rejects `is_demo=True`, `source='DEMO_PLACEHOLDER'`, missing/invalid outputs, wrong dimensions, `NaN`, `Inf`, and negative depths.
- **Dry-Run Verified:** `python -m ai.training.generate_dataset --dry-run` validates scenario isolation, `(6, 10, 15, 15) float32` tensors, and shared `group_id` assignment without writing files.
- **Ready for Real Simulator:** **Yes** — awaiting teammate hydrodynamic simulator (`is_demo=False`).

## Required Before Production Training
1. Connect the teammate's real flood simulator in `simulation/flood_engine.py` (`is_demo=False`).
2. Generate `data/flood_dataset.npz` and `data/flood_dataset.json` (`1,000–5,000` scenarios) via `python -m ai.training.generate_dataset`.
3. Re-run `python -m ai.training.validate_dataset` to verify `VALIDATED` status.
