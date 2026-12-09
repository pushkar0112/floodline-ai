# Final submission checklist

Status as of 8 December 2026. `[x]` = verified in this session with evidence named;
`[ ]` = still open; `[!]` = cannot be completed without something outside the repo.

## 1. Competition compliance

- [x] Requirement traceability matrix built — `docs/REQUIREMENTS_TRACEABILITY.md`
- [!] Official Intel Safe Bengaluru guide / teammate implementation guide — **not
      found**; no criterion is attributed to it and A4–A6 remain unverifiable
- [x] Intel technology used for the core workload (OpenVINO CPU inference + advisor
      scoring) — `ai/flood_predictor.py`, `results/benchmark_v2.json`
- [x] Runs fully on the local Intel machine, no cloud inference
- [!] Judge scoring rubric, submission portal format and deadline — unknown until the
      guide is supplied

## 2. Reproducible package

- [x] Source code included
- [x] Deployed model files (`flood_cnn.xml` + `.bin`), plus ONNX/PyTorch provenance
- [x] Datasets and reproducible acquisition instructions (`docs/DATA_PROVENANCE.md`,
      cached raw inputs with SHA-256 manifests)
- [x] `requirements.txt` with pinned versions; `pip check` clean
- [x] `README.md` with install, launch, controls, results and limitations
- [x] Windows launch script using the existing venv — `run_demo.bat`
- [x] Package builder — `make_submission.py`
- [x] Package verified: 120 files, ≈5.3 MB, clean extraction passes 48 tests and
      loads the model
- [x] Excluded: `.venv/`, `__pycache__/`, `.pytest_cache/`, `.git/`, `dist/`, `*.pyc`,
      superseded backups and root exploration scripts

## 3. Documentation set

- [x] `README.md`
- [x] `docs/ARCHITECTURE.md`
- [x] `docs/MODEL_CARD.md`
- [x] `docs/DATA_PROVENANCE.md`
- [x] `docs/BENCHMARK_RESULTS.md`
- [x] `docs/FINAL_TEST_REPORT.md`
- [x] `docs/LIMITATIONS.md`
- [x] `docs/REQUIREMENTS_TRACEABILITY.md`
- [x] `docs/DEMO_SCRIPT.md`
- [x] `docs/JUDGE_QA.md`
- [x] `docs/PRESENTATION_OUTLINE.md`
- [x] `docs/FINAL_SUBMISSION_CHECKLIST.md` (this file)
- [x] `docs/PROJECT_STATUS.md`
- [x] `docs/FINAL_ENGINEERING_REPORT.md`
- [x] `docs/RAINFALL_PHASE2.md` (existing rainfall audit)

## 4. Scientific integrity

- [x] App states V1 predicts simulator-generated depth (panel, dashboard, bottom bar,
      help)
- [x] 98.85% F1 never described as real-world forecasting accuracy
- [x] V2 deferral explained with the gate and the sensitivity evidence
- [x] Suspect station observations quality-flagged and never used as labels
- [x] No daily total used as a 3-hour storm total
- [x] Relocation described as exposure reduction, not mitigation (on-screen hint and
      demo data: 194 fewer exposed, depths unchanged)
- [x] Downstream depth increases disclosed (`max_local_increase_mm` in UI and JSON)
- [x] Experimental geography labelled on screen
- [x] Every quoted number reproducible via a script in the repo

## 5. Engineering

- [x] 48 tests pass; suite restricted to `tests/` via `pytest.ini`
- [x] No broken imports; no hardcoded absolute paths; no TODO/FIXME markers
- [x] Model-load failure handled with a labelled simulator fallback
- [x] Label clipping fixed at the cause and guarded by a test
- [x] Stale help text replaced with the complete control list
- [x] Misleading always-zero "Water level" field removed from the tile panel
- [x] Measured benchmark with thread sweep, FP16 comparison, INT8 rationale
- [x] 4-thread default proven bit-identical to the previous 8-thread output

## 6. Presentation readiness

- [x] Five-minute demo script with exact controls and expected numbers
- [x] 10-slide outline
- [x] 34 judge Q&A entries grounded in implementation
- [x] 60-second, 3-minute and 5-minute pitch scripts
- [ ] Rehearse aloud against a timer
- [ ] Run the demo once on the actual venue display

## 7. Explicitly not done (no authorisation / no input)

- **No git commit and no push.** The working tree is left as-is.
- **No official guide verification** (guide not available).
- **No legal review** of ODbL share-alike obligations for the derived OSM grids.
- **No retraining** of V1 and no V2 training (gate closed by design).
- **No deletion** of backups, superseded scripts or user files.
- **No deployment or upload** anywhere.

## 8. Package contents

`dist/floodline_ai_submission.zip` (120 files, ≈5.3 MB, ≈13.5 MB uncompressed)
contains:

| Area | Contents |
|---|---|
| Application | `main.py`, `game/`, `ai/`, `simulation/`, `advisor.py`, `scenario_tools.py` |
| Build/repro | `generate_dataset.py`, `train_flood_cnn.py`, `export_flood_model.py`, `visualize_predictions.py`, `audit_surrogate.py`, `benchmark_openvino.py`, `verify_demo_scenarios.py`, `make_submission.py` |
| Data scripts | `station_events.py`, `rainfall_pilot.py`, `rainfall_phase2.py`, `bellandur_pilot.py`, `pilot_rasters.py`, `bellandur_replay.py`, `compare_terrain.py` |
| Models | `flood_cnn.xml/.bin/.onnx/.pth`, training + benchmark reports, `v1_fp16/` comparison IR |
| Data | `data/flood_dataset.npz` (3.2 MB) + JSON, `data/real_world/`, `data/hybrid/` with manifests |
| Evidence | `results/benchmark_v2.json`, `demo_scenarios.json`, `v1_readonly_audit.json`, `bellandur_v1/`, `phase2_v1/`, `scenario_reports/`, `flood_predictions.png` |
| Tests | `tests/` (7 files, 48 tests), `pytest.ini` |
| Docs | the 14 documents listed above |
| Meta | `requirements.txt`, `run_demo.bat`, `PACKAGE_MANIFEST.json` (per-file SHA-256) |

Deliberately excluded from the archive: `main_backup.py`, root `flood_engine.py`,
`simulation/flood_engine_backup.py`, and the 11 root `test_*.py` exploration scripts
(one of which shadows `tests/test_interventions.py`). They remain in the working
tree for provenance; see `PACKAGE_MANIFEST.json` → `excluded`.

## 9. Hand-over steps at the venue

1. Copy the zip, extract anywhere with a short path (no spaces preferred).
2. Create the environment once: `py -3.11 -m venv .venv` then
   `.venv\Scripts\python -m pip install -r requirements.txt`
   (or copy the existing `.venv` — it is not in the archive by design).
3. `.venv\Scripts\python -m pytest tests -q` → expect `48 passed`.
4. `run_demo.bat` → confirm the AI panel header reads `OpenVINO FP32 (4T)`.
5. Follow `docs/DEMO_SCRIPT.md`.
