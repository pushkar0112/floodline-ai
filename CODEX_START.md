# First Codex task — FLOODLINE AI

Read `AGENTS.md` in the project root and inspect the actual repository. Continue our existing working project, not a new implementation.

Use native Windows and the existing `.venv\Scripts\python.exe`. Check the current source, V1 dataset metadata, training/benchmark reports and available tests. Preserve existing user changes and all V1 artifacts. Do not commit, push, reset, retrain V1 or redesign the UI.

Run focused baseline checks (start with `python -m pytest tests -q` using the venv executable). Create/update `docs/PROJECT_STATUS.md` with verified status, discrepancies, commands/results and next steps. Do not stop at a plan if the checks pass.

Then begin Phase 1 of real-world data incorporation: find and verify a suitable publicly available Bengaluru rainfall source, preferably subdaily gauge observations from KSNDMC/OpenCity, or a documented alternative. Verify source URL, terms/license, units, cadence, timestamps and station/location coverage. Request network/download permission if required. Start with a small sample, not a bulk download. Implement reproducible ingestion and provenance metadata plus tests, and compute valid 3-hour rainfall totals only when source resolution and completeness permit. Do not fabricate rainfall, depth labels or source metadata. If no suitable source is accessible, document exact blockers, build the ingestion interface with explicitly synthetic test fixtures, and tell me what real file or access is needed.

Keep outputs separate from V1 (`data/real_world`, `data/hybrid`, versioned reports). Do not train a new model until input compatibility and data provenance are established. Real rainfall + simulated depths is real-data-informed synthetic supervision, not measured flood ground truth.

At the end summarize what was actually inspected/changed/run, real data acquired or blocker, tests and results, and the next concrete task. Continue directly with implementation within granted permissions. Ask only if necessary.
