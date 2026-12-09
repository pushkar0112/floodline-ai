# Requirements traceability matrix

## Status of the official competition guide

**The official Intel Safe Bengaluru hackathon guide and the teammate
implementation guide were not found.** Searches for the event brief, rulebook and
judging criteria returned only unrelated Intel hackathons (2024–2026) and unrelated
Bengaluru hackathons; no repository file, PDF or `docs/` entry contains them
(`AGENTS.md` itself records "No competition guide identified").

Consequences, stated plainly:

- No requirement in this matrix is attributed to the official guide, because none
  could be read. Fabricating judge criteria would be worse than admitting the gap.
- The matrix traces the requirements that **are** evidenced: the project brief in
  `AGENTS.md`, the owner's final-submission instruction set, the project's own
  scientific-integrity rules, and ordinary reproducibility expectations.
- Rows marked **Unverifiable** are exactly the ones that need the real guide.

Status vocabulary: **Verified** (evidence exists and was executed in this session),
**Partial** (implemented, evidence incomplete), **Blocked** (cannot proceed without
missing input/authority), **Unverifiable** (needs the official guide).

## A. Competition and submission requirements

| ID | Requirement | Source | Implementation | Evidence | Status | Remaining action |
|---|---|---|---|---|---|---|
| A1 | Use Intel technology meaningfully | Owner + `AGENTS.md` | OpenVINO FP32 IR inference for every prediction and every advisor shortlist score | `ai/flood_predictor.py`, `results/benchmark_v2.json` | Verified | None |
| A2 | Run on an eligible Intel PC, on-device | `AGENTS.md` | i7-13650HX, CPU-only execution, no cloud inference | `results/benchmark_v2.json` (`cpu`), `models/benchmark_report.json` | Verified | Confirm eligibility wording in the real guide |
| A3 | Working interactive prototype | Owner | Pygame application, headless-tested event loop | `main.py`, `tests/test_demo_startup.py`, `tests/test_ui_labels.py` | Verified (headless) | Human display/ergonomics pass |
| A4 | Team-size / registration / eligibility rules | (would be official guide) | — | — | **Unverifiable** | Provide the guide |
| A5 | Submission format, deadline, portal, upload limits | (would be official guide) | Package built at `dist/floodline_ai_submission.zip` | `make_submission.py` | **Unverifiable** | Provide the guide, then re-check package against limits |
| A6 | Judging weights and scoring rubric | (would be official guide) | — | — | **Unverifiable** | Provide the guide |
| A7 | Required Intel toolchain version or toolkit list | (would be official guide) | OpenVINO 2026.5.0 (installed, verified) | `models/benchmark_report.json`, `results/benchmark_v2.json` | Partial | Confirm the required toolkit against the guide |

## B. Functional requirements (game and demo)

| ID | Requirement | Source | Implementation | Evidence | Status | Remaining action |
|---|---|---|---|---|---|---|
| B1 | Rainfall slider works | Owner mission §4 | Mouse drag + wheel-free track, `Up`/`Down` ±50 mm, clamped 0–1000 | `main.py` `rain_from_mouse`/`set_rainfall`; headless run exercised `T`+arrows | Verified | Manual drag feel |
| B2 | Flood severity legend visible | Owner mission §4 | Four-band legend 0.01–0.15, 0.15–0.45, 0.45–0.75, 0.75+ m in the AI panel | `main.py` `draw_ai_panel`; label-fit test | Verified (layout) | Visual confirmation |
| B3 | AI dashboard readable | Owner mission §4 | Full-screen impact panel, fitted text, 13/14 lines | `main.py` `draw_ai_dashboard`; `D` in headless run | Verified (layout) | Visual confirmation |
| B4 | Historical rainfall selection works | Owner mission §4 | `T` cycles ERA5 peaks 6.4 mm (2022-09-06T14:00Z) / 9.7 mm (2024-10-22T14:00Z) | `scenario_tools.historical_peak`, `results/phase2_v1/windows.csv`, `tests/test_contract.py`, caption assertion in `tests/test_ui_labels.py` | Verified | None |
| B5 | Geographic preview works | Owner mission §4 | `G` loads `results/bellandur_v1/geography.png` (1000×340) with attribution and an "offline experiment" warning | `main.py`, headless `G` run | Verified (load/render) | Visual confirmation |
| B6 | Intervention recommendation mode works | Owner mission §4 | `A` runs two-round search, prints actions, writes JSON report | `advisor.py`, `scenario_tools.export_plan`, report `results/scenario_reports/*.json`, `tests/test_contract.py` | Verified | None |
| B7 | Before/after comparison works | Owner mission §4 | `B` toggles original vs modified city predictions at identical rainfall | `main.py` `show_baseline`, baseline/dirty flags | Verified (headless toggle) | Visual confirmation |
| B8 | Reset behaviour works | Owner mission §4 | `R` → confirm, `Y` restores city, budget, 600 mm, source label and indices | `main.py` `reset_city`, caption assertion in `tests/test_ui_labels.py` | Verified | None |
| B9 | Model-loading failure handled | Owner mission §4 | `SimulatorPredictor` fallback, labelled backend, notification | `ai/flood_predictor.py`, `tests/test_contract.py` | Verified | None |
| B10 | Instructions explain all controls | Owner mission §4 | Two-column help overlay lists every key, plus top bar, bottom bar and panel hints | `game/renderer.py` `draw_help_overlay`, `draw_bottom_panel` | Verified (headless `H`) | Visual confirmation |
| B11 | Experimental geographic feature labelled | Owner mission §4 | Overlay text "Offline terrain preview only. Not a live flood forecast." | `main.py` geographic branch | Verified | None |
| B12 | Original V1 mode preserved | `AGENTS.md` guardrails | V1 dataset, weights, exports, simulator untouched; only additive UI/`predict`-adjacent changes | `data/flood_dataset.*`, `models/*`, `simulation/flood_engine.py` unchanged; 4-thread change proven bit-identical | Verified | None |
| B13 | Fix clipping / overlapping labels | Owner mission §4 | `_fit_width` helper + shortened names/hints; measured before/after | label widths 203/192 px → ≤168 px; `tests/test_ui_labels.py` | Verified | Visual confirmation |
| B14 | No misleading water-depth field | Owner mission §4 | Removed the legacy "Water level" row that showed an always-zero non-AI field; replaced by "AI depth: see AI panel" | `game/renderer.py` `draw_right_panel` | Verified | None |

## C. Scientific integrity requirements

| ID | Requirement | Source | Implementation | Evidence | Status | Remaining action |
|---|---|---|---|---|---|---|
| C1 | State that V1 predicts simulator-generated depth | Owner mission §3 | "CNN depth = simulator-trained estimate. Not a real-world forecast." in bottom bar, AI panel, dashboard, help | `main.py`, `game/renderer.py` | Verified | None |
| C2 | Do not present 98.85% F1 as real-world accuracy | Owner mission §3 | Consistently described as agreement with held-out simulator labels; stated in README, model card, limitations | `README.md`, `docs/MODEL_CARD.md`, `docs/LIMITATIONS.md` | Verified | None |
| C3 | Explain V2 deferral | Owner mission §3 | Gate + sensitivity reasons documented | `docs/LIMITATIONS.md` "Why V2 training was deferred", `docs/MODEL_CARD.md` | Verified | None |
| C4 | Suspect observations clearly quality-flagged | Owner mission §3 | Condition 3 / quality 2 flags preserved; kept, never used as labels | `data/real_world/noaa_isd_v1/event_reports.csv`, `docs/DATA_PROVENANCE.md`, `tests/test_pilot_artifacts.py` | Verified | None |
| C5 | No daily totals used as 3-hour totals | Owner mission §3 | Only disjoint 3-hour sums from hourly reanalysis; daily station totals stay descriptive | `results/phase2_v1/windows.csv`, `docs/RAINFALL_PHASE2.md` | Verified | None |
| C6 | Separate relocation from physical mitigation | Owner mission §3 | Hint "Cuts exposure, not depth"; demo shows 194 fewer exposed with unchanged depths | `game/interventions.py`, `results/demo_scenarios.json` | Verified | None |
| C7 | Disclose downstream depth increases | Owner mission §3 | Every recommended action carries `max_local_increase_mm`, shown in UI notification and JSON | `advisor.py`, `scenario_tools.py` | Verified | None |
| C8 | Distinguish observation / reanalysis / simulation / real geometry / estimated parameters | Owner mission §3 | Classification table for every displayed number | `docs/DATA_PROVENANCE.md` | Verified | None |
| C9 | No fabricated evidence or results | `AGENTS.md` guardrails | All numbers recomputed this session by scripts in the repo | `results/demo_scenarios.json`, `results/benchmark_v2.json`, `results/scenario_reports/*` | Verified | None |

## D. Engineering quality requirements

| ID | Requirement | Source | Implementation | Evidence | Status | Remaining action |
|---|---|---|---|---|---|---|
| D1 | No broken imports | Owner mission §2 | Full suite + headless app import cleanly | `pytest tests` 48 passed | Verified | None |
| D2 | No hardcoded absolute paths | Owner mission §2 | `Path(__file__).resolve()` everywhere; search for drive letters returned nothing | repo-wide search | Verified | None |
| D3 | No missing dependencies | Owner mission §2 | Declared in `requirements.txt`; installed set matches | `pip check` output in `docs/FINAL_TEST_REPORT.md` | Verified | None |
| D4 | Duplicate/obsolete files identified | Owner mission §2 | Listed and excluded from the package, not deleted | `docs/FINAL_SUBMISSION_CHECKLIST.md` | Verified | Owner decision on deleting later |
| D5 | Runtime errors fixed | Owner mission §2 | Startup crash on missing model removed; dead `Total pop.` code removed; mis-keyed benchmark comparison fixed | this session's diffs | Verified | None |
| D6 | Correct metrics | Owner mission §2 | Re-audited 750 samples; F1/MAE/RMSE/IoU reproduced; model-vs-simulator cell-count difference disclosed | `results/benchmark_v2.json`, `results/demo_scenarios.json` | Verified | None |
| D7 | Consistent terminology | Owner mission §2 | "Relocate Residents" unified; "V1", "simulator-trained", "ERA5 estimate" used consistently | docs set | Verified | None |
| D8 | Missing data files | Owner mission §2 | All referenced artefacts exist (`windows.csv`, `geography.png`, datasets, weights) | run-time checks in this session | Verified | None |
| D9 | Unsupported model inputs rejected | Owner mission §2 | Rainfall outside 0–1000 and any wet city raise `ValueError` | `tests/test_contract.py` | Verified | None |
| D10 | Preprocessing consistency | Owner mission §2 | Single `encode_city` shared by training and inference | `generate_dataset.py`, `ai/flood_predictor.py` | Verified | None |
| D11 | Security/privacy | Owner mission §2 | No credentials, no network calls at runtime, no personal data; only public data cached | `docs/DATA_PROVENANCE.md`; `.gitignore` | Verified | None |
| D12 | Reproducibility | Owner mission §2 | Deterministic seeds, manifests with SHA-256, scripts for every number | `verify_demo_scenarios.py`, `benchmark_openvino.py`, manifests | Verified | None |

## E. Packaging and presentation requirements

| ID | Requirement | Source | Implementation | Evidence | Status | Remaining action |
|---|---|---|---|---|---|---|
| E1 | Clean submission structure without venv/caches | Owner mission §8 | `make_submission.py` builds `dist/floodline_ai_submission.zip` | script output | Verified | Re-run after any change |
| E2 | Windows launch script using the existing venv | Owner mission §8 | `run_demo.bat` | file present; logic reviewed | Verified (logic) | Double-click test by owner |
| E3 | Requirements, README, install/launch instructions | Owner mission §8 | `requirements.txt`, `README.md` | — | Verified | None |
| E4 | Architecture, model card, provenance, benchmarks, tests, limitations | Owner mission §8 | `docs/ARCHITECTURE.md`, `MODEL_CARD.md`, `DATA_PROVENANCE.md`, `BENCHMARK_RESULTS.md`, `FINAL_TEST_REPORT.md`, `LIMITATIONS.md` | — | Verified | None |
| E5 | Licence and attribution information | Owner mission §8 | Per-source licences and credits | `docs/DATA_PROVENANCE.md` | Verified | Legal review before public release |
| E6 | 10-slide outline, 25+ judge Q&A, 3 pitch lengths | Owner mission §9 | `docs/PRESENTATION_OUTLINE.md`, `docs/JUDGE_QA.md` | — | Verified | Rehearse aloud |
| E7 | Five-minute demo script with exact controls and expected outcomes | Owner mission §5 | `docs/DEMO_SCRIPT.md` | numbers from `results/demo_scenarios.json` | Verified | Rehearse on the venue display |
| E8 | Final checklist | Owner mission §10 | `docs/FINAL_SUBMISSION_CHECKLIST.md` | — | Verified | None |

## F. Deliberately out of scope

| Item | Why |
|---|---|
| Retraining V1 or training V2 | V2 gate unmet; V1 accepted and preserved |
| Real-time weather or gauge API in the app | No verified subdaily feed; would imply operational forecasting |
| Cloud/GPU inference | Competition requires eligible Intel CPU work; GPU.0/GPU.1 exist but are unused |
| INT8 quantisation | NNCF absent; unvalidated quantisation would risk the verified FP32 deployment |
| Deleting backups or regenerating V1 artifacts | Explicitly protected by the owner and `AGENTS.md` |
| Git commit or push | Not authorised |

## Consolidated remaining actions

1. Obtain the official guide and re-check rows A4, A5, A6, A7.
2. Human pass on the venue display: slider drag feel, help overlay legibility,
   geographic overlay, dashboard, and window focus behaviour.
3. Decide whether superseded root scripts should be deleted (currently kept).
4. Legal review of ODbL share-alike before any public release of derived OSM grids.
