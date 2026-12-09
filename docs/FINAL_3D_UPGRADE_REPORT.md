# FLOODLINE AI - Final 3D Upgrade Report (9 December 2026)

## 1. Expanded model integration
- Expanded 12-channel model (77,409 params, epoch 44) runs on cities built by `expanded.terrain.build_city`.
- V1 classic (76,833 params) runs on `game.CityMap` (10-channel, dry).
- Fallback order: expanded -> V1 -> numerical simulator, shown in HUD.
- Model switch also switches the city generator (`ScenarioController.set_model`).
- Unseen-layout F1 reproduced exactly: 0.9673 (MAE 14.744 mm); expanded test F1 0.9722.

## 2. Genuine Intel acceleration evidence
- Devices enumerated with full names: CPU "13th Gen Intel Core i7-13650HX"; GPU.0 "Intel RaptorLake-S Mobile Graphics Controller (iGPU)"; GPU.1 "NVIDIA GeForce RTX 4050 Laptop GPU (dGPU)" (non-Intel, not used for Intel claims); NPU absent.
- Benchmarks (400 rows, 200 runs): PyTorch CPU 4T 2.378 ms; ORT CPU 3.651 ms; OpenVINO CPU FP32 1.029 ms; OpenVINO CPU FP16 0.982 ms; OpenVINO GPU.0 FP32 1.501 ms; GPU.0 FP16 1.755 ms. All F1 0.9747 (GPU 0.9744).
- Deployment verification: ORT maxdiff 1.07e-6 m; OpenVINO FP32/FP16 maxdiff 7.64e-4 m; F1 0.9747 on 400 rows.

## 3. 3D realism
- Existing scene already provides varied architecture, facades, textured roads, vegetation, street furniture, lake boundaries, terrain-aware water, wet surfaces, storm lighting, smooth camera. Quality levels low/medium/high selectable. No checkerboard terrain.

## 4. Bellandur real-data mode
- `--bellandur` builds a 15x15 grid from the OSM snapshot and terrarium elevation tile.
- Heights estimated and normalised to simulator range; building heights estimated from level counts; missing infrastructure labelled as estimated.
- No flood model runs in this mode; HUD reports "Bellandur (no model)".
- Screenshot: results/3d/screenshot_bellandur.png.

## 5. Cinematic demo
- `--demo` runs a 9-step sequence using real predictions: dry, 300, 600, 900 mm, intervention, before/after, replay, street camera. Pause/restart/manual camera supported (P, D keys and HUD buttons).

## 6. Regression tests
- `pytest tests/` -> 56 passed, including `tests/test_3d_client.py` (8 passed).

## 7. Windowed launch and FPS
- Windowed launch (`--show`) verified without crash.
- Offscreen 1600x900: mean FPS >300 (e.g. 409 FPS flooded, 355 FPS demo), p95 frame time <5 ms.

## 8. Screenshots
- results/3d/screenshot_dry.png, screenshot_flooded.png, screenshot_bellandur.png, screenshot_demo.png, screenshot_v1.png.

## 9. Model accuracy reproduction
- `expanded.evaluate --tag final_repro` reproduces unseen F1 0.9673 exactly; no tuning on final test set.

## 10. Limitations
- INT8 not attempted (NNCF absent). NPU absent on this machine. Bellandur heights estimated, not exact replica. GPU.1 is NVIDIA, excluded from Intel claims.

## 11. Files changed
- main_3d.py, city3d/hud.py, city3d/bridge.py, city3d/camera_rig.py, city3d/bellandur.py (new), docs/PROJECT_STATUS.md, docs/FINAL_3D_UPGRADE_REPORT.md.
EOF