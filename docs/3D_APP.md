# FLOODLINE AI 3D command centre

`main_3d.py` is a Panda3D client for the existing simulation and the trained
OpenVINO model.  The Pygame client (`main.py`) is unchanged and still runs.

## Launch

```bash
cd D:/Hackathon/Intel/intel-safe-bengaluru
./.venv/Scripts/python.exe main_3d.py
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--rain 470` | starting rainfall in mm per 3-hour storm |
| `--advise` | run the budget-aware advisor at start-up |
| `--screenshot PATH --frames N` | render N frames, save a PNG and a run log |
| `--show` | keep a visible window in screenshot mode (otherwise offscreen) |

## Controls

* Left drag (empty tool) or right drag: orbit.
* Mouse wheel: zoom.  Middle drag: pan.  `H`: reset camera.
* Left click: select a tile.  With a tool active, left click applies it.
* `1`-`4`: pick an intervention.  `Esc`: clear tool, then quit.
* `F`: flood layer.  `Space`: replay the numerical simulator frames.
* `C`: compare original and modified city.  `A`: AI advise.  `R`: reset.
* `[` and `]`: rainfall -50 / +50 mm.

## What is real

* Depth grids come from `ai.FloodPredictor` (OpenVINO IR, CPU, 4 threads).
  The 3D water mesh is a direct render of that 15 x 15 grid, interpolated
  between tile centres.
* "Replay storm frames" animates the frames of `simulation.flood_engine`
  (36 timesteps of a 3-hour event), not a decorative animation.
* Interventions use `game.Tile.apply_intervention`, the same rule the 2D
  game uses, with the same costs and placement checks.
* Advice comes from `advisor.recommend` (OpenVINO shortlist + simulator
  verification).

## Not real

Depths are simulator-trained estimates for a synthetic Bengaluru-like city.
They are not a real-world flood forecast.

## Evidence

* Screenshot: `results/3d/screenshot_3d.png` (1600 x 900, OpenVINO, 470 mm).
* Window screenshot: `results/3d/window.png`.
* Run logs: `results/3d/run_*.json` (FPS, frame time, GPU, model latency).

Measured on this machine (Intel Core i7-13650HX, Intel RaptorLake-S iGPU,
OpenGL 4.6):

| Run | Resolution | Mean FPS | p95 frame time |
|---|---|---|---|
| Visible window, vsync | 1600 x 900 | 59.3 | 26.3 ms |
| Offscreen render | 1600 x 900 | 172 - 235 | 15 - 16 ms |

OpenVINO inference in the same runs: 0.25 - 0.65 ms per prediction.

## Layout

```
main_3d.py            application, camera input, water animation, capture
city3d/city_scene.py  roads, footpaths, buildings, parks, trees, drains, shadows
city3d/mesh.py        merged mesh builder and procedural materials
city3d/water.py       flood mesh, lakes, rain, storm lighting, GLSL water shader
city3d/hud.py         dark command-centre panels and widgets
city3d/bridge.py      scenario state on top of CityMap / FloodPredictor / advisor
city3d/camera_rig.py  orbit camera
city3d/geo.py         tile-to-world mapping and the terrain height field
```

Tests: `./.venv/Scripts/python.exe -m pytest tests/test_3d_client.py -q`
(offscreen; checks scene build, model-driven water, camera orbit, HUD buttons,
interventions, advisor and screenshot capture).
