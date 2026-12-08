# FLOODLINE AI | Intel Safe Bengaluru

Manage a fictional 15-by-15 city under a simulated three-hour storm. The game runs a trained CNN through Intel OpenVINO on CPU. A separate Bellandur experiment explores how actual terrain and historical rainfall affect water storage.

## Launch on the project PC

From the repository root in PowerShell, use the existing Windows environment.

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python -m pytest tests -q
```

The game requires the existing models/flood_cnn.xml and .bin pair. The dataset and model hashes or paths in the project handover identify the original artifacts. For an additional Windows environment, use Python 3.11 and the CPU build of PyTorch, then install requirements.txt. The original environment remains the verified demo environment.

## Three-minute demo

1. Change the rainfall with the slider. Press F for the depth overlay, D for details and B for the original-city comparison. The displayed inference time is measured on the running PC.
2. Select an intervention with 1 through 4 and click an eligible tile. Compare the city before and after at identical rainfall. A relocation changes exposure even when flood depth stays the same.
3. Press A on the map for a budget-aware recommendation. The search takes a moment. The notification gives suggested tiles and the JSON report in results/scenario_reports contains costs, local depth increases, the no-action baseline and both search strategies. Purchases remain under player control.
4. Press T to cycle between disjoint-window ERA5 development peaks. The title gives the source and UTC end time. Arrow keys or the slider return to a game scenario.
5. Press G for the Bellandur terrain and mapped infrastructure preview. Press G or Escape to return. Geographic routing results are available in results/bellandur_v1/storage.png.

## Reproduction and evidence

```powershell
.venv\Scripts\python station_events.py
.venv\Scripts\python rainfall_phase2.py
.venv\Scripts\python bellandur_pilot.py
.venv\Scripts\python pilot_rasters.py
.venv\Scripts\python bellandur_replay.py
.venv\Scripts\python compare_terrain.py
.venv\Scripts\python audit_surrogate.py
```

The first acquisitions need network access. Cached raw inputs have source manifests. The optional WorldPop request can report an unsupported range request. Original training, export and generation scripts write V1 files and are unnecessary for this demo.

[Engineering report, model card, data credits and submission checklist](docs/FINAL_ENGINEERING_REPORT.md) · [Rainfall analysis](docs/RAINFALL_PHASE2.md) · [Session handover](docs/PROJECT_STATUS.md)
