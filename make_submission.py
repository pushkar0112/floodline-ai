"""Build the submission package.

Creates ``dist/floodline_ai_submission.zip`` containing only source, artefacts,
evidence and documentation. Virtual environments, caches, VCS metadata, temporary
files and superseded exploration scripts are excluded.

Run from the project root:

    .venv\\Scripts\\python make_submission.py

Nothing is committed, pushed or uploaded.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ZIP_PATH = DIST / "floodline_ai_submission.zip"

# Everything required to run the demo plus the evidence and documentation.
INCLUDE_FILES = [
    "main.py", "advisor.py", "scenario_tools.py", "generate_dataset.py",
    "train_flood_cnn.py", "export_flood_model.py", "visualize_predictions.py",
    "audit_surrogate.py", "benchmark_openvino.py", "verify_demo_scenarios.py",
    "make_submission.py", "run_demo.bat", "requirements.txt", "README.md",
    "AGENTS.md", "pytest.ini", ".gitignore", ".gitattributes",
    "station_events.py", "rainfall_pilot.py", "rainfall_phase2.py",
    "bellandur_pilot.py", "pilot_rasters.py", "bellandur_replay.py",
    "compare_terrain.py",
]

INCLUDE_DIRS = [
    "game", "ai", "simulation", "tests", "docs",
    "models", "data", "results", "assets",
]

EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", ".venv", "dist",
                     "venv", "env", ".idea", ".vscode"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log", ".zip", ".tmp"}

# Superseded or duplicated files kept in the working tree for provenance.
EXCLUDE_RELATIVE = {
    "main_backup.py",
    "flood_engine.py",                     # root duplicate of simulation/flood_engine.py
    "simulation/flood_engine_backup.py",
    "test_flood_boundaries.py",
    "test_flood_sensitivity.py",
    "test_interventions.py",               # shadows tests/test_interventions.py
    "test_lake_sink.py",
    "test_live_prediction.py",
    "test_negative_depth.py",
    "test_road_displacement.py",
    "test_timestep_detail.py",
    "test_timestep_sensitivity.py",
    "test_water_conservation.py",
}


def iter_payload():
    for name in INCLUDE_FILES:
        path = ROOT / name
        if path.is_file():
            yield path
        else:
            print(f"  missing (skipped): {name}")
    for folder in INCLUDE_DIRS:
        base = ROOT / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            parts = set(path.relative_to(ROOT).parts)
            if parts & EXCLUDE_DIR_NAMES:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel in EXCLUDE_RELATIVE:
                continue
            yield path


def main() -> None:
    DIST.mkdir(exist_ok=True)
    files = sorted(set(iter_payload()))
    manifest = {
        "package": "FLOODLINE AI — Intel Safe Bengaluru submission",
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": "AI depth is a simulator-trained estimate, not a real-world "
                      "forecast; no observed-flood validation exists.",
        "launch": "run_demo.bat  (or .venv\\Scripts\\python main.py)",
        "tests": ".venv\\Scripts\\python -m pytest tests -q",
        "excluded": sorted(EXCLUDE_RELATIVE),
        "files": [],
    }

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            zf.writestr(rel, data)
            manifest["files"].append({"path": rel, "bytes": len(data),
                                      "sha256": hashlib.sha256(data).hexdigest()})
        zf.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2))

    size = ZIP_PATH.stat().st_size
    print(f"Included {len(files)} files")
    print(f"Package: {ZIP_PATH.relative_to(ROOT)} ({size / 1024:.1f} KiB)")
    print("Excluded: .venv, __pycache__, .pytest_cache, .git, dist, *.pyc, "
          "superseded backups and exploration scripts")
    print("Nothing was committed, pushed or uploaded.")


if __name__ == "__main__":
    main()
