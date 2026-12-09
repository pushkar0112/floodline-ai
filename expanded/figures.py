"""Render the training curves and the dataset scaling comparison.

    python -m expanded.figures
"""
from __future__ import annotations

from pathlib import Path

from .plots import FIGURES, plot_scaling, plot_training_curves

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "expanded"


def main() -> None:
    arch_paths = sorted(RESULTS.glob("history_arch20k_*.json"))
    if arch_paths:
        path = plot_training_curves(
            arch_paths, "curves_arch20k.png",
            "Architecture comparison at 20,000 scenarios (validation only)")
        print(f"wrote {path.relative_to(ROOT)}")

    scaling_paths = sorted(RESULTS.glob("history_scaling_*.json"))
    if scaling_paths:
        path = plot_training_curves(
            scaling_paths, "curves_scaling.png",
            "Dataset scaling study (fixed architecture and schedule)")
        print(f"wrote {path.relative_to(ROOT)}")
        summaries = sorted(RESULTS.glob("summary_scaling_*.json"))
        path = plot_scaling(summaries, "scaling.png")
        print(f"wrote {path.relative_to(ROOT)}")

    heatmaps = sorted(FIGURES.glob("heatmap_*.png")) if FIGURES.exists() else []
    print(f"{len(heatmaps)} heatmap figures present in {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
