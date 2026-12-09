"""Assemble markdown tables straight from the experiment artefacts.

Every number in docs/EXPANDED_MODEL_REPORT.md is copied from the JSON files this
script prints, so the report cannot drift from the recorded measurements.

    python -m expanded.report
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "expanded"


def fmt(value, digits: int = 4) -> str:
    """Format a metric, rendering undefined scores as n/a."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def dataset_table() -> str:
    manifest = load("manifest.json")
    if not manifest:
        return "_manifest missing_"
    summary = manifest["plan_summary"]
    lines = [
        "| Property | Value |",
        "|---|---|",
        f"| Rows generated | {manifest['completed_rows']:,} |",
        f"| Shards | {manifest['shards_completed']} (size {manifest['shard_size']}) |",
        f"| Input shape | {manifest['input_shape']} ({len(manifest['channels'])} channels) |",
        f"| Label shape / dtype | {manifest['target_shape']} {manifest['dtype']} |",
        f"| On-disk size | {manifest['total_bytes'] / 2**20:.1f} MiB |",
        f"| Terrain families | {len(summary['terrain_families'])} |",
        f"| City families | {len(summary['city_families'])} |",
        f"| Mean interventions / scenario | {summary['mean_interventions']:.2f} |",
        f"| Scenarios with wet initial state | {summary['wet_initial_fraction'] * 100:.1f}% |",
        "| Label source | V1 simulator, unmodified |",
    ]
    splits = summary["split_counts"]
    lines += ["", "| Partition | Rows | Share |", "|---|---:|---:|"]
    for key, value in splits.items():
        lines.append(f"| {key} | {value:,} | {value / summary['rows'] * 100:.1f}% |")
    lines += ["", "| Sub-population | Rows |", "|---|---:|"]
    for key, value in summary["subpopulation_counts"].items():
        lines.append(f"| {key} | {value:,} |")
    lines += ["", "| Rainfall band | Rows |", "|---|---:|"]
    for key, value in summary["rainfall_bands"].items():
        lines.append(f"| {key} | {value:,} |")
    lines += ["", "| Rainfall source | Rows |", "|---|---:|"]
    for key, value in summary["rainfall_sources"].items():
        lines.append(f"| {key} | {value:,} |")
    return "\n".join(lines)


def generation_table() -> str:
    data = load("generation_benchmark.json")
    verification = load("dataset_verification.json")
    if not data:
        return "_benchmark missing_"
    lines = ["| Workers | Rows/s | 20k | 50k | 100k |", "|---:|---:|---:|---:|---:|"]
    for entry in data["configurations"]:
        lines.append(f"| {entry['workers']} | {entry['rows_per_second']:.1f} | "
                     f"{entry['estimated_minutes_20k']:.1f} min | "
                     f"{entry['estimated_minutes_50k']:.1f} min | "
                     f"{entry['estimated_minutes_100k']:.1f} min |")
    lines += ["", f"Bytes per row: {data['bytes_per_row']:,} "
                  f"({data['bytes_per_row'] / 1024:.1f} KiB); "
                  f"100k rows = {data['storage_mib_100k']:.0f} MiB."]
    if verification:
        lines += ["", "| Verification check | Result |", "|---|---|",
                  f"| Rows checked | {verification['rows']:,} |",
                  f"| Shards checked | {verification['shards']} |",
                  f"| Problems | {len(verification['problems'])} |",
                  f"| Duplicate scenarios | {verification['duplicate_rows']} |",
                  f"| Water-body mask violations | {verification['water_body_violations']} |",
                  f"| Negative values | {verification['negative_values']} |",
                  f"| Non-finite values | {verification['non_finite_values']} |",
                  f"| Verdict | {'PASS' if verification['ok'] else 'FAIL'} |"]
    return "\n".join(lines)


def training_table() -> str:
    data = load("training_benchmark.json")
    if not data:
        return "_benchmark missing_"
    lines = ["| Architecture | Params | Batch | Threads | Samples/s | 70k epoch |",
             "|---|---:|---:|---:|---:|---:|"]
    for entry in data["configurations"]:
        lines.append(f"| {entry['arch']} | {entry['parameters']:,} | "
                     f"{entry['batch_size']} | {entry['threads']} | "
                     f"{entry['samples_per_second']:.0f} | "
                     f"{entry['seconds_per_epoch_70k']:.1f} s |")
    lines += ["", f"Loader-only throughput: "
                  f"{data['dataloader_samples_per_second']}"]
    return "\n".join(lines)


def architecture_table() -> str:
    lines = ["| Architecture | Params | Val MAE (mm) | Val F1 | Epochs | Duration |",
             "|---|---:|---:|---:|---:|---:|"]
    rows = []
    for path in sorted(RESULTS.glob("summary_arch20k_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        history = json.loads((RESULTS / f"history_{data['tag']}.json").read_text(
            encoding="utf-8"))
        at_best = [record for record in history["records"]
                   if record["epoch"] == data["best_epoch"]]
        f1 = at_best[0]["val_f1"] if at_best else float("nan")
        rows.append((data["best_val_mae_mm"], data["arch"], data["parameters"], f1,
                     data["epochs_run"], data["duration_minutes"]))
    for mae, arch, parameters, f1, epochs, minutes in sorted(rows):
        lines.append(f"| {arch} | {parameters:,} | {mae:.3f} | {f1:.4f} | "
                     f"{epochs} | {minutes:.2f} min |")
    return "\n".join(lines)


def scaling_table() -> str:
    lines = ["| Training scenarios | Train rows | Val MAE (mm) | Val F1 | Minutes | Samples/s |",
             "|---:|---:|---:|---:|---:|---:|"]
    points = []
    for path in sorted(RESULTS.glob("summary_scaling_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        history = json.loads((RESULTS / f"history_{data['tag']}.json").read_text(
            encoding="utf-8"))
        # Best validation MAE within the first 25 epochs, so every point of the
        # curve uses the same budget. The 100k run is allowed to train longer.
        budget = [record for record in history["records"] if record["epoch"] < 25]
        best = min(budget, key=lambda record: record["val_mae_mm"])
        points.append((data["train_rows"], best["val_mae_mm"], best["val_f1"],
                       data["duration_minutes"], data["mean_samples_per_second"]))
    for train_rows, mae, f1, minutes, rate in sorted(points):
        lines.append(f"| {train_rows * 10 // 7:,} | {train_rows:,} | {mae:.3f} | "
                     f"{f1:.4f} | {minutes:.2f} | {rate:.0f} |")
    return "\n".join(lines)


def evaluation_table(tag: str = "final") -> str:
    data = load(f"evaluation_{tag}.json")
    if not data:
        return "_evaluation missing_"
    lines = ["| Subset | Rows | MAE (mm) | RMSE (mm) | F1 | Precision | Recall | IoU | Max err (m) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metrics in data["subsets"].items():
        lines.append(f"| {name} | {metrics['rows']:,} | {metrics['mae_mm']:.3f} | "
                     f"{metrics['rmse_mm']:.3f} | {fmt(metrics['f1'])} | "
                     f"{fmt(metrics['precision'])} | {fmt(metrics['recall'])} | "
                     f"{fmt(metrics['iou'])} | {metrics['max_error_m']:.3f} |")
    lines += ["", "| Baseline | Subset | MAE (mm) | F1 |", "|---|---|---:|---:|"]
    for name, per_subset in data["baselines"].items():
        for subset, metrics in per_subset.items():
            lines.append(f"| {name} | {subset} | {metrics['mae_mm']:.3f} | "
                         f"{fmt(metrics['f1'])} |")
    lines += ["", "| Model / data | MAE (mm) | RMSE (mm) | F1 | IoU |",
              "|---|---:|---:|---:|---:|"]
    for key, metrics in data["v1_compatibility"].items():
        if not isinstance(metrics, dict):
            continue
        lines.append(f"| {key} | {metrics['mae_mm']:.3f} | {metrics['rmse_mm']:.3f} | "
                     f"{fmt(metrics['f1'])} | {fmt(metrics['iou'])} |")
    latency = data["latency"]
    lines += ["", f"Latency (batch 1, {latency['threads']} threads): "
                  f"median {latency['single_sample_median_ms']:.3f} ms, "
                  f"p95 {latency['single_sample_p95_ms']:.3f} ms; "
                  f"batch 32: {latency['batch32_ms']:.2f} ms "
                  f"({latency['batch32_samples_per_second']:.0f} cities/s)."]
    return "\n".join(lines)


def main() -> None:
    sections = {
        "dataset": dataset_table(),
        "generation": generation_table(),
        "training": training_table(),
        "architecture": architecture_table(),
        "scaling": scaling_table(),
        "evaluation": evaluation_table(),
    }
    for name, body in sections.items():
        print(f"\n## {name}\n\n{body}\n")
    (RESULTS / "tables.md").write_text(
        "\n".join(f"## {name}\n\n{body}\n" for name, body in sections.items()),
        encoding="utf-8")


if __name__ == "__main__":
    main()
