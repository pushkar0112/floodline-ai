"""End-to-end CNN training, evaluation, ONNX export, and reporting CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.training.dataset import DatasetValidationError, load_and_validate_dataset
from ai.training.export_onnx import export_checkpoint_to_onnx, verify_onnx_export
from ai.training.model import ResidualFloodCNN, count_parameters
from ai.training.train import TrainingConfig, get_training_device, train_flood_cnn


def format_training_report(
    status: str,
    config: TrainingConfig,
    train_result: Optional[dict[str, Any]] = None,
    onnx_result: Optional[dict[str, Any]] = None,
    blocked_reason: Optional[str] = None,
) -> str:
    """Format an honest Markdown CNN training and ONNX verification report."""
    model = ResidualFloodCNN(
        in_channels=10,
        hidden_channels=config.hidden_channels,
        num_residual_blocks=config.num_residual_blocks,
    )
    param_counts = count_parameters(model)
    device = str(get_training_device())

    lines = [
        "# FLOODLINE AI — CNN Training & ONNX Export Report",
        "",
        f"**Pipeline Status:** `{status}`",
        f"**Selected Training Device:** `{device}`",
        "",
        "## 1. Model Architecture",
        f"- **Class:** `ResidualFloodCNN` (`in_channels=10`, `hidden_channels={config.hidden_channels}`, `num_residual_blocks={config.num_residual_blocks}`)",
        "- **Spatial Dimensions:** Preserved `15×15` (initial `3×3` conv, residual `3×3` blocks, final `3×3` conv + ReLU; zero pooling/downsampling)",
        f"- **Parameter Count:** `{param_counts['total']:,}` total (`{param_counts['trainable']:,}` trainable)",
        "",
        "## 2. Training Configuration",
        f"- Optimizer: `AdamW` (`lr={config.learning_rate}`, `weight_decay={config.weight_decay}`)",
        f"- Loss: `HuberLoss` • Batch size: `{config.batch_size}` • Max epochs: `{config.max_epochs}` • Early stopping patience: `{config.early_stopping_patience}` • Seed: `{config.seed}`",
        "",
    ]

    if status != "COMPLETED" or train_result is None:
        lines.extend(
            [
                "## 3. Dataset & Training Execution",
                f"- **Training Halted Before Start:** {blocked_reason or 'No validated simulator dataset provided.'}",
                "- No training curves, simulator-agreement metrics, or ONNX export metrics were generated or fabricated.",
                "",
                "## 4. Remaining Limitations",
                "- Waiting for validated teammate hydrodynamic simulator dataset (`1,000–5,000` paired `(N, 10, 15, 15)` / `(N, 15, 15)` NPZ + JSON metadata).",
                "- OpenVINO IR conversion and Intel Windows CPU verification remain pending until a real model checkpoint is trained and exported.",
            ]
        )
        return "\n".join(lines) + "\n"

    sc = train_result["split_counts"]
    ov = train_result["overfitting_assessment"]
    cnn_m = train_result["cnn_test_metrics"]
    base_m = train_result["baseline_test_metrics"]

    lines.extend(
        [
            "## 3. Dataset & Split Summary",
            f"- **Dataset Version:** `{train_result['dataset_version']}` • **Simulator Version:** `{train_result['simulator_version']}`",
            f"- **Total Paired Scenarios:** `{train_result['total_samples']:,}` across `{train_result['unique_groups']}` independent city/seed groups",
            f"- **Grouped Split (70 / 15 / 15):** Train `{sc['train']}` • Validation `{sc['val']}` • Test `{sc['test']}`",
            "",
            "## 4. Training & Validation Curves",
            f"- **Epochs Executed:** `{train_result['epochs_ran']}` (Best Epoch: `{train_result['best_epoch']}`, Best Val Huber Loss: `{train_result['best_val_loss']}`)",
            f"- **Train Losses:** `{train_result['train_losses']}`",
            f"- **Validation Losses:** `{train_result['val_losses']}`",
            f"- **Overfitting Assessment:** `{ov['status']}` (`val - train = {ov['val_minus_train_loss']}` at best epoch)",
            "",
            "## 5. Simulator-Agreement Evaluation (Test Split)",
            f"> *{cnn_m['disclaimer']}*",
            "",
            "| Metric | ResidualFloodCNN | Simple Spatial+Rain Baseline |",
            "|---|---:|---:|",
            f"| Overall MAE (m) | {cnn_m['mae_m']} | {base_m['mae_m']} |",
            f"| Overall RMSE (m) | {cnn_m['rmse_m']} | {base_m['rmse_m']} |",
            f"| Flooded-Cell MAE (>=0.45m) | {cnn_m['flooded_cell_mae_m']} | {base_m['flooded_cell_mae_m']} |",
            f"| Dry-Cell MAE (<0.12m) | {cnn_m['dry_cell_mae_m']} | {base_m['dry_cell_mae_m']} |",
            f"| Dry-Cell Max Error (m) | {cnn_m['dry_cell_max_error_m']} | {base_m['dry_cell_max_error_m']} |",
            "",
            "### Error by Rainfall Range",
        ]
    )
    for rng_lbl, vals in cnn_m["by_rainfall_range"].items():
        lines.append(f"- `{rng_lbl}` (`n={vals['samples']}`): MAE `{vals['mae_m']} m`, RMSE `{vals['rmse_m']} m`")

    lines.append("")
    lines.append("### Error by District")
    for did, vals in cnn_m["by_district"].items():
        lines.append(f"- `{did}` (`cells={vals['cells']}`): MAE `{vals['mae_m']} m`, RMSE `{vals['rmse_m']} m`")

    lines.append("")
    lines.append("### Error by Intervention Type")
    for itype, vals in cnn_m["by_intervention_type"].items():
        lines.append(f"- `{itype}` (`n={vals['samples']}`): MAE `{vals['mae_m']} m`, RMSE `{vals['rmse_m']} m`")

    if onnx_result is not None:
        lines.extend(
            [
                "",
                "## 6. ONNX Export & Verification",
                f"- **Passed:** `{onnx_result['passed']}` (`{onnx_result['onnx_path']}`)",
                f"- **Input:** `{onnx_result['input_name']}` shape `{onnx_result['input_shape']}` dtype `{onnx_result['input_dtype']}`",
                f"- **Output:** `{onnx_result['output_name']}` shape `{onnx_result['output_shape']}` dtype `{onnx_result['output_dtype']}`",
                f"- **Nonnegative Min Depth:** `{onnx_result['min_predicted_depth_m']} m` (`is_finite={onnx_result['is_finite']}`)",
                f"- **PyTorch vs ONNX Agreement:** Max abs diff `{onnx_result['max_abs_diff_vs_pytorch']:.2e}`, Mean abs diff `{onnx_result['mean_abs_diff_vs_pytorch']:.2e}`",
                f"- **Game 10-Channel Contract Compatible:** `{onnx_result['inference_contract_ok']}` ({onnx_result['inference_contract_reason']})",
            ]
        )

    lines.extend(
        [
            "",
            "## 7. Remaining Limitations",
            "- Reported metrics reflect **simulator-agreement** on the supplied dataset, not real-world urban hydrology.",
            "- Intel Windows OpenVINO IR compilation and CPU latency verification must be executed on the target Intel Windows device.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_pipeline(
    dataset_path: str | Path,
    metadata_path: Optional[str | Path] = None,
    checkpoint_path: str | Path = "ai/models/best_flood_cnn.pt",
    onnx_path: str | Path = "ai/models/flood_model.onnx",
    report_path: str | Path = "docs/CNN_TRAINING_REPORT.md",
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Validate dataset first; only train & export when dataset validation succeeds."""
    try:
        load_and_validate_dataset(
            dataset_path,
            metadata_path=metadata_path,
            min_samples=config.min_dataset_samples,
        )
    except DatasetValidationError as exc:
        report_md = format_training_report(
            status="PENDING_VALIDATED_DATASET",
            config=config,
            blocked_reason=str(exc),
        )
        out_rep = Path(report_path)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_rep.write_text(report_md, encoding="utf-8")
        return {"status": "PENDING_VALIDATED_DATASET", "reason": str(exc), "report_path": str(out_rep)}

    train_res = train_flood_cnn(
        npz_path=dataset_path,
        checkpoint_path=checkpoint_path,
        metadata_path=metadata_path,
        config=config,
    )
    exported_onnx = export_checkpoint_to_onnx(checkpoint_path, onnx_path)
    onnx_res = verify_onnx_export(checkpoint_path, exported_onnx)

    report_md = format_training_report(
        status="COMPLETED",
        config=config,
        train_result=train_res,
        onnx_result=onnx_res,
    )
    out_rep = Path(report_path)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(report_md, encoding="utf-8")
    return {
        "status": "COMPLETED",
        "train_result": train_res,
        "onnx_result": onnx_res,
        "report_path": str(out_rep),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FLOODLINE AI Residual CNN training & ONNX export pipeline.")
    parser.add_argument("--dataset", default="data/flood_dataset.npz", help="Path to paired NPZ dataset.")
    parser.add_argument("--metadata", default=None, help="Optional JSON metadata path.")
    parser.add_argument("--checkpoint", default="ai/models/best_flood_cnn.pt", help="Checkpoint output path.")
    parser.add_argument("--onnx-out", default="ai/models/flood_model.onnx", help="ONNX output path.")
    parser.add_argument("--report-out", default="docs/CNN_TRAINING_REPORT.md", help="Markdown report path.")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--residual-blocks", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args(argv)

    cfg = TrainingConfig(
        hidden_channels=args.hidden_channels,
        num_residual_blocks=args.residual_blocks,
        max_epochs=args.max_epochs,
    )
    result = run_pipeline(
        dataset_path=args.dataset,
        metadata_path=args.metadata,
        checkpoint_path=args.checkpoint,
        onnx_path=args.onnx_out,
        report_path=args.report_out,
        config=cfg,
    )
    print(f"Pipeline status: {result['status']}")
    if result["status"] != "COMPLETED":
        print(f"Training blocked: {result['reason']}")
    print(f"Report written to: {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
