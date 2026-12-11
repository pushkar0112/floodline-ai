"""Unit and smoke tests for the FLOODLINE AI Residual CNN training & ONNX export pipeline."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from ai.inference import MODEL_FEATURE_NAMES
from ai.training.dataset import (
    DatasetValidationError,
    load_and_validate_dataset,
    split_dataset_by_group,
)
from ai.training.export_onnx import export_checkpoint_to_onnx, verify_onnx_export
from ai.training.model import ResidualFloodCNN, count_parameters
from ai.training.run_pipeline import run_pipeline
from ai.training.train import TrainingConfig, train_flood_cnn


def _write_synthetic_training_dataset(
    tmp_path: Path,
    n_groups: int = 10,
    rainfalls_per_group: int = 3,
) -> tuple[Path, Path]:
    """Create a small SYNTHETIC NPZ + JSON dataset in tmp_path for pipeline testing."""
    rng = np.random.default_rng(42)
    inputs_list = []
    targets_list = []
    groups_list = []

    rain_levels = np.linspace(80.0, 220.0, rainfalls_per_group)
    for g_idx in range(n_groups):
        base_elev = rng.uniform(0.15, 0.75, size=(15, 15)).astype(np.float32)
        base_drain = rng.uniform(0.25, 0.90, size=(15, 15)).astype(np.float32)
        for r_mm in rain_levels:
            x = np.zeros((10, 15, 15), dtype=np.float32)
            x[0] = base_elev
            x[1] = base_drain
            x[2] = (g_idx % 2 == 0) * 1.0
            x[3] = 1.0 if (g_idx % 3 == 0) else 0.0
            x[4] = 1.0 if (g_idx % 4 == 0) else 0.0
            x[5] = 1.0 if (g_idx % 5 == 0) else 0.0
            x[6, :, 7] = 1.0
            x[7, 1:4, 1:4] = 1.0
            x[8, 3, :] = 1.0
            x[9] = float(r_mm / 300.0)

            y = np.maximum(0.0, (0.8 - base_elev) * (r_mm / 180.0) - 0.25 * base_drain).astype(np.float32)
            inputs_list.append(x)
            targets_list.append(y)
            groups_list.append(f"city_seed_{g_idx:03d}")

    npz_path = tmp_path / "synthetic_dataset.npz"
    meta_path = tmp_path / "synthetic_dataset.json"
    np.savez(
        npz_path,
        inputs=np.stack(inputs_list, axis=0).astype(np.float32),
        targets=np.stack(targets_list, axis=0).astype(np.float32),
        group_ids=np.array(groups_list),
    )
    meta_path.write_text(
        json.dumps(
            {
                "dataset_version": "synthetic-test-v1",
                "simulator_version": "synthetic-test-sim-v0",
                "sample_count": len(inputs_list),
                "feature_names": list(MODEL_FEATURE_NAMES),
            }
        ),
        encoding="utf-8",
    )
    return npz_path, meta_path


def test_dataset_validation_and_leak_free_grouped_splitting(tmp_path: Path) -> None:
    npz_path, meta_path = _write_synthetic_training_dataset(tmp_path, n_groups=10, rainfalls_per_group=3)
    inputs, targets, group_ids, meta = load_and_validate_dataset(npz_path, meta_path, min_samples=10)
    assert inputs.shape == (30, 10, 15, 15)
    assert targets.shape == (30, 15, 15)

    split = split_dataset_by_group(inputs, targets, group_ids, meta, seed=42)
    assert split.total_samples == 30
    assert split.unique_group_count == 10
    # Zero group leakage across splits
    assert set(split.train_groups.tolist()).isdisjoint(set(split.val_groups.tolist()))
    assert set(split.train_groups.tolist()).isdisjoint(set(split.test_groups.tolist()))
    assert set(split.val_groups.tolist()).isdisjoint(set(split.test_groups.tolist()))
    assert (
        len(split.train_inputs) + len(split.val_inputs) + len(split.test_inputs) == 30
    )

    # Reject missing dataset and negative target depth
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(tmp_path / "missing.npz")

    bad_npz = tmp_path / "bad_targets.npz"
    bad_meta = tmp_path / "bad_targets.json"
    bad_targets = targets.copy()
    bad_targets[0, 0, 0] = -0.2
    np.savez(bad_npz, inputs=inputs, targets=bad_targets, group_ids=group_ids)
    bad_meta.write_text(meta_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="negative"):
        load_and_validate_dataset(bad_npz, bad_meta, min_samples=10)


def test_residual_cnn_architecture_and_nonnegative_outputs() -> None:
    model_default = ResidualFloodCNN(in_channels=10, hidden_channels=32, num_residual_blocks=3)
    params_default = count_parameters(model_default)
    assert params_default["total"] > 0
    assert params_default["total"] == params_default["trainable"]

    model_small = ResidualFloodCNN(in_channels=10, hidden_channels=16, num_residual_blocks=2)
    assert count_parameters(model_small)["total"] < params_default["total"]

    x = torch.randn(4, 10, 15, 15, dtype=torch.float32)
    model_default.eval()
    with torch.no_grad():
        out = model_default(x)
    assert out.shape == (4, 1, 15, 15)
    assert out.dtype == torch.float32
    assert float(out.min()) >= 0.0


def test_pipeline_blocks_training_without_validated_dataset(tmp_path: Path) -> None:
    rep = tmp_path / "CNN_TRAINING_REPORT.md"
    ckpt = tmp_path / "should_not_exist.pt"
    onnx_out = tmp_path / "should_not_exist.onnx"
    res = run_pipeline(
        dataset_path=tmp_path / "nonexistent.npz",
        checkpoint_path=ckpt,
        onnx_path=onnx_out,
        report_path=rep,
    )
    assert res["status"] == "PENDING_VALIDATED_DATASET"
    assert not ckpt.exists()
    assert not onnx_out.exists()
    assert "PENDING_VALIDATED_DATASET" in rep.read_text(encoding="utf-8")


def test_training_evaluation_and_onnx_export_verification(tmp_path: Path) -> None:
    npz_path, meta_path = _write_synthetic_training_dataset(tmp_path, n_groups=10, rainfalls_per_group=3)
    ckpt_path = tmp_path / "best.pt"
    onnx_path = tmp_path / "flood_model.onnx"
    rep_path = tmp_path / "CNN_TRAINING_REPORT.md"

    cfg = TrainingConfig(
        hidden_channels=16,
        num_residual_blocks=2,
        batch_size=8,
        max_epochs=3,
        early_stopping_patience=2,
        min_dataset_samples=20,
    )
    out = run_pipeline(
        dataset_path=npz_path,
        metadata_path=meta_path,
        checkpoint_path=ckpt_path,
        onnx_path=onnx_path,
        report_path=rep_path,
        config=cfg,
    )
    assert out["status"] == "COMPLETED"
    assert ckpt_path.exists()
    assert onnx_path.exists()

    tr = out["train_result"]
    assert tr["cnn_test_metrics"]["metric_scope"] == "SIMULATOR_AGREEMENT_ONLY"
    assert "by_rainfall_range" in tr["cnn_test_metrics"]
    assert set(tr["cnn_test_metrics"]["by_district"].keys()) == {"NORTH", "CENTRAL", "SOUTH"}
    assert "by_intervention_type" in tr["cnn_test_metrics"]
    assert tr["baseline_test_metrics"]["mae_m"] is not None

    ox = out["onnx_result"]
    assert ox["passed"] is True
    assert ox["min_predicted_depth_m"] >= 0.0
    assert ox["max_abs_diff_vs_pytorch"] <= 1e-4
    assert ox["inference_contract_ok"] is True
