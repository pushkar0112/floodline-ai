"""Phase 12: Tests for OpenVINO model validation workflow, tensor contract, and metrics."""

from pathlib import Path
import sys
import types
import numpy as np

from ai.inference import MODEL_FEATURE_NAMES
from ai.validate_model import (
    compute_classification_metrics,
    compute_regression_metrics,
    format_markdown_report,
    run_validation_workflow,
    verify_input_tensor_contract,
)
from game.game_state import CityState


def test_input_tensor_feature_order_and_normalization() -> None:
    assert MODEL_FEATURE_NAMES == (
        "elevation_norm",
        "drainage_capacity",
        "drain_clogged",
        "has_retention_pond",
        "road_raised",
        "residents_relocated",
        "is_water_channel",
        "is_residential",
        "is_impervious_road",
        "rainfall_norm",
    )
    cs = CityState()
    check = verify_input_tensor_contract(cs, rainfall_mm=150.0)
    assert check["valid"] is True
    assert check["shape"] == (1, 10, 15, 15)
    assert check["dtype"] == "float32"
    # Rainfall channel 9 should be 150 / 300 = 0.5
    rain_stats = check["channel_stats"][9]
    assert rain_stats["name"] == "rainfall_norm"
    assert abs(rain_stats["mean"] - 0.5) < 1e-4


def test_regression_and_classification_metric_calculations() -> None:
    y_true = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32)
    y_pred = np.array([0.1, 0.5, 0.8, 1.5], dtype=np.float32)
    reg = compute_regression_metrics(y_true, y_pred)
    assert reg["samples"] == 4
    assert abs(reg["mae_m"] - 0.075) < 1e-4
    expected_rmse = np.sqrt((0.1**2 + 0.0**2 + 0.2**2 + 0.0**2) / 4.0)
    assert abs(reg["rmse_m"] - expected_rmse) < 1e-4

    cls = compute_classification_metrics(
        ["LOW", "MODERATE", "HIGH", "CRITICAL"],
        ["LOW", "MODERATE", "LOW", "CRITICAL"],
    )
    assert cls["accuracy"] == 0.75
    assert cls["samples"] == 4
    assert cls["per_class"]["LOW"]["recall"] == 1.0
    assert cls["per_class"]["HIGH"]["recall"] == 0.0


def test_validation_workflow_without_model_uses_safe_demo_fallback() -> None:
    report = run_validation_workflow()
    assert report["input_tensor_check"]["valid"] is True
    assert report["model_check"]["model_found"] is False
    assert report["model_check"]["status"] == "PENDING_MODEL"
    assert report["end_to_end_prediction"]["contract_ok"] is True
    assert report["end_to_end_prediction"]["is_demo"] is True
    assert report["evaluation"]["calculated"] is False
    assert "not computed on demo" in report["evaluation"]["reason"].lower()

    md = format_markdown_report(report)
    assert "PENDING_MODEL" in md
    assert "DEMO_PLACEHOLDER" in md


def test_validation_workflow_with_mocked_openvino_and_eval_dataset(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "flood_model.xml"
    model_file.write_text("<net/>", encoding="utf-8")

    pred_depth = np.full((1, 1, 15, 15), 0.60, dtype=np.float32)
    true_depth = np.full((15, 15), 0.50, dtype=np.float32)
    risk_labels = np.full((15, 15), "HIGH")
    eval_file = tmp_path / "eval_data.npz"
    np.savez(eval_file, depth_true=true_depth, risk_labels=risk_labels)

    class _FakePort:
        def __init__(self, name: str, shape: str) -> None:
            self.any_name = name
            self.partial_shape = shape
            self.element_type = "f32"

    class _FakeModel:
        inputs = [_FakePort("city_features", "[1,10,15,15]")]
        outputs = [_FakePort("flood_depth", "[1,1,15,15]")]

    class _FakeCompiled:
        def __call__(self, inputs):
            assert inputs[0].shape == (1, 10, 15, 15)
            return [pred_depth]

    class _FakeCore:
        available_devices = ["CPU"]

        def read_model(self, path: str):
            return _FakeModel()

        def compile_model(self, model, device: str):
            assert device == "CPU"
            return _FakeCompiled()

    fake_ov = types.ModuleType("openvino")
    fake_ov.Core = _FakeCore
    monkeypatch.setitem(sys.modules, "openvino", fake_ov)

    import importlib.util

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "openvino" else orig_find_spec(name, *a, **kw),
    )

    report = run_validation_workflow(model_path=model_file, eval_data_path=eval_file, device="CPU")
    assert report["model_check"]["status"] == "PASSED"
    assert report["model_check"]["inference_mean_ms"] >= 0.0
    assert report["model_check"]["has_nan"] is False
    assert report["end_to_end_prediction"]["is_demo"] is False
    assert report["end_to_end_prediction"]["source"] == "OPENVINO_MODEL"
    assert report["evaluation"]["calculated"] is True
    assert abs(report["evaluation"]["regression"]["mae_m"] - 0.10) < 1e-4
    assert report["evaluation"]["classification"]["accuracy"] == 1.0
