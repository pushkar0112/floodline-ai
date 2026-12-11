"""ONNX export and PyTorch-vs-ONNX verification for FLOODLINE AI ResidualFloodCNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import numpy as np
import onnx
import onnxruntime as ort
import torch

from ai.inference import (
    MODEL_FEATURE_CHANNELS,
    _coerce_spatial_grid,
    _summarize_grids_to_contract,
    build_model_input_tensor,
    validate_prediction_output,
)
from ai.training.model import ResidualFloodCNN
from game.game_state import CityState


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Load best PyTorch checkpoint and export to ONNX in eval mode on CPU."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = ResidualFloodCNN(
        in_channels=int(cfg.get("in_channels", MODEL_FEATURE_CHANNELS)),
        hidden_channels=int(cfg.get("hidden_channels", 32)),
        num_residual_blocks=int(cfg.get("num_residual_blocks", 3)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    out_file = Path(onnx_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.zeros((1, MODEL_FEATURE_CHANNELS, 15, 15), dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["city_features"],
        "output_names": ["flood_depth_m"],
        "dynamic_axes": {
            "city_features": {0: "batch_size"},
            "flood_depth_m": {0: "batch_size"},
        },
    }
    # PyTorch >= 2.6 defaults to dynamo=True; force stable TorchScript ONNX export if supported
    try:
        torch.onnx.export(model, dummy_input, str(out_file), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_file), **export_kwargs)

    return out_file


def verify_onnx_export(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    sample_inputs: Optional[np.ndarray] = None,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify ONNX graph validity, I/O shapes & dtypes, nonnegativity, PyTorch parity, and game contract."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = ResidualFloodCNN(
        in_channels=int(cfg.get("in_channels", MODEL_FEATURE_CHANNELS)),
        hidden_channels=int(cfg.get("hidden_channels", 32)),
        num_residual_blocks=int(cfg.get("num_residual_blocks", 3)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_file = Path(onnx_path)
    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    in_meta = session.get_inputs()[0]
    out_meta = session.get_outputs()[0]

    cs = CityState()
    contract_input = build_model_input_tensor(cs, rainfall_mm=cs.rainfall_mm)
    test_batch = (
        sample_inputs.astype(np.float32)
        if sample_inputs is not None
        else contract_input
    )

    with torch.no_grad():
        torch_out = model(torch.from_numpy(test_batch)).numpy()

    ort_out = session.run([out_meta.name], {in_meta.name: test_batch})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(torch_out - ort_out)))
    min_depth = float(np.min(ort_out))
    is_finite = bool(np.all(np.isfinite(ort_out)))

    # Verify compatibility with game's 10-channel inference contract on CityState
    single_ort = session.run([out_meta.name], {in_meta.name: contract_input})[0]
    depth_grid = _coerce_spatial_grid(single_ort, cs.grid_size, "depth_grid_m")
    risk_grid = np.clip(depth_grid / 1.25, 0.0, 1.0).astype(np.float32)
    contract_result = _summarize_grids_to_contract(
        data=cs.to_dict(),
        rainfall_mm=cs.rainfall_mm,
        depth_grid=depth_grid,
        risk_grid=risk_grid,
        source="ONNX_VERIFIED",
        is_demo=False,
        model_name=f"ResidualFloodCNN ({onnx_file.name})",
    )
    contract_ok, contract_reason = validate_prediction_output(contract_result, grid_size=cs.grid_size)

    passed = (
        in_meta.type == "tensor(float)"
        and out_meta.type == "tensor(float)"
        and list(in_meta.shape[1:]) == [MODEL_FEATURE_CHANNELS, 15, 15]
        and list(out_meta.shape[1:]) == [1, 15, 15]
        and ort_out.dtype == np.float32
        and is_finite
        and min_depth >= 0.0
        and max_abs_diff <= atol
        and contract_ok
    )

    return {
        "passed": passed,
        "onnx_path": str(onnx_file),
        "input_name": in_meta.name,
        "input_shape": list(in_meta.shape),
        "input_dtype": in_meta.type,
        "output_name": out_meta.name,
        "output_shape": list(out_meta.shape),
        "output_dtype": out_meta.type,
        "runtime_output_dtype": str(ort_out.dtype),
        "min_predicted_depth_m": round(min_depth, 6),
        "is_finite": is_finite,
        "max_abs_diff_vs_pytorch": max_abs_diff,
        "mean_abs_diff_vs_pytorch": mean_abs_diff,
        "inference_contract_ok": contract_ok,
        "inference_contract_reason": contract_reason,
    }
