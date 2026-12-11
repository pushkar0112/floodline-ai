"""OpenVINO Model Validation & Evaluation Workflow for FLOODLINE AI.

Verifies:
1. 10-channel input tensor construction, dtypes, and [0, 1] normalization.
2. Presence of a teammate-trained OpenVINO IR (.xml) or ONNX (.onnx) model.
3. Intel OpenVINO runtime loading, CPU device availability, input/output shapes.
4. Sample inference numerical validity (NaN, Inf, negative depth, range) & latency.
5. Ground-truth evaluation metrics (MAE, RMSE, and risk classification metrics)
   ONLY when a real model and ground-truth evaluation dataset are provided.
6. Safe fallback to DEMO_PLACEHOLDER when a model or OpenVINO runtime is absent.

Usage:
    python -m ai.validate_model
    python -m ai.validate_model --model-path ai/models/flood_model.xml --eval-data data/eval.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Optional
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.inference import (
    MODEL_FEATURE_CHANNELS,
    MODEL_FEATURE_NAMES,
    build_model_input_tensor,
    classify_risk_level,
    predict_flood_depth,
    resolve_model_path,
    validate_prediction_output,
)
from game.game_state import CityState


RISK_CLASSES = ("LOW", "MODERATE", "HIGH", "CRITICAL")


def verify_input_tensor_contract(city_state: CityState, rainfall_mm: float = 145.0) -> dict[str, Any]:
    """Validate the (1, 10, 15, 15) float32 input tensor against the documented contract."""
    tensor = build_model_input_tensor(city_state, rainfall_mm)
    expected_shape = (1, MODEL_FEATURE_CHANNELS, city_state.grid_size, city_state.grid_size)
    is_valid = (
        isinstance(tensor, np.ndarray)
        and tensor.shape == expected_shape
        and tensor.dtype == np.float32
        and bool(np.all(np.isfinite(tensor)))
        and float(tensor.min()) >= 0.0
        and float(tensor.max()) <= 1.0
    )

    channel_stats = [
        {
            "index": idx,
            "name": name,
            "min": round(float(tensor[0, idx].min()), 4),
            "max": round(float(tensor[0, idx].max()), 4),
            "mean": round(float(tensor[0, idx].mean()), 4),
        }
        for idx, name in enumerate(MODEL_FEATURE_NAMES)
    ]
    return {
        "valid": is_valid,
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "expected_shape": expected_shape,
        "channel_stats": channel_stats,
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE in meters between ground-truth and predicted depths."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Shape mismatch for regression metrics: {yt.shape} vs {yp.shape}")
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"mae_m": round(mae, 4), "rmse_m": round(rmse, 4), "samples": int(yt.size)}


def compute_classification_metrics(
    true_labels: list[str] | np.ndarray,
    pred_labels: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Compute overall accuracy and per-class precision/recall/F1 across risk tiers."""
    y_true = [str(x).upper() for x in np.asarray(true_labels).ravel()]
    y_pred = [str(x).upper() for x in np.asarray(pred_labels).ravel()]
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("true_labels and pred_labels must be non-empty and equal length")

    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    accuracy = correct / float(len(y_true))

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for cls in RISK_CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        support = sum(1 for yt in y_true if yt == cls)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / float(len(f1_scores)) if f1_scores else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "samples": len(y_true),
        "per_class": per_class,
    }


def _inspect_openvino_model(
    model_path: Path,
    sample_tensor: np.ndarray,
    device: str = "CPU",
) -> dict[str, Any]:
    """Load and execute a single sample inference via OpenVINO, measuring latency."""
    try:
        import openvino as ov  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "SKIPPED_NO_OPENVINO",
            "error": f"OpenVINO runtime not installed: {exc}",
        }

    core = ov.Core()
    available_devices = list(core.available_devices)
    if device not in available_devices:
        return {
            "status": "FAILED_DEVICE",
            "available_devices": available_devices,
            "error": f"Requested device '{device}' not in available OpenVINO devices: {available_devices}",
        }

    model = core.read_model(str(model_path))
    inputs_info = [
        {"name": inp.any_name, "shape": str(inp.partial_shape), "dtype": str(inp.element_type)}
        for inp in model.inputs
    ]
    outputs_info = [
        {"name": out.any_name, "shape": str(out.partial_shape), "dtype": str(out.element_type)}
        for out in model.outputs
    ]

    t_compile0 = time.perf_counter()
    compiled = core.compile_model(model, device)
    compile_ms = (time.perf_counter() - t_compile0) * 1000.0

    # Warmup + timed inference
    _ = compiled([sample_tensor])
    runs = 10
    latencies: list[float] = []
    last_outputs: Any = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_outputs = compiled([sample_tensor])
        latencies.append((time.perf_counter() - t0) * 1000.0)

    values = list(last_outputs.values()) if isinstance(last_outputs, dict) else list(last_outputs)
    depth_raw = np.asarray(values[0], dtype=np.float32)
    while depth_raw.ndim > 2 and depth_raw.shape[0] == 1:
        depth_raw = depth_raw[0]

    has_nan = bool(np.isnan(depth_raw).any())
    has_inf = bool(np.isinf(depth_raw).any())
    has_negative = bool((depth_raw < 0.0).any())
    shape_ok = depth_raw.shape == (15, 15)

    return {
        "status": "PASSED" if (shape_ok and not has_nan and not has_inf and not has_negative) else "FAILED_VALIDATION",
        "device": device,
        "available_devices": available_devices,
        "inputs": inputs_info,
        "outputs": outputs_info,
        "compile_ms": round(compile_ms, 2),
        "inference_mean_ms": round(float(np.mean(latencies)), 3),
        "inference_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "depth_shape": tuple(depth_raw.shape),
        "depth_min_m": round(float(np.nanmin(depth_raw)), 4) if depth_raw.size else None,
        "depth_max_m": round(float(np.nanmax(depth_raw)), 4) if depth_raw.size else None,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "has_negative": has_negative,
        "shape_ok": shape_ok,
    }


def _load_eval_dataset(eval_path: Path) -> dict[str, Any]:
    """Load optional ground-truth evaluation dataset (.npz or .json)."""
    if eval_path.suffix.lower() == ".npz":
        npz = np.load(eval_path, allow_pickle=False)
        return {k: npz[k] for k in npz.files}
    if eval_path.suffix.lower() == ".json":
        with open(eval_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    raise ValueError(f"Unsupported evaluation file format: {eval_path.suffix}")


def run_validation_workflow(
    model_path: Optional[str | Path] = None,
    eval_data_path: Optional[str | Path] = None,
    device: str = "CPU",
) -> dict[str, Any]:
    """Execute the full Phase 12 validation pipeline without fabricating metrics."""
    cs = CityState()
    tensor_check = verify_input_tensor_contract(cs, rainfall_mm=cs.rainfall_mm)
    sample_tensor = build_model_input_tensor(cs, cs.rainfall_mm)

    resolved_path, missing_reason = resolve_model_path(model_path)
    openvino_installed = importlib.util.find_spec("openvino") is not None
    machine_arch = platform.machine()
    processor_info = platform.processor() or machine_arch
    is_intel_cpu = any(tok in processor_info.lower() for tok in ("intel", "x86_64", "amd64"))

    if resolved_path is None:
        model_check = {
            "model_found": False,
            "model_path": None,
            "status": "PENDING_MODEL",
            "reason": missing_reason,
        }
    elif not openvino_installed:
        model_check = {
            "model_found": True,
            "model_path": str(resolved_path),
            "status": "PENDING_OPENVINO_RUNTIME",
            "reason": "OpenVINO runtime package ('openvino') is not installed in this environment.",
        }
    else:
        ov_res = _inspect_openvino_model(resolved_path, sample_tensor, device=device)
        model_check = {
            "model_found": True,
            "model_path": str(resolved_path),
            **ov_res,
        }

    # Verify runtime fallback behavior through predict_flood_depth
    pred = predict_flood_depth(cs, cs.rainfall_mm, model_path=model_path)
    contract_ok, contract_reason = validate_prediction_output(pred, grid_size=cs.grid_size)

    # Ground-truth evaluation metrics (calculated ONLY if real model succeeded AND eval data provided)
    evaluation: dict[str, Any] = {
        "calculated": False,
        "regression": None,
        "classification": None,
        "reason": "",
    }
    if pred.get("is_demo", True):
        evaluation["reason"] = (
            "Real trained OpenVINO/ONNX model inference did not run "
            f"(active source: {pred.get('source')}; reason: {pred.get('fallback_reason')}). "
            "MAE, RMSE, and classification metrics are NOT computed on demo fallback data."
        )
    elif eval_data_path is None:
        evaluation["reason"] = (
            "No ground-truth evaluation dataset (--eval-data) was provided. "
            "Provide ground-truth flood depths ('depth_true') and/or risk labels ('risk_labels') to compute MAE, RMSE, and classification metrics."
        )
    else:
        eval_file = Path(eval_data_path)
        if not eval_file.exists():
            evaluation["reason"] = f"Evaluation dataset file not found: {eval_file}"
        else:
            ds = _load_eval_dataset(eval_file)
            pred_depth = pred["depth_grid_m"]
            pred_risk = pred["risk_grid"]
            if "depth_true" in ds:
                evaluation["regression"] = compute_regression_metrics(ds["depth_true"], pred_depth)
            if "risk_labels" in ds:
                pred_labels = [classify_risk_level(float(v)) for v in pred_risk.ravel()]
                evaluation["classification"] = compute_classification_metrics(ds["risk_labels"], pred_labels)
            evaluation["calculated"] = bool(evaluation["regression"] or evaluation["classification"])
            if not evaluation["calculated"]:
                evaluation["reason"] = "Evaluation file lacked 'depth_true' or 'risk_labels' keys."

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine_arch": machine_arch,
            "processor": processor_info,
            "is_intel_x86_cpu": is_intel_cpu,
            "openvino_installed": openvino_installed,
        },
        "input_tensor_check": tensor_check,
        "model_check": model_check,
        "end_to_end_prediction": {
            "contract_ok": contract_ok,
            "contract_reason": contract_reason,
            "source": pred.get("source"),
            "is_demo": pred.get("is_demo"),
            "fallback_reason": pred.get("fallback_reason"),
        },
        "evaluation": evaluation,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a clean Markdown verification & evaluation report from validation results."""
    env = report["environment"]
    tens = report["input_tensor_check"]
    mc = report["model_check"]
    e2e = report["end_to_end_prediction"]
    ev = report["evaluation"]

    lines = [
        "# FLOODLINE AI — OpenVINO Model Verification & Evaluation Report",
        "",
        "## 1. Environment & Device Check",
        f"- **Python**: `{env['python']}`",
        f"- **Platform**: `{env['platform']}` (`arch={env['machine_arch']}`)",
        f"- **Intel x86 CPU Detected**: `{env['is_intel_x86_cpu']}`",
        f"- **OpenVINO Runtime Installed**: `{env['openvino_installed']}`",
        "",
        "## 2. 10-Channel Input Tensor Verification",
        f"- **Contract Valid**: `{tens['valid']}`",
        f"- **Shape / Dtype**: `{tens['shape']}` / `{tens['dtype']}` (expected `{tens['expected_shape']}`)",
        "",
        "| Ch | Feature Name | Min | Max | Mean |",
        "|---:|---|---:|---:|---:|",
    ]
    for ch in tens["channel_stats"]:
        lines.append(
            f"| {ch['index']} | `{ch['name']}` | {ch['min']:.4f} | {ch['max']:.4f} | {ch['mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. OpenVINO Model Loading & Inference Check",
            f"- **Model Found**: `{mc.get('model_found')}` (`{mc.get('model_path')}`)",
            f"- **Status**: `{mc.get('status')}`",
        ]
    )
    if mc.get("status") == "PASSED":
        lines.extend(
            [
                f"- **Device**: `{mc.get('device')}` (Available: `{mc.get('available_devices')}`)",
                f"- **Compile Time**: `{mc.get('compile_ms')} ms`",
                f"- **Inference Latency**: Mean `{mc.get('inference_mean_ms')} ms`, P95 `{mc.get('inference_p95_ms')} ms`",
                f"- **Output Shape**: `{mc.get('depth_shape')}` (Range: `{mc.get('depth_min_m')} m .. {mc.get('depth_max_m')} m`)",
                f"- **NaN / Inf / Negative**: `{mc.get('has_nan')}` / `{mc.get('has_inf')}` / `{mc.get('has_negative')}`",
            ]
        )
    else:
        lines.append(f"- **Details**: {mc.get('reason') or mc.get('error')}")

    lines.extend(
        [
            "",
            "## 4. End-to-End Prediction & Fallback Check",
            f"- **Contract Valid**: `{e2e['contract_ok']}` ({e2e['contract_reason']})",
            f"- **Active Source**: `{e2e['source']}` (`is_demo={e2e['is_demo']}`)",
            f"- **Fallback Reason**: `{e2e['fallback_reason']}`",
            "",
            "## 5. Ground-Truth Evaluation Metrics",
        ]
    )
    if ev["calculated"]:
        if ev["regression"]:
            r = ev["regression"]
            lines.append(f"- **Regression (`{r['samples']}` cells)**: MAE = `{r['mae_m']} m`, RMSE = `{r['rmse_m']} m`")
        if ev["classification"]:
            c = ev["classification"]
            lines.append(f"- **Classification (`{c['samples']}` cells)**: Accuracy = `{c['accuracy']}`, Macro-F1 = `{c['macro_f1']}`")
    else:
        lines.append(f"- **Metrics Not Calculated**: {ev['reason']}")

    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate FLOODLINE AI OpenVINO/ONNX flood prediction model.")
    parser.add_argument("--model-path", default=None, help="Path to .xml or .onnx model file.")
    parser.add_argument("--eval-data", default=None, help="Optional .npz or .json ground-truth evaluation dataset.")
    parser.add_argument("--device", default="CPU", help="OpenVINO target device (default: CPU).")
    parser.add_argument(
        "--report-out",
        default="docs/MODEL_EVALUATION_REPORT.md",
        help="Output path for Markdown evaluation report.",
    )
    args = parser.parse_args(argv)

    report = run_validation_workflow(
        model_path=args.model_path,
        eval_data_path=args.eval_data,
        device=args.device,
    )
    md = format_markdown_report(report)
    print(md)

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
