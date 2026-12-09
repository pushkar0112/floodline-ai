"""Verify the expanded checkpoint and its exported runtimes agree.

Checks, on the held-out test partition only:
  * checkpoint integrity (reload, architecture, parameter count)
  * PyTorch vs ONNX Runtime vs OpenVINO FP32 vs OpenVINO FP16 outputs
  * depth accuracy (MAE, RMSE), flood F1 and IoU against simulator labels

Writes ``results/expanded/deployment_verification.json``.

    .venv\\Scripts\\python.exe verify_expanded_deployment.py --rows 400
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ai.expanded_predictor import (DEFAULT_CHECKPOINT, FP16_IR, FP32_IR,
                                   ONNX_PATH, export_ir, export_onnx,
                                   load_torch_model)
from expanded.dataset import collect_index, gather
from expanded.metrics import full_metrics, land_mask

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "expanded" / "deployment_verification.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def torch_predict(model, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()[:, 0]


def onnx_predict(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return session.run(None, {name: x})[0][:, 0]


def ov_predict(path: Path, x: np.ndarray, device: str = "CPU") -> np.ndarray:
    import openvino as ov

    compiled = ov.Core().compile_model(str(path), device)
    request = compiled.create_infer_request()
    port = compiled.output(0)
    out = np.empty((len(x), 15, 15), dtype=np.float32)
    for index in range(len(x)):
        out[index] = request.infer({0: x[index:index + 1]})[port][0, 0]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    model, state, parameters = load_torch_model(checkpoint)
    print(f"checkpoint {checkpoint.name} | arch {state['arch']} | "
          f"{parameters:,} params | epoch {state.get('epoch')}")

    entries = collect_index("test")[: args.rows]
    x, y = gather(entries)
    land = land_mask(x)
    print(f"held-out rows: {len(x)} | land cells per row: {int(land[0].sum())}")

    onnx_path = export_onnx(checkpoint)
    fp32 = export_ir("FP32", checkpoint)
    fp16 = export_ir("FP16", checkpoint)
    print(f"exports: {onnx_path.name}, {fp32.name}, {fp16.name}")

    reference = torch_predict(model, x)
    results = {"checkpoint": str(checkpoint.relative_to(ROOT)),
               "checkpoint_sha256": sha256(checkpoint),
               "arch": state["arch"], "parameters": parameters,
               "epoch": state.get("epoch"), "rows": len(x),
               "torch": {"metrics": full_metrics(reference, y, land)},
               "backends": {}}

    candidates = {
        "onnxruntime_cpu": (onnx_predict, onnx_path),
        "openvino_cpu_fp32": (ov_predict, fp32),
        "openvino_cpu_fp16": (ov_predict, fp16),
    }
    for name, (function, path) in candidates.items():
        prediction = function(path, x)
        metrics = full_metrics(prediction, y, land)
        difference = float(np.abs(prediction - reference).max())
        results["backends"][name] = {
            "metrics": metrics,
            "max_abs_difference_vs_torch_m": difference,
            "size_bytes": int(path.stat().st_size
                              + (path.with_suffix(".bin").stat().st_size
                                 if path.with_suffix(".bin").exists() else 0)),
        }
        print(f"{name:20s} MAE {metrics['mae_mm']:7.3f} mm  F1 {metrics['f1']:.4f}  "
              f"IoU {metrics['iou']:.4f}  maxdiff {difference:.3e} m")

    results["torch_metrics"] = results["torch"]["metrics"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
