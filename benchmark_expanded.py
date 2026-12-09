"""Benchmark the expanded surrogate on every real backend on this machine.

Backends measured on the held-out test rows:
  * PyTorch CPU (4 and 8 threads)
  * ONNX Runtime CPU
  * OpenVINO CPU, FP32 and FP16
  * OpenVINO GPU.0 (Intel integrated GPU), FP32 and FP16
  * OpenVINO GPU.1 is enumerated but is an NVIDIA device, so it is reported as
    non-Intel and is not used for Intel acceleration claims.
  * NPU is reported only if OpenVINO lists it.

Accuracy is measured on the same rows for every backend, so a faster backend
cannot hide a numerical regression.

    .venv\\Scripts\\python.exe benchmark_expanded.py --rows 400
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from ai.expanded_predictor import (DEFAULT_CHECKPOINT, FP16_IR, FP32_IR,
                                   ONNX_PATH, export_ir, export_onnx,
                                   load_torch_model)
from expanded.dataset import collect_index, gather
from expanded.metrics import full_metrics, land_mask

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "expanded" / "backends.json"
WARMUP = 30
RUNS = 200


def timed(call, sample: np.ndarray, batch: np.ndarray | None = None) -> dict:
    for _ in range(WARMUP):
        call(sample)
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        call(sample)
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    result = {
        "median_ms": times[len(times) // 2],
        "p95_ms": times[int(len(times) * 0.95)],
        "mean_ms": float(np.mean(times)),
        "inferences_per_second": 1000.0 / float(np.mean(times)),
    }
    if batch is not None:
        for _ in range(5):
            call(batch)
        start = time.perf_counter()
        for _ in range(20):
            call(batch)
        batch_ms = (time.perf_counter() - start) / 20 * 1000.0
        result["batch32_ms"] = batch_ms
        result["batch32_samples_per_second"] = 32.0 / batch_ms * 1000.0
    return result


def accuracy(predict, x: np.ndarray, y: np.ndarray, land: np.ndarray) -> dict:
    out = np.empty((len(x), 15, 15), dtype=np.float32)
    for index in range(len(x)):
        out[index] = predict(x[index:index + 1])[0]
    return full_metrics(out, y, land)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    import openvino as ov

    checkpoint = Path(args.checkpoint)
    model, state, parameters = load_torch_model(checkpoint)
    entries = collect_index("test")[: args.rows]
    x, y = gather(entries)
    land = land_mask(x)
    sample = np.ascontiguousarray(x[0:1])
    batch = np.ascontiguousarray(x[0:32])
    print(f"rows {len(x)} | {state['arch']} | {parameters:,} params")

    onnx_path = export_onnx(checkpoint)
    fp32 = export_ir("FP32", checkpoint)
    fp16 = export_ir("FP16", checkpoint)

    core = ov.Core()
    devices = {}
    for device in core.available_devices:
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception:
            name = device
        devices[device] = {"full_name": name,
                           "intel": "intel" in name.lower()}
    print("devices:", json.dumps(devices, indent=2))

    report = {
        "cpu": platform.processor() or "unknown",
        "torch": torch.__version__,
        "openvino": ov.__version__,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "arch": state["arch"],
        "parameters": parameters,
        "rows": len(x),
        "warmup": WARMUP,
        "runs": RUNS,
        "devices": devices,
        "backends": {},
    }

    # ---- PyTorch CPU -----------------------------------------------------
    for threads in (4, 8):
        torch.set_num_threads(threads)
        with torch.no_grad():
            def run(data, _model=model):
                return _model(torch.from_numpy(data)).numpy()[:, 0]
            report["backends"][f"pytorch_cpu_t{threads}"] = {
                "device": "CPU", "precision": "FP32", "threads": threads,
                "timing": timed(run, sample, batch),
                "accuracy": accuracy(run, x, y, land),
                "size_bytes": int(checkpoint.stat().st_size),
            }
            print(f"pytorch t{threads}: "
                  f"{report['backends'][f'pytorch_cpu_t{threads}']['timing']['median_ms']:.3f} ms")

    # ---- ONNX Runtime CPU ------------------------------------------------
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def run_onnx(data):
        return session.run(None, {input_name: data})[0][:, 0]

    report["backends"]["onnxruntime_cpu"] = {
        "device": "CPU", "precision": "FP32", "threads": None,
        "timing": timed(run_onnx, sample),
        "accuracy": accuracy(run_onnx, x, y, land),
        "size_bytes": int(onnx_path.stat().st_size),
    }
    print(f"onnxruntime: {report['backends']['onnxruntime_cpu']['timing']['median_ms']:.3f} ms")

    # ---- OpenVINO --------------------------------------------------------
    targets = [("CPU", "FP32", fp32), ("CPU", "FP16", fp16)]
    for device in devices:
        if device.startswith("GPU") and devices[device]["intel"]:
            targets += [(device, "FP32", fp32), (device, "FP16", fp16)]

    for device, precision, path in targets:
        properties = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU":
            properties["INFERENCE_NUM_THREADS"] = 4
        if precision == "FP16":
            properties["INFERENCE_PRECISION_HINT"] = "f16"
        try:
            compiled = core.compile_model(str(path), device, properties)
        except Exception as exc:
            report["backends"][f"openvino_{device}_{precision.lower()}"] = {
                "error": f"{type(exc).__name__}: {exc}"}
            print(f"openvino {device} {precision}: failed {exc}")
            continue
        request = compiled.create_infer_request()
        port = compiled.output(0)

        def run_ov(data, _request=request, _port=port):
            return _request.infer({0: data})[_port][:, 0]

        key = f"openvino_{device}_{precision.lower()}"
        report["backends"][key] = {
            "device": device,
            "device_name": devices.get(device, {}).get("full_name", device),
            "precision": precision,
            "timing": timed(run_ov, sample),
            "accuracy": accuracy(run_ov, x, y, land),
            "size_bytes": int(path.stat().st_size
                              + path.with_suffix(".bin").stat().st_size),
        }
        print(f"{key}: {report['backends'][key]['timing']['median_ms']:.3f} ms  "
              f"F1 {report['backends'][key]['accuracy']['f1']:.4f}")

    report["npu"] = ("detected" if any(d.startswith("NPU") for d in devices)
                     else "not present on this machine")
    report["int8"] = ("not exported: NNCF is not installed and INT8 needs a "
                      "validated calibration set")
    report["non_intel_devices"] = {d: v for d, v in devices.items() if not v["intel"]}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
