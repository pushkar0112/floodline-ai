"""Benchmark Intel OpenVINO CPU configurations for the deployed V1 CNN.

Reads the existing V1 test split, measures batch-1 latency and throughput for
several thread counts and performance hints, adds an FP16 IR in a separate
versioned folder for comparison, and records simulator-label agreement for each
configuration. The deployed FP32 IR in ``models/flood_cnn.xml`` is never
modified.

INT8 is attempted only when NNCF is installed; it needs a calibration set and
is not enabled by default because unvalidated quantization could silently
degrade the verified FP32 deployment.

Run from the project root:

    .venv\\Scripts\\python benchmark_openvino.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import openvino as ov

from generate_dataset import encode_city

ROOT = Path(__file__).resolve().parent
FP32_IR = ROOT / "models" / "flood_cnn.xml"
ONNX = ROOT / "models" / "flood_cnn.onnx"
FP16_DIR = ROOT / "models" / "v1_fp16"
OUT = ROOT / "results" / "benchmark_v2.json"

THRESHOLD_M = 0.45
WARMUP = 50
RUNS = 500

# (threads, performance hint) configurations worth measuring on a CPU.
CONFIGURATIONS = [(1, "LATENCY"), (2, "LATENCY"), (4, "LATENCY"),
                  (8, "LATENCY"), (14, "LATENCY"),
                  (8, "THROUGHPUT"), (20, "THROUGHPUT")]


def load_test_set():
    with np.load(ROOT / "data" / "flood_dataset.npz", allow_pickle=False) as data:
        test_idx = data["test_idx"]
        X = data["X"][test_idx]
        y = data["y"][test_idx]
    return X.astype(np.float32), y.astype(np.float32)


def scores(depth: np.ndarray, labels: np.ndarray, land: np.ndarray) -> dict:
    error = depth[land] - labels[land]
    predicted = (depth >= THRESHOLD_M) & land
    actual = (labels >= THRESHOLD_M) & land
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = int((predicted | actual).sum())
    return {
        "mae_m": float(np.abs(error).mean()),
        "rmse_m": float(np.sqrt((error ** 2).mean())),
        "max_abs_error_m": float(np.abs(error).max()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": tp / union if union else 1.0,
    }


def latency(compiled, sample: np.ndarray) -> dict:
    request = compiled.create_infer_request()
    output_port = compiled.output(0)
    for _ in range(WARMUP):
        request.infer({0: sample})
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        request.infer({0: sample})
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "mean_ms": sum(times) / len(times),
        "median_ms": times[len(times) // 2],
        "p95_ms": times[int(len(times) * 0.95)],
        "min_ms": times[0],
        "inferences_per_second": 1000.0 / (sum(times) / len(times)),
    }


def evaluate(compiled, X: np.ndarray, y: np.ndarray, land: np.ndarray) -> dict:
    request = compiled.create_infer_request()
    output_port = compiled.output(0)
    depth = np.empty_like(y)
    for index in range(X.shape[0]):
        result = request.infer({0: X[index:index + 1]})
        depth[index] = result[output_port][0, 0]
    return scores(depth, y, land)


def format_fp16(core, ir_path: Path) -> Path:
    """Write a separate FP16 IR beside the deployed FP32 one (never in place)."""
    FP16_DIR.mkdir(parents=True, exist_ok=True)
    target = FP16_DIR / "flood_cnn_fp16.xml"
    model = core.read_model(str(ir_path))
    ov.save_model(model, str(target), compress_to_fp16=True)
    return target


def main() -> None:
    X, y = load_test_set()
    land = X[:, 6] < 0.5
    print(f"test samples: {X.shape[0]} | land cells per sample: {int(land[0].sum())}")

    core = ov.Core()
    print("available devices:", core.available_devices)

    sample = np.ascontiguousarray(X[0:1])
    report = {
        "cpu": ov.Core().get_property("CPU", "FULL_DEVICE_NAME"),
        "available_devices": core.available_devices,
        "openvino": ov.__version__,
        "batch_size": 1,
        "warmup_runs": WARMUP,
        "benchmark_runs": RUNS,
        "test_samples": int(X.shape[0]),
        "flood_threshold_m": THRESHOLD_M,
        "deployed_default": "models/flood_cnn.xml FP32, 4 threads, LATENCY hint "
                             "(FLOODLINE_OV_THREADS overrides)",
        "configurations": [],
    }

    fp32_reference = None

    for threads, hint in CONFIGURATIONS:
        name = f"fp32_t{threads}_{hint.lower()}"
        compile_start = time.perf_counter()
        compiled = core.compile_model(
            str(FP32_IR), "CPU",
            {"PERFORMANCE_HINT": hint,
             "INFERENCE_NUM_THREADS": threads,
             "INFERENCE_PRECISION_HINT": "f32"},
        )
        compile_ms = (time.perf_counter() - compile_start) * 1000
        entry = {
            "name": name,
            "precision": "FP32",
            "threads": threads,
            "performance_hint": hint,
            "compile_ms": compile_ms,
            "latency": latency(compiled, sample),
            "accuracy": evaluate(compiled, X, y, land),
        }
        if threads == 8 and hint == "LATENCY":
            fp32_reference = entry
        print(f"{name:24} median {entry['latency']['median_ms']:.4f} ms "
              f"mean {entry['latency']['mean_ms']:.4f} ms "
              f"MAE {entry['accuracy']['mae_m']:.6f} m")
        report["configurations"].append(entry)

    # --- FP16 -------------------------------------------------------------
    fp16_note = "not attempted"
    try:
        fp16_path = format_fp16(core, FP32_IR)
        compiled = core.compile_model(
            str(fp16_path), "CPU",
            {"PERFORMANCE_HINT": "LATENCY",
             "INFERENCE_NUM_THREADS": 8,
             "INFERENCE_PRECISION_HINT": "f16"},
        )
        entry = {
            "name": "fp16_t8_latency",
            "precision": "FP16",
            "threads": 8,
            "performance_hint": "LATENCY",
            "compile_ms": None,
            "latency": latency(compiled, sample),
            "accuracy": evaluate(compiled, X, y, land),
            "files": [str(p.relative_to(ROOT)) for p in
                      (fp16_path, fp16_path.with_suffix(".bin"))],
            "size_bytes": int(fp16_path.stat().st_size
                              + fp16_path.with_suffix(".bin").stat().st_size),
        }
        # Numerical distance from the deployed FP32 IR. Each port must come
        # from the same compiled model as the request that produced it.
        fp32_compiled = core.compile_model(str(FP32_IR), "CPU")
        request32 = fp32_compiled.create_infer_request()
        port32 = fp32_compiled.output(0)
        request16 = compiled.create_infer_request()
        port16 = compiled.output(0)
        worst = 0.0
        for index in range(50):
            a = request32.infer({0: X[index:index + 1]})[port32]
            b = request16.infer({0: X[index:index + 1]})[port16]
            worst = max(worst, float(np.abs(a - b).max()))
        entry["max_abs_difference_vs_fp32_m"] = worst
        report["configurations"].append(entry)
        fp16_note = "measured"
        print(f"{entry['name']:24} median {entry['latency']['median_ms']:.4f} ms "
              f"MAE {entry['accuracy']['mae_m']:.6f} m maxdiff {worst:.3e} m")
    except Exception as exc:  # pragma: no cover - environment dependent
        fp16_note = f"failed: {type(exc).__name__}: {exc}"
        print("FP16:", fp16_note)

    report["fp16_status"] = fp16_note

    try:  # INT8 needs NNCF plus a calibration pipeline; do not fake it.
        import nncf  # noqa: F401
        report["int8_status"] = (
            "NNCF present but INT8 intentionally not exported: it needs a "
            "validated calibration set and the deployed FP32 IR is the "
            "verified configuration."
        )
    except ImportError:
        report["int8_status"] = "not attempted: nncf not installed"

    report["fp32_ir_size_bytes"] = int(
        FP32_IR.stat().st_size + FP32_IR.with_suffix(".bin").stat().st_size
    )

    # ---- Stability check for the two most relevant thread counts ---------
    stability = {}
    for threads in (4, 8):
        try:
            compiled = core.compile_model(
                str(FP32_IR), "CPU",
                {"PERFORMANCE_HINT": "LATENCY",
                 "INFERENCE_NUM_THREADS": threads,
                 "INFERENCE_PRECISION_HINT": "f32"},
            )
            medians = [latency(compiled, sample)["median_ms"] for _ in range(3)]
            stability[f"threads_{threads}_median_ms_repeats"] = medians
            stability[f"threads_{threads}_median_ms_best"] = min(medians)
            print(f"stability t{threads}: {[round(m, 4) for m in medians]} ms")
        except Exception as exc:  # pragma: no cover - environment dependent
            stability[f"threads_{threads}_error"] = f"{type(exc).__name__}: {exc}"
    report["stability_repeats"] = stability

    if fp32_reference is not None:
        best = min(report["configurations"], key=lambda e: e["latency"]["median_ms"])
        report["fastest_configuration"] = best["name"]
        report["fastest_median_ms"] = best["latency"]["median_ms"]
        report["default_median_ms"] = fp32_reference["latency"]["median_ms"]
        report["speedup_of_fastest_vs_default"] = (
            fp32_reference["latency"]["median_ms"] / best["latency"]["median_ms"]
            if best["latency"]["median_ms"] else None
        )

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
