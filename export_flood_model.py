
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import openvino as ov

from ai.flood_cnn import FloodCNN


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_DIR = Path("models")
DATA_PATH = Path("data/flood_dataset.npz")

PTH_PATH = MODEL_DIR / "flood_cnn_best.pth"
ONNX_PATH = MODEL_DIR / "flood_cnn.onnx"
XML_PATH = MODEL_DIR / "flood_cnn.xml"

THREADS = 8
WARMUP_RUNS = 50
BENCHMARK_RUNS = 500

torch.set_num_threads(THREADS)

print("=" * 65)
print("FLOODLINE AI - INTEL OPENVINO EXPORT")
print("=" * 65)


# ==========================================
# DEPLOYMENT MODEL
# ==========================================

class DeploymentModel(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):

        depth = self.model(x)

        # Water-body masking must remain part
        # of the deployed model.
        land_mask = 1.0 - x[:, 6:7]

        return depth * land_mask


base_model = FloodCNN()

base_model.load_state_dict(
    torch.load(
        PTH_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model = DeploymentModel(base_model)
model.eval()

print("PyTorch model loaded successfully.")


# ==========================================
# LOAD REAL TEST INPUTS
# ==========================================

with np.load(DATA_PATH, allow_pickle=False) as data:

    test_idx = data["test_idx"]

    test_inputs = np.ascontiguousarray(
        data["X"][test_idx],
        dtype=np.float32
    )

    test_targets = data["y"][test_idx]

sample = test_inputs[0:1].copy()
sample_tensor = torch.from_numpy(sample)

print("Test samples:", len(test_inputs))
print("Input shape:", sample.shape)


# ==========================================
# EXPORT ONNX
# ==========================================

print("\n[1/5] Exporting ONNX model...")

torch.onnx.export(
    model,
    sample_tensor,
    str(ONNX_PATH),
    input_names=["city_input"],
    output_names=["flood_depth"],
    opset_version=17,
    dynamo=False
)

onnx_model = onnx.load(str(ONNX_PATH))
onnx.checker.check_model(onnx_model)

print("ONNX export: PASSED")
print("Saved:", ONNX_PATH)


# ==========================================
# ONNX RUNTIME
# ==========================================

session_options = ort.SessionOptions()

session_options.intra_op_num_threads = THREADS
session_options.inter_op_num_threads = 1

session_options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

ort_session = ort.InferenceSession(
    str(ONNX_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

onnx_input_name = (
    ort_session.get_inputs()[0].name
)


# ==========================================
# CONVERT TO INTEL OPENVINO
# ==========================================

print("\n[2/5] Converting to OpenVINO IR...")

ov_model = ov.convert_model(str(ONNX_PATH))

ov.save_model(
    ov_model,
    str(XML_PATH),
    compress_to_fp16=False
)

core = ov.Core()

print("Available devices:", core.available_devices)

print(
    "CPU device:",
    core.get_property("CPU", "FULL_DEVICE_NAME")
)

compiled_model = core.compile_model(
    str(XML_PATH),
    "CPU",
    {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_NUM_THREADS": THREADS,
        "INFERENCE_PRECISION_HINT": "f32"
    }
)

infer_request = compiled_model.create_infer_request()

print("OpenVINO conversion: PASSED")
print("Saved:", XML_PATH)
print("Saved:", XML_PATH.with_suffix(".bin"))


# ==========================================
# INFERENCE FUNCTIONS
# ==========================================

@torch.inference_mode()
def pytorch_predict(x):

    return model(
        torch.from_numpy(x)
    ).numpy()


def onnx_predict(x):

    return ort_session.run(
        None,
        {onnx_input_name: x}
    )[0]


def openvino_predict(x):

    result = infer_request.infer({0: x})

    return result[
        compiled_model.output(0)
    ].copy()


# ==========================================
# NUMERICAL VERIFICATION
# ==========================================

print("\n[3/5] Verifying all test predictions...")

max_onnx_error = 0.0
max_ov_error = 0.0

ov_absolute_error = 0.0
ov_squared_error = 0.0

total_land_cells = 0

tp = 0
fp = 0
fn = 0

for i in range(len(test_inputs)):

    x = test_inputs[i:i + 1]

    pt_output = pytorch_predict(x)
    onnx_output = onnx_predict(x)
    ov_output = openvino_predict(x)

    assert pt_output.shape == (1, 1, 15, 15)
    assert onnx_output.shape == pt_output.shape
    assert ov_output.shape == pt_output.shape

    assert np.isfinite(ov_output).all()
    assert (ov_output >= 0).all()

    max_onnx_error = max(
        max_onnx_error,
        float(
            np.abs(pt_output - onnx_output).max()
        )
    )

    max_ov_error = max(
        max_ov_error,
        float(
            np.abs(pt_output - ov_output).max()
        )
    )

    land = x[0, 6] < 0.5

    prediction = ov_output[0, 0]
    target = test_targets[i]

    error = prediction[land] - target[land]

    ov_absolute_error += np.abs(error).sum().item()
    ov_squared_error += np.square(error).sum().item()

    total_land_cells += int(land.sum())

    predicted_flood = prediction[land] >= 0.45
    actual_flood = target[land] >= 0.45

    tp += int(
        (predicted_flood & actual_flood).sum()
    )

    fp += int(
        (predicted_flood & ~actual_flood).sum()
    )

    fn += int(
        (~predicted_flood & actual_flood).sum()
    )

    if (i + 1) % 250 == 0:

        print(
            f"Verified {i + 1}/{len(test_inputs)}"
        )


ov_mae = ov_absolute_error / total_land_cells

ov_rmse = (
    ov_squared_error / total_land_cells
) ** 0.5

precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)

f1 = (
    2 * precision * recall
    / max(precision + recall, 1e-8)
)

print(f"ONNX max difference: {max_onnx_error:.9f} m")
print(f"OpenVINO max difference: {max_ov_error:.9f} m")

assert max_onnx_error < 0.0001
assert max_ov_error < 0.0001

print("Numerical verification: PASSED")

print(f"OpenVINO test MAE: {ov_mae:.6f} m")
print(f"OpenVINO test RMSE: {ov_rmse:.6f} m")
print(f"OpenVINO flood F1: {f1:.4f}")


# ==========================================
# BENCHMARK
# ==========================================

print("\n[4/5] Benchmarking CPU inference...")


def benchmark(name, predict):

    for _ in range(WARMUP_RUNS):

        predict(sample)

    timings = []

    for _ in range(BENCHMARK_RUNS):

        start = time.perf_counter()

        predict(sample)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

    timings = np.asarray(timings)

    result = {
        "mean_ms": float(timings.mean()),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "min_ms": float(timings.min()),
        "inferences_per_second": float(
            1000 / timings.mean()
        )
    }

    print(
        f"{name:15s} | "
        f"Mean: {result['mean_ms']:.4f} ms | "
        f"Median: {result['median_ms']:.4f} ms | "
        f"P95: {result['p95_ms']:.4f} ms"
    )

    return result


pt_benchmark = benchmark(
    "PyTorch",
    pytorch_predict
)

onnx_benchmark = benchmark(
    "ONNX Runtime",
    onnx_predict
)

ov_benchmark = benchmark(
    "OpenVINO",
    openvino_predict
)

speedup = (
    pt_benchmark["median_ms"]
    / ov_benchmark["median_ms"]
)

print(
    f"\nOpenVINO speedup vs PyTorch: {speedup:.2f}x"
)


# ==========================================
# SAVE REPORT
# ==========================================

print("\n[5/5] Saving benchmark report...")

report = {
    "cpu": str(
        core.get_property("CPU", "FULL_DEVICE_NAME")
    ),
    "available_devices": core.available_devices,
    "threads": THREADS,
    "batch_size": 1,
    "warmup_runs": WARMUP_RUNS,
    "benchmark_runs": BENCHMARK_RUNS,
    "test_samples": len(test_inputs),
    "precision": "FP32",
    "versions": {
        "pytorch": str(torch.__version__),
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "openvino": ov.__version__
    },
    "numerical_verification": {
        "onnx_max_difference_m": max_onnx_error,
        "openvino_max_difference_m": max_ov_error
    },
    "openvino_test_metrics": {
        "mae_m": ov_mae,
        "rmse_m": ov_rmse,
        "precision": precision,
        "recall": recall,
        "f1": f1
    },
    "benchmarks": {
        "pytorch": pt_benchmark,
        "onnxruntime": onnx_benchmark,
        "openvino": ov_benchmark
    },
    "openvino_speedup_vs_pytorch": speedup
}

report_path = MODEL_DIR / "benchmark_report.json"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("Saved:", report_path)

print("\n" + "=" * 65)
print("MODEL FILE SIZES")
print("=" * 65)

for path in [
    PTH_PATH,
    ONNX_PATH,
    XML_PATH,
    XML_PATH.with_suffix(".bin")
]:

    print(
        f"{path.name}: "
        f"{path.stat().st_size / 1024:.2f} KB"
    )

print("\nOPENVINO DEPLOYMENT: PASSED")
