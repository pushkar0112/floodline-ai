# Benchmark results — Intel OpenVINO CPU, V1 surrogate

Measured on the demo machine with the shipped FP32 IR. Reproduce with
`.venv\Scripts\python benchmark_openvino.py`; raw output in
`results/benchmark_v2.json`.

## Test conditions

| Item | Value |
|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i7-13650HX (14 cores / 20 threads) |
| OpenVINO | 2026.5.0 (build 23836-f36b4c17f38) |
| Devices reported | CPU, GPU.0, GPU.1 (CPU only was benchmarked) |
| Model | `models/flood_cnn.xml` FP32, 76,833 parameters, 318.2 KiB |
| Batch | 1 |
| Measurement | 50 warm-up calls, then 500 timed calls per configuration |
| Excluded from timings | Model compile, Python preprocessing, UI rendering |
| Accuracy set | All 750 held-out samples (210 land cells each) |

## Latency and throughput by configuration

| Configuration | Median ms | Mean ms | P95 ms | Inferences/s |
|---|---:|---:|---:|---:|
| FP32, 1 thread, LATENCY | 0.2914 | 0.3086 | 0.4198 | 3,240 |
| FP32, 2 threads, LATENCY | 0.1869 | 0.1916 | 0.2219 | 5,219 |
| **FP32, 4 threads, LATENCY (deployed)** | **0.1402** | **0.1635** | **0.2984** | **6,117** |
| FP32, 8 threads, LATENCY | 0.1956 | 0.2370 | 0.3994 | 4,220 |
| FP32, 14 threads, LATENCY | 0.2009 | 0.2299 | 0.4058 | 4,349 |
| FP32, 8 threads, THROUGHPUT | 0.4129 | 0.4371 | 0.6793 | 2,288 |
| FP32, 20 threads, THROUGHPUT | 0.4308 | 0.4986 | 0.8826 | 2,006 |
| FP16, 8 threads, LATENCY | 0.1662 | 0.2077 | 0.3832 | 4,814 |

Stability repeats (same process, three extra 500-call runs each):

| Threads | Median medians (ms) | Best (ms) |
|---|---|---|
| 4 | 0.1351, 0.1309, 0.1349 | 0.1309 |
| 8 | 0.1726, 0.1752, 0.1764 | 0.1726 |

Earlier runs of the same script measured 4 threads at 0.1432/0.1364 ms and
8 threads at 0.2927/0.2686 ms, so the 4-vs-8 ratio varies between roughly 1.3× and
1.9× depending on machine state. The direction was consistent in every run.

## Accuracy

All FP32 configurations produced **identical** accuracy, as expected for the same
graph and precision: MAE 0.005872131 m, RMSE 0.009368919 m, max error 0.081976 m,
precision 0.990105, recall 0.986987, F1 0.988544.

The new 4-thread default was compared element-wise against an 8-thread compile over
all 750 samples: **maximum absolute difference 0.0 m** (bit-identical), so changing
the default cannot change any reported result.

FP16 was trained nowhere and only re-serialised for comparison: MAE 0.005871249 m,
F1 0.98856, maximum difference vs FP32 1.326e-4 m, size 174.0 KiB. It is **not**
the default: it was not faster (0.1662 ms vs 0.1402 ms median) and it introduces a
small numerical deviation without a measured benefit.

INT8 was **not attempted**: NNCF is not installed, and quantising the deployed model
would need a validated calibration set. It was not worth the risk to the verified
FP32 deployment for a 0.14 ms model.

## Conclusions actually supported by these numbers

- For this tiny batch-1 model, **more threads is not faster**. Four threads is the
  best measured latency configuration; 8, 14 and 20 threads are slower, and
  THROUGHPUT hints are much slower than LATENCY.
- OpenVINO median latency over PyTorch in the retained V1 benchmark was 1.27×
  (0.2377 ms vs 0.3025 ms with 8 threads). With the 4-thread configuration the
  ratio to the retained PyTorch figure is about 2.2×, but that comparison mixes a
  re-tuned OpenVINO run with the older PyTorch run and should be quoted as such.
- **ONNX Runtime was faster than OpenVINO in the retained V1 benchmark**
  (0.1483 ms vs 0.2377 ms at 8 threads). That comparison was not re-run in this
  session. No claim is made that OpenVINO outperforms ONNX Runtime.
- Absolute numbers are sub-millisecond, so the end-to-end user-visible latency is
  dominated by Python preprocessing and rendering, not by inference. In-game the
  panel reports the measured inference time, typically 0.13–0.30 ms.

## Attribution of what Intel technology actually accelerates

The CNN inference and the shortlist scoring inside `advisor.py` run on OpenVINO CPU.
The numerical simulator, the exhaustive greedy baseline, the geographic storage
experiment and all data ingestion are ordinary NumPy/Python code and are **not**
accelerated by OpenVINO.
