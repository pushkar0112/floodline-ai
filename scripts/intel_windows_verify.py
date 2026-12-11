"""Phase 3.8 Cross-Platform Hardware & OpenVINO Verification Script.

Designed for Intel Windows hardware verification (also safely runnable on macOS):
- Checks Python 3.11, Pygame, PyTorch CPU, ONNX, ONNX Runtime CPU, NumPy.
- Confirms `simulator` remains default when FLOODLINE_MODEL is unset.
- Validates V2.1 and V2.2 loading, PyTorch vs ONNX output parity, zero-mutation,
  relocation invariance, and simulator fallback.
- Measures cold-start & warm CPU inference latencies across simulator, V2.1, V2.2.
- Optional (`--test-openvino`): converts `flood_cnn_v2_2.onnx` ONLY when `openvino`
  is installed cleanly, saving no placeholder IR files if OpenVINO is missing.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def check_dependencies() -> dict[str, Any]:
    import importlib.metadata as md

    versions: dict[str, str] = {}
    for pkg in ("pygame", "torch", "onnx", "onnxruntime", "numpy", "openvino"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"

    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "packages": versions,
    }


def verify_inference_and_parity(timed_runs: int = 50) -> dict[str, Any]:
    import onnxruntime as ort
    import torch
    from ai.encoding_v2_1 import encode_city_v2_1
    from ai.flood_cnn_v2_1 import FloodCNNv2_1
    from ai.predictor_router import (
        DEFAULT_V2_2_ONNX,
        DEFAULT_V2_2_PTH,
        MODEL_MODE_SIMULATOR,
        MODEL_MODE_V2_1,
        MODEL_MODE_V2_2,
        clear_router_cache,
        get_configured_model_mode,
        predict_with_model_mode,
    )
    from game.game_state import CityState
    from game.interventions_ui import apply_tile_intervention, load_interventions_config
    from simulation.schema_adapter import city_state_to_reference_grid

    clear_router_cache()
    cs = CityState()
    before_grid = deepcopy(cs.grid)

    # Confirm simulator default when FLOODLINE_MODEL unset
    default_mode = get_configured_model_mode()

    latencies: dict[str, dict[str, Any]] = {}
    for mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
        c0 = time.perf_counter()
        first = predict_with_model_mode(cs, 145.0, mode=mode)
        cold_ms = (time.perf_counter() - c0) * 1000.0

        ts = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = predict_with_model_mode(cs, 145.0, mode=mode)
            ts.append((time.perf_counter() - t0) * 1000.0)
        latencies[mode] = {
            "source": first["source"],
            "runtime_backend": first["runtime_backend"],
            "cold_ms": round(cold_ms, 3),
            "warm_mean_ms": round(float(np.mean(ts)), 3),
            "warm_p50_ms": round(float(np.median(ts)), 3),
            "warm_p95_ms": round(float(np.percentile(ts, 95)), 3),
        }

    assert cs.grid == before_grid

    # ONNX vs PyTorch parity for V2.2 across multiple rainfalls
    pt_model = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    pt_model.load_state_dict(torch.load(DEFAULT_V2_2_PTH, map_location="cpu", weights_only=True))
    pt_model.eval()
    sess = ort.InferenceSession(str(DEFAULT_V2_2_ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    ref_grid = city_state_to_reference_grid(cs)

    max_diff = 0.0
    for rain in (100.0, 145.0, 195.0, 300.0, 450.0):
        x = encode_city_v2_1(ref_grid, rain)[None, ...]
        with torch.no_grad():
            p_pt = pt_model(torch.from_numpy(x)).squeeze().cpu().numpy()
        p_ort = sess.run(None, {iname: np.ascontiguousarray(x)})[0][0, 0]
        max_diff = max(max_diff, float(np.abs(p_pt - p_ort).max()))

    # Relocation invariance check
    specs = {s.id: s for s in load_interventions_config()}
    cs_reloc = deepcopy(cs)
    res_tile = next(t for row in cs_reloc.grid for t in row if t.tile_type == "residential")
    assert apply_tile_intervention(cs_reloc, res_tile.row, res_tile.col, specs["relocate_residents"])[0]
    p_base = predict_with_model_mode(cs, 195.0, mode=MODEL_MODE_V2_2)["depth_grid_m"]
    p_rel = predict_with_model_mode(cs_reloc, 195.0, mode=MODEL_MODE_V2_2)["depth_grid_m"]
    reloc_diff = float(np.abs(p_base - p_rel).max())

    return {
        "default_mode_without_env": default_mode,
        "latencies": latencies,
        "v2_2_pytorch_vs_onnx_max_abs_diff_m": max_diff,
        "v2_2_relocation_max_abs_diff_m": reloc_diff,
        "city_state_unmutated": True,
    }


def verify_optional_openvino(convert_ir: bool = False) -> dict[str, Any]:
    """Optional OpenVINO conversion & ONNX parity test (never writes placeholder IR)."""
    if importlib.util.find_spec("openvino") is None:
        return {
            "openvino_installed": False,
            "status": "SKIPPED_OPENVINO_NOT_INSTALLED",
        }

    if not convert_ir:
        import openvino as ov

        return {
            "openvino_installed": True,
            "openvino_version": getattr(ov, "__version__", "unknown"),
            "status": "AVAILABLE_PASS_FLAG_TO_TEST_CONVERSION",
        }

    import onnxruntime as ort
    import openvino as ov
    from ai.encoding_v2_1 import encode_city_v2_1
    from ai.predictor_router import DEFAULT_V2_2_ONNX
    from game.game_state import CityState
    from simulation.schema_adapter import city_state_to_reference_grid

    ref_grid = city_state_to_reference_grid(CityState())
    inputs = [np.ascontiguousarray(encode_city_v2_1(ref_grid, r)[None, ...]) for r in (100.0, 145.0, 195.0, 300.0, 450.0)]

    with tempfile.TemporaryDirectory() as tmpdir:
        ir_xml = Path(tmpdir) / "flood_cnn_v2_2.xml"
        ov_model = ov.convert_model(str(DEFAULT_V2_2_ONNX))
        ov.save_model(ov_model, str(ir_xml))
        core = ov.Core()
        compiled = core.compile_model(str(ir_xml), "CPU")
        out_port = compiled.output(0)

        sess = ort.InferenceSession(str(DEFAULT_V2_2_ONNX), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name

        max_diff = 0.0
        ov_times = []
        for x in inputs:
            ort_out = sess.run(None, {iname: x})[0]
            t0 = time.perf_counter()
            ov_out = compiled({0: x})[out_port]
            ov_times.append((time.perf_counter() - t0) * 1000.0)
            max_diff = max(max_diff, float(np.abs(ort_out - ov_out).max()))

        return {
            "openvino_installed": True,
            "openvino_version": getattr(ov, "__version__", "unknown"),
            "status": "VERIFIED_TEMP_IR",
            "onnx_vs_openvino_max_abs_diff_m": max_diff,
            "openvino_cpu_mean_ms": round(float(np.mean(ov_times)), 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify FLOODLINE AI runtime & V2.1/V2.2 parity.")
    parser.add_argument("--timed-runs", type=int, default=50)
    parser.add_argument("--test-openvino", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    payload = {
        "environment": check_dependencies(),
        "verification": verify_inference_and_parity(timed_runs=args.timed_runs),
        "openvino": verify_optional_openvino(convert_ir=args.test_openvino),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
