"""Phase 3.8 verification tests for benchmark and cross-platform hardware scripts."""

from __future__ import annotations

import hashlib
from pathlib import Path

from scripts.benchmark_floodline import benchmark_headless_screens_and_models, probe_native_display
from scripts.intel_windows_verify import (
    check_dependencies,
    verify_inference_and_parity,
    verify_optional_openvino,
)

PRESERVED_SHA256 = {
    Path("ai/models/v2_1/flood_cnn_v2_1_best.pth"): "e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582",
    Path("ai/models/v2_1/flood_cnn_v2_1.onnx"): "4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e",
    Path("ai/models/v2_2/flood_cnn_v2_2_best.pth"): "9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163",
    Path("ai/models/v2_2/flood_cnn_v2_2.onnx"): "eb1a4874e71538d0c918920c2c51a0e2d9339e91ba486b4a9875e95b38c6c46d",
    Path("data/navapur_v1/navapur_dataset_pilot.npz"): "6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123",
    Path("data/navapur_v2_2_challenge/navapur_challenge_dataset.npz"): "667f6f342744b7e4c6a0f0cb7398f8c3fd7a8db208adbeb8d021fede5b0fc26c",
}


def test_benchmark_script_reports_uninstrumented_frames_and_native_probe() -> None:
    probe = probe_native_display()
    assert "native_gui_available" in probe

    res = benchmark_headless_screens_and_models(frames_per_screen=5)
    assert set(res["model_latencies"].keys()) == {"simulator", "v2_1_general", "v2_2_navapur"}
    assert set(res["headless_software_frames"].keys()) == {"simulator", "v2_1_general", "v2_2_navapur"}

    # Confirm uninstrumented frame times are fast (<16.67 ms) and idle update has no prediction stall
    for mode_stats in res["headless_software_frames"].values():
        assert mode_stats["intelligence"]["update_mean_ms"] < 2.0
        assert mode_stats["what_if"]["update_mean_ms"] < 2.0
        assert mode_stats["what_if"]["p95_ms"] < 16.67

    assert res["memory_mb"]["session_peak_mb"] > 0.0


def test_intel_windows_verify_script_and_preservation() -> None:
    env = check_dependencies()
    assert env["packages"]["pygame"] != "NOT_INSTALLED"
    assert env["packages"]["onnxruntime"] != "NOT_INSTALLED"

    ver = verify_inference_and_parity(timed_runs=5)
    assert ver["default_mode_without_env"] == "simulator"
    assert ver["v2_2_pytorch_vs_onnx_max_abs_diff_m"] < 1e-4
    assert ver["v2_2_relocation_max_abs_diff_m"] == 0.0
    assert ver["city_state_unmutated"] is True

    ov_status = verify_optional_openvino(convert_ir=False)
    assert "openvino_installed" in ov_status
    assert not Path("ai/models/v2_2/flood_cnn_v2_2.xml").exists()
    assert not Path("ai/models/v2_2/flood_cnn_v2_2.bin").exists()
    assert Path("scripts/setup_intel_windows.ps1").exists()

    for path, expected in PRESERVED_SHA256.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
