"""Automated verification tests for Phase 3.5 Navapur V2.2 challenge validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from ai.encoding_v2_1 import CHANNELS_V2_1
from ai.flood_cnn_v2_1 import FloodCNNv2_1
from ai.training.validate_navapur_v2_2_challenge import (
    CHALLENGE_CATEGORIES,
    CHALLENGE_JSON,
    CHALLENGE_NPZ,
    DEFAULT_REPORT_JSON,
    PILOT_NPZ,
    V2_2_ONNX,
    V2_2_PTH,
    verify_runtime_and_failure_handling,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_challenge_dataset_exists_is_evaluation_only_and_zero_duplicate_overlap() -> None:
    assert CHALLENGE_NPZ.exists()
    assert CHALLENGE_JSON.exists()
    assert DEFAULT_REPORT_JSON.exists()

    meta = json.loads(CHALLENGE_JSON.read_text(encoding="utf-8"))
    assert meta["evaluation_only"] is True
    assert meta["sample_count"] == 480
    assert meta["pair_count"] == 240
    assert meta["channels"] == list(CHANNELS_V2_1)
    assert meta["npz_sha256"] == _sha256(CHALLENGE_NPZ)
    assert meta["duplicate_audit"]["overlap_with_phase34_xy_fingerprints"] == 0
    assert meta["duplicate_audit"]["overlap_with_phase34_x_fingerprints"] == 0
    assert set(meta["category_counts"].keys()) == {"baseline", *CHALLENGE_CATEGORIES}

    with np.load(CHALLENGE_NPZ) as ch, np.load(PILOT_NPZ) as pi:
        Xc, yc = ch["X"], ch["y"]
        rc, gc, bc = ch["rainfall_mm"], ch["group_ids"], ch["is_baseline"]
        Xp, yp = pi["X"], pi["y"]

    assert Xc.shape == (480, 11, 15, 15) and Xc.dtype == np.float32
    assert yc.shape == (480, 15, 15) and yc.dtype == np.float32
    assert np.all(Xc[:, 5] == 0.0)
    assert np.all(np.isfinite(Xc)) and np.all(np.isfinite(yc))
    assert np.all(yc >= 0.0)
    assert len(set(gc.tolist())) == 240
    assert int(bc.sum()) == 240

    # Zero (X, y) or X fingerprint leakage against all 1,200 Phase 3.4 samples
    pilot_xy = {(Xp[i].tobytes(), yp[i].tobytes()) for i in range(len(Xp))}
    pilot_x = {Xp[i].tobytes() for i in range(len(Xp))}
    ch_xy = {(Xc[i].tobytes(), yc[i].tobytes()) for i in range(len(Xc))}
    ch_x = {Xc[i].tobytes() for i in range(len(Xc))}
    assert ch_xy.isdisjoint(pilot_xy)
    assert ch_x.isdisjoint(pilot_x)

    # Challenge presets 100/145/195 and full 0-600 range covered
    for preset in (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
        assert np.any(np.isclose(rc, preset, atol=0.01)), f"Missing {preset} mm in challenge dataset"


def test_v2_2_challenge_comparison_and_critical_cases() -> None:
    report = json.loads(DEFAULT_REPORT_JSON.read_text(encoding="utf-8"))
    art = report["artifact_verification"]
    assert art["checksums"]["v2_2_pth_sha256"] == _sha256(V2_2_PTH)
    assert art["checksums"]["v2_2_onnx_sha256"] == _sha256(V2_2_ONNX)
    assert art["onnx_checker_passed"] is True
    assert art["contract_checks"]["channel_5_all_zero"] is True
    assert art["contract_checks"]["v2_2_deterministic_max_diff_m"] == 0.0
    assert art["contract_checks"]["pytorch_vs_onnx_max_abs_diff_m"] < 1e-4

    v21 = report["comparison"]["general_v2_1_pytorch"]
    v22_pt = report["comparison"]["v2_2_pytorch"]
    v22_onnx = report["comparison"]["v2_2_onnx"]

    # V2.2 vs V2.1 substantial improvement on independent challenge set
    assert v22_pt["mae_mm"] < 5.0 < v21["mae_mm"]
    assert v22_pt["rmse_mm"] < 7.0 < v21["rmse_mm"]
    assert v22_pt["f1"] > 0.98 > v21["f1"]
    assert v22_pt["district_mae_spread_mm"] < 1.0 < v21["district_mae_spread_mm"]
    assert v22_onnx["mae_mm"] == v22_pt["mae_mm"]
    assert v22_onnx["f1"] == v22_pt["f1"]

    # Low-rainfall FP reduction
    assert v22_pt["low_rainfall_and_presets"]["100mm"]["fp"] == 0
    assert v22_pt["low_rainfall_and_presets"]["145mm"]["fp"] == 0
    assert v22_pt["low_rainfall_and_presets"]["195mm"]["fp"] <= 2
    assert v21["low_rainfall_and_presets"]["all_gt0_le200mm"]["fp"] > 1000

    # Both empty-site and park-site retention ponds validated independently with negative depth deltas
    pond_empty = v22_pt["by_intervention"]["retention_pond_empty"]
    pond_park = v22_pt["by_intervention"]["retention_pond_park"]
    assert pond_empty["samples"] == 40
    assert pond_park["samples"] == 40
    assert pond_empty["mean_pred_local_delta_mm"] < 0.0
    assert pond_park["mean_pred_local_delta_mm"] < 0.0

    # Raise road local reduction and neighbor spillover captured accurately
    raise_road = v22_pt["by_intervention"]["raise_road"]
    assert raise_road["mean_pred_local_delta_mm"] < -50.0
    assert raise_road["neighbor_mean_pred_delta_mm"] > 0.0

    # Exact relocation invariance in both PyTorch and ONNX
    assert v22_pt["by_intervention"]["relocate_residents"]["max_relocation_pred_diff_m"] == 0.0
    assert v22_onnx["by_intervention"]["relocate_residents"]["max_relocation_pred_diff_m"] == 0.0

    # Canonical 100/145/195 probe all 0 FP under V2.2
    for preset_key in ("100mm", "145mm", "195mm"):
        for case in report["canonical_preset_probe"][preset_key]:
            assert case["v2_2_fp"] == 0


def test_runtime_failure_handling_and_no_fake_openvino_artifacts() -> None:
    checks = verify_runtime_and_failure_handling()
    assert checks["missing_onnx_raises_file_not_found"] is True
    assert checks["unsupported_backend_raises_value_error"] is True
    assert checks["corrupt_onnx_rejected_cleanly"] is True
    assert checks["production_missing_model_demo_fallback"] is True

    # Ensure no placeholder OpenVINO XML/BIN generated in ai/models/v2_2 when OpenVINO is absent
    if not checks["openvino_installed_in_venv"]:
        assert checks["v2_2_ir_xml_exists"] is False
        assert checks["v2_2_ir_bin_exists"] is False

    # Quick live sanity parity on batch=1 ONNX vs PyTorch
    model = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    model.load_state_dict(torch.load(V2_2_PTH, map_location="cpu", weights_only=True))
    model.eval()
    onnx.checker.check_model(onnx.load(str(V2_2_ONNX)))
    sess = ort.InferenceSession(str(V2_2_ONNX), providers=["CPUExecutionProvider"])
    with np.load(CHALLENGE_NPZ) as ch:
        sample = ch["X"][0:1]
    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample)).squeeze().cpu().numpy()
    ort_out = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(sample)})[0][0, 0]
    assert float(np.abs(pt_out - ort_out).max()) < 1e-4
