"""Phase 3.4 verification tests for CNN V2.2 artifacts, splits, preservation, and behaviour."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from ai.encoding_v2_1 import encode_city_v2_1
from ai.flood_cnn_v2_1 import FloodCNNv2_1
from ai.training.train_navapur_v2_2 import (
    DEFAULT_MODELS_V2_2_DIR,
    DEFAULT_RUN_DIR,
    GENERAL_V2_1_PTH,
    PILOT_JSON,
    PILOT_NPZ,
    build_leakage_aware_split_manifest,
)
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation
from simulation.schema_adapter import city_state_to_reference_grid


PRESERVED_SHA256 = {
    Path("ai/models/v2_1/flood_cnn_v2_1.bin"): "11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5",
    Path("ai/models/v2_1/flood_cnn_v2_1.onnx"): "4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e",
    Path("ai/models/v2_1/flood_cnn_v2_1.xml"): "862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5",
    Path("ai/models/v2_1/flood_cnn_v2_1_best.pth"): "e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582",
    Path("data/navapur_v1/navapur_dataset_pilot.json"): "21a6e61a7ad5943a32249ca43237fdd5b774373731d2156a75600dd801841737",
    Path("data/navapur_v1/navapur_dataset_pilot.npz"): "6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_v2_2_model() -> FloodCNNv2_1:
    ckpt = DEFAULT_MODELS_V2_2_DIR / "flood_cnn_v2_2_best.pth"
    model = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model


def test_preserved_general_v2_1_and_pilot_dataset_checksums() -> None:
    for path, expected in PRESERVED_SHA256.items():
        assert path.exists(), f"Missing preserved file {path}"
        assert _sha256(path) == expected, f"Preserved file checksum changed: {path}"


def test_v2_2_run_artifacts_and_selected_checksums_exist() -> None:
    expected_run_files = [
        "split_manifest.json",
        "training_config.json",
        "training.log",
        "evaluation_report.json",
        "exp_a_equal_best.pth",
        "exp_b_canonical_weighted_best.pth",
        "flood_cnn_v2_2_selected.pth",
    ]
    for name in expected_run_files:
        assert (DEFAULT_RUN_DIR / name).exists(), f"Missing run artifact {name}"

    v22_pth = DEFAULT_MODELS_V2_2_DIR / "flood_cnn_v2_2_best.pth"
    v22_onnx = DEFAULT_MODELS_V2_2_DIR / "flood_cnn_v2_2.onnx"
    assert v22_pth.exists()
    assert v22_onnx.exists()

    report = json.loads((DEFAULT_RUN_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    checksums = report["checksums"]
    assert checksums["selected_v2_2_pth_sha256"] == _sha256(v22_pth)
    assert checksums["selected_v2_2_onnx_sha256"] == _sha256(v22_onnx)
    assert checksums["selected_v2_2_pth_sha256"] != _sha256(GENERAL_V2_1_PTH)
    assert _sha256(DEFAULT_RUN_DIR / "flood_cnn_v2_2_selected.pth") == _sha256(v22_pth)


def test_leakage_aware_split_manifest_has_no_cross_split_duplicates() -> None:
    manifest = json.loads((DEFAULT_RUN_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    meta = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    with np.load(PILOT_NPZ) as data:
        X = data["X"]
        y = data["y"]
        rainfall_mm = data["rainfall_mm"]
        group_ids = data["group_ids"]
        is_baseline = data["is_baseline"]

    rebuilt = build_leakage_aware_split_manifest(
        X=X,
        y=y,
        rainfall_mm=rainfall_mm,
        group_ids=group_ids,
        is_baseline=is_baseline,
        records=meta["records"],
        seed=42,
    )
    assert rebuilt["split_indices"] == manifest["split_indices"]

    split_indices = manifest["split_indices"]
    train_idx = set(split_indices["train"])
    val_idx = set(split_indices["val"])
    test_idx = set(split_indices["test"])
    assert len(train_idx) == 840
    assert len(val_idx) == 180
    assert len(test_idx) == 180
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert train_idx | val_idx | test_idx == set(range(1200))

    # Every pair group stays inside one split
    group_splits: dict[int, set[str]] = {}
    for split_name, indices in split_indices.items():
        for idx in indices:
            g = int(group_ids[idx])
            group_splits.setdefault(g, set()).add(split_name)
    assert len(group_splits) == 600
    assert all(len(splits) == 1 for splits in group_splits.values())

    # Zero cross-split (X, y) fingerprint leakage
    split_fps: dict[str, set[tuple[bytes, bytes]]] = {}
    for split_name, indices in split_indices.items():
        split_fps[split_name] = {(X[i].tobytes(), y[i].tobytes()) for i in indices}
    assert split_fps["train"].isdisjoint(split_fps["val"])
    assert split_fps["train"].isdisjoint(split_fps["test"])
    assert split_fps["val"].isdisjoint(split_fps["test"])


def test_v2_2_model_contract_determinism_presets_and_non_mutation() -> None:
    model = _load_v2_2_model()
    assert sum(p.numel() for p in model.parameters()) == 77121

    cs = CityState()
    before_grid = deepcopy(cs.grid)
    ref_grid = city_state_to_reference_grid(cs)
    lake_mask = np.array([[cell["tile_type"] == "lake" for cell in row] for row in ref_grid], dtype=bool)

    for rain in (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
        x_np = encode_city_v2_1(ref_grid, rain)
        assert x_np.shape == (11, 15, 15)
        assert x_np.dtype == np.float32
        assert np.all(x_np[5] == 0.0)

        xt = torch.from_numpy(x_np).unsqueeze(0)
        with torch.no_grad():
            p1 = model(xt).squeeze().cpu().numpy()
            p2 = model(xt).squeeze().cpu().numpy()
        assert p1.shape == (15, 15)
        assert np.allclose(p1, p2, atol=0.0)
        assert np.all(np.isfinite(p1))
        assert np.all(p1 >= 0.0)
        assert np.all(p1[lake_mask] == 0.0)

        if rain == 0.0:
            # Zero rainfall gate produces near-zero / zero depth (production applies rain == 0 -> 0)
            assert float(p1.max()) < 0.05
        elif rain in (100.0, 145.0, 195.0):
            # Canonical Navapur has zero flooded cells under numerical simulator and V2.2
            sim = run_flood_simulation(cs, rainfall_mm=rain, steps=12)
            assert int(np.sum(sim["final_depth_grid_m"][~lake_mask] >= FLOOD_THRESHOLD_M)) == 0
            assert int(np.sum(p1[~lake_mask] >= FLOOD_THRESHOLD_M)) == 0

    assert cs.grid == before_grid


def test_v2_2_exact_relocation_invariance_and_onnx_parity() -> None:
    model = _load_v2_2_model()
    cs = CityState()
    interventions_cfg = load_interventions_config()
    reloc_spec = next(spec for spec in interventions_cfg if spec.id == "relocate_residents")

    res_row, res_col = next(
        (r, c)
        for r in range(15)
        for c in range(15)
        if cs.grid[r][c].tile_type == "residential" and not cs.grid[r][c].residents_relocated
    )
    cs_reloc = deepcopy(cs)
    ok, _ = apply_tile_intervention(cs_reloc, res_row, res_col, reloc_spec)
    assert ok is True

    x_base = encode_city_v2_1(city_state_to_reference_grid(cs), 195.0)
    x_reloc = encode_city_v2_1(city_state_to_reference_grid(cs_reloc), 195.0)
    assert np.array_equal(x_base, x_reloc)

    with torch.no_grad():
        pred_base = model(torch.from_numpy(x_base).unsqueeze(0)).squeeze().cpu().numpy()
        pred_reloc = model(torch.from_numpy(x_reloc).unsqueeze(0)).squeeze().cpu().numpy()
    assert np.array_equal(pred_base, pred_reloc)

    # ONNX checker & parity check
    onnx_path = DEFAULT_MODELS_V2_2_DIR / "flood_cnn_v2_2.onnx"
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    ort_out = sess.run(None, {iname: np.ascontiguousarray(x_base[None, ...])})[0][0, 0]
    assert np.all(np.isfinite(ort_out))
    assert np.all(ort_out >= 0.0)
    assert float(np.abs(ort_out - pred_base).max()) < 1e-4


def test_v2_2_held_out_test_non_regression_against_general_v2_1() -> None:
    report = json.loads((DEFAULT_RUN_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    v21_test = report["held_out_test_evaluation"]["general_v2_1"]
    v22_test = report["held_out_test_evaluation"]["selected_v2_2"]

    assert v22_test["mae_mm"] < v21_test["mae_mm"]
    assert v22_test["rmse_mm"] < v21_test["rmse_mm"]
    assert v22_test["f1"] > v21_test["f1"]
    assert v22_test["iou"] > v21_test["iou"]
    assert v22_test["low_rainfall_and_presets"]["all_gt0_le200mm"]["fp"] == 0
    assert v22_test["by_intervention"]["relocate_residents"]["max_relocation_pred_diff_m"] == 0.0
