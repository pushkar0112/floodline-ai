"""Tests for Phase 3 CNN V2.1 artifacts, encoder, predictor contract, and Navapur validation."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import onnx
import pytest
import torch

from ai.encoding_v2_1 import CHANNELS_V2_1, encode_city_v2_1
from ai.flood_cnn_v2_1 import FloodCNNv2_1
from ai.flood_predictor_v2_1 import (
    DEFAULT_ONNX_V2_1_PATH,
    DEFAULT_OV_V2_1_PATH,
    DEFAULT_PTH_V2_1_PATH,
    FloodPredictorV2_1,
    predict_flood_depth_v2_1,
)
from ai.inference import MODEL_FEATURE_CHANNELS, predict_flood_depth, validate_prediction_output
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation
from simulation.schema_adapter import city_state_to_reference_grid

EXPECTED_SHA256 = {
    "flood_cnn_v2_1_best.pth": "e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582",
    "flood_cnn_v2_1.onnx": "4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e",
    "flood_cnn_v2_1.xml": "862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5",
    "flood_cnn_v2_1.bin": "11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5",
}
NAVAPUR_RAINFALLS = (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v2_1_artifact_integrity_and_checkpoint_loading() -> None:
    artifacts_dir = DEFAULT_PTH_V2_1_PATH.parent
    for filename, expected_digest in EXPECTED_SHA256.items():
        file_path = artifacts_dir / filename
        assert file_path.exists(), f"Missing artifact: {file_path}"
        assert _sha256(file_path) == expected_digest

    model = FloodCNNv2_1()
    state = torch.load(DEFAULT_PTH_V2_1_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == 77_121

    onnx_model = onnx.load(str(DEFAULT_ONNX_V2_1_PATH))
    onnx.checker.check_model(onnx_model)


def test_11_channel_encoder_and_adapter_compatibility_and_dry_guard() -> None:
    cs = CityState()
    ref_grid = city_state_to_reference_grid(cs)
    encoded = encode_city_v2_1(ref_grid, 300.0)

    assert len(CHANNELS_V2_1) == 11
    assert encoded.shape == (11, 15, 15)
    assert encoded.dtype == np.float32
    assert np.isfinite(encoded).all()
    assert float(encoded.min()) >= 0.0
    assert float(encoded.max()) <= 1.0
    assert np.all(encoded[5] == 0.0)
    assert np.allclose(encoded[9], 300.0 / 1000.0)

    # Channel 6 matches Navapur water tiles and channel 10 matches adapted permeability
    for r in range(15):
        for c in range(15):
            is_water = 1.0 if cs.grid[r][c].tile_type == "water" else 0.0
            assert encoded[6, r, c] == is_water
            assert encoded[10, r, c] == pytest.approx(ref_grid[r][c]["surface_permeability"])

    # Dry-state guard rejects wet initial cities
    cs_wet = CityState()
    cs_wet.grid[5][5].water_depth_m = 0.25
    with pytest.raises(ValueError, match="dry initial"):
        encode_city_v2_1(city_state_to_reference_grid(cs_wet), 145.0)

    # Out-of-range rainfall rejected without clipping
    with pytest.raises(ValueError):
        encode_city_v2_1(ref_grid, 1200.0)


def test_v2_1_contract_legacy_isolation_and_backend_parity() -> None:
    # Legacy ai/inference.py 10-channel contract remains untouched
    assert MODEL_FEATURE_CHANNELS == 10
    cs = CityState()
    before = deepcopy(cs.to_dict())
    legacy_pred = predict_flood_depth(cs, 145.0)
    assert legacy_pred["is_demo"] is True

    # OpenVINO runtime check: works if installed, else fails explicitly without spoofing
    has_ov = importlib.util.find_spec("openvino") is not None
    if has_ov:
        pred_ov = predict_flood_depth_v2_1(cs, 300.0, backend="openvino")
        ok, msg = validate_prediction_output(pred_ov, grid_size=15)
        assert ok, msg
        assert pred_ov["source"] == "OPENVINO_V2_1"
        assert pred_ov["is_demo"] is False
    else:
        with pytest.raises(ImportError, match="OpenVINO"):
            FloodPredictorV2_1(model_path=DEFAULT_OV_V2_1_PATH, backend="openvino")

    # ONNX and PyTorch V2.1 backends conform to Main contract and agree numerically
    p_onnx = FloodPredictorV2_1(backend="onnx")
    p_pt = FloodPredictorV2_1(backend="pytorch")
    for rain in NAVAPUR_RAINFALLS:
        out_onnx = p_onnx.predict(cs, rain)
        out_pt = p_pt.predict(cs, rain)
        ok, msg = validate_prediction_output(out_onnx, grid_size=15)
        assert ok, msg
        assert out_onnx["is_demo"] is False
        assert out_onnx["source"] == "ONNX_V2_1"
        assert out_pt["source"] == "PYTORCH_V2_1"
        assert np.allclose(out_onnx["depth_grid_m"], out_pt["depth_grid_m"], atol=1e-5, rtol=0.0)

        # Water cells remain zero and rainfall=0 produces exact zeros
        for r in range(15):
            for c in range(15):
                if cs.grid[r][c].tile_type == "water":
                    assert float(out_onnx["depth_grid_m"][r, c]) == 0.0
        if rain == 0.0:
            assert np.all(out_onnx["depth_grid_m"] == 0.0)

    assert cs.to_dict() == before


def test_v2_1_relocation_invariance_and_navapur_simulator_comparison() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    backend = "openvino" if importlib.util.find_spec("openvino") is not None else "onnx"
    predictor = FloodPredictorV2_1(backend=backend)

    # 1. Exact hydrological relocation invariance + reduced exposed population in summary
    cs_base = CityState()
    cs_reloc = CityState()
    house = next(t for row in cs_reloc.grid[10:] for t in row if t.tile_type == "residential")
    assert apply_tile_intervention(cs_reloc, house.row, house.col, specs["relocate_residents"])[0]

    for rain in (145.0, 300.0, 600.0):
        pred_b = predictor.predict(cs_base, rain)
        pred_r = predictor.predict(cs_reloc, rain)
        assert np.array_equal(pred_b["depth_grid_m"], pred_r["depth_grid_m"])
        assert np.array_equal(pred_b["risk_grid"], pred_r["risk_grid"])
        if float(pred_b["depth_grid_m"][house.row, house.col]) >= FLOOD_THRESHOLD_M:
            assert pred_r["summary"]["affected_population"] < pred_b["summary"]["affected_population"]

    # 2. Structural interventions show expected local depth reduction on Navapur
    for rain in (300.0, 450.0):
        pred_b_grid = predictor.predict(cs_base, rain)["depth_grid_m"]

        cs_d = CityState()
        td = next(t for row in cs_d.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
        apply_tile_intervention(cs_d, td.row, td.col, specs["clean_drains"])
        assert float(predictor.predict(cs_d, rain)["depth_grid_m"][td.row, td.col]) < float(pred_b_grid[td.row, td.col])

        cs_p = CityState()
        tp = next(t for row in cs_p.grid[10:] for t in row if t.tile_type == "empty")
        apply_tile_intervention(cs_p, tp.row, tp.col, specs["build_retention_pond"])
        assert float(predictor.predict(cs_p, rain)["depth_grid_m"][tp.row, tp.col]) < float(pred_b_grid[tp.row, tp.col])

        cs_rd = CityState()
        tr = cs_rd.grid[11][6]
        apply_tile_intervention(cs_rd, tr.row, tr.col, specs["raise_road"])
        assert float(predictor.predict(cs_rd, rain)["depth_grid_m"][tr.row, tr.col]) < float(pred_b_grid[tr.row, tr.col])

    # 3. Navapur 7-rainfall simulator comparison & extreme-storm agreement
    land_mask = np.array([[t.tile_type != "water" for t in row] for row in cs_base.grid], dtype=bool)
    for rain in NAVAPUR_RAINFALLS:
        sim_depth = run_flood_simulation(cs_base, rain, steps=12)["final_depth_grid_m"]
        pred_depth = predictor.predict(cs_base, rain)["depth_grid_m"]
        assert pred_depth.shape == (15, 15)
        if rain == 0.0:
            assert np.array_equal(pred_depth, sim_depth)
        if rain >= 450.0:
            p_bin = pred_depth[land_mask] >= FLOOD_THRESHOLD_M
            s_bin = sim_depth[land_mask] >= FLOOD_THRESHOLD_M
            tp = int(np.logical_and(p_bin, s_bin).sum())
            fp = int(np.logical_and(p_bin, ~s_bin).sum())
            fn = int(np.logical_and(~p_bin, s_bin).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn)
            assert f1 >= 0.80
