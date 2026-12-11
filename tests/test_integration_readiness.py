"""Phase 11: AI (Intel OpenVINO/ONNX) and Flood Engine integration readiness tests."""

from pathlib import Path
import subprocess
import sys
import numpy as np
import pygame

import ai.inference as ai_inf
from game.game_state import CityState
from game.intelligence_centre import IntelligenceCentreScreen
from game.results_screen import ResultsScreen
from game.settings import WINDOW_HEIGHT, WINDOW_WIDTH, clear_font_cache
from game.storm_screen import StormSimulationScreen
from game.ui_components import ToastManager
from game.what_if_screen import WhatIfComparisonScreen
import game.storm_screen as storm_mod
from simulation.flood_engine import normalize_simulation_output


def test_feature_tensor_contract_shape_dtype_and_ranges() -> None:
    cs = CityState()
    tensor = ai_inf.build_model_input_tensor(cs, rainfall_mm=145.0)
    assert tensor.shape == (1, ai_inf.MODEL_FEATURE_CHANNELS, 15, 15)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


def test_valid_openvino_model_output_switches_to_real_mode(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "flood_model.xml"
    model_file.write_text("<net name='stub'/>", encoding="utf-8")

    fake_depth = np.full((1, 1, 15, 15), 0.62, dtype=np.float32)
    fake_risk = np.full((1, 1, 15, 15), 0.50, dtype=np.float32)

    class _FakeCompiledModel:
        def __call__(self, inputs):
            assert inputs[0].shape == (1, 10, 15, 15)
            return [fake_depth, fake_risk]

    monkeypatch.setattr(ai_inf, "_load_compiled_openvino_model", lambda path: _FakeCompiledModel())

    cs = CityState()
    pred = ai_inf.predict_flood_depth(cs, rainfall_mm=145.0, model_path=model_file)
    ok, reason = ai_inf.validate_prediction_output(pred, grid_size=15)
    assert ok, reason
    assert pred["is_demo"] is False
    assert pred["source"] == "OPENVINO_MODEL"
    assert pred["fallback_reason"] is None
    assert np.allclose(pred["depth_grid_m"], 0.62, atol=1e-4)
    assert np.allclose(pred["risk_grid"], 0.50, atol=1e-4)


def test_missing_model_falls_back_safely_to_demo(tmp_path: Path) -> None:
    cs = CityState()
    missing_path = tmp_path / "does_not_exist.xml"
    pred = ai_inf.predict_flood_depth(cs, rainfall_mm=145.0, model_path=missing_path)
    ok, reason = ai_inf.validate_prediction_output(pred, grid_size=15)
    assert ok, reason
    assert pred["is_demo"] is True
    assert pred["source"] == "DEMO_PLACEHOLDER"
    assert "not found" in (pred["fallback_reason"] or "").lower()


def test_invalid_model_output_triggers_safe_demo_fallback(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "bad_model.xml"
    model_file.write_text("<net/>", encoding="utf-8")
    cs = CityState()

    # Case A: wrong shape
    monkeypatch.setattr(
        ai_inf,
        "_load_compiled_openvino_model",
        lambda path: (lambda inputs: [np.zeros((1, 4, 4), dtype=np.float32)]),
    )
    pred_shape = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
    assert pred_shape["is_demo"] is True
    assert "shape" in (pred_shape["fallback_reason"] or "").lower()

    # Case B: NaN output
    nan_arr = np.full((1, 15, 15), np.nan, dtype=np.float32)
    monkeypatch.setattr(
        ai_inf,
        "_load_compiled_openvino_model",
        lambda path: (lambda inputs: [nan_arr]),
    )
    pred_nan = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
    assert pred_nan["is_demo"] is True
    assert "non-finite" in (pred_nan["fallback_reason"] or "").lower()

    # Case C: negative depth
    neg_arr = np.full((1, 15, 15), -1.2, dtype=np.float32)
    monkeypatch.setattr(
        ai_inf,
        "_load_compiled_openvino_model",
        lambda path: (lambda inputs: [neg_arr]),
    )
    pred_neg = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
    assert pred_neg["is_demo"] is True
    assert "negative" in (pred_neg["fallback_reason"] or "").lower()

    # Direct validator checks
    assert ai_inf.validate_prediction_output({"source": "X"})[0] is False


def test_openvino_runtime_or_inference_failure_falls_back_cleanly(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "runtime_fail.onnx"
    model_file.write_bytes(b"onnx")
    cs = CityState()

    # Missing openvino package
    def _raise_import(path):
        raise ImportError("No module named 'openvino'")

    monkeypatch.setattr(ai_inf, "_load_compiled_openvino_model", _raise_import)
    pred_imp = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
    assert pred_imp["is_demo"] is True
    assert "openvino" in (pred_imp["fallback_reason"] or "").lower()

    # Runtime exception during inference
    def _broken_compiled(inputs):
        raise RuntimeError("CPU plugin execution failed")

    monkeypatch.setattr(ai_inf, "_load_compiled_openvino_model", lambda path: _broken_compiled)
    pred_rt = ai_inf.predict_flood_depth(cs, 145.0, model_path=model_file)
    assert pred_rt["is_demo"] is True
    assert "execution failed" in (pred_rt["fallback_reason"] or "").lower()


def test_missing_simulation_fields_are_normalized_and_ui_independent() -> None:
    cs = CityState()

    # Empty dict
    norm_empty = normalize_simulation_output({}, cs, rainfall_mm=130.0, steps=6)
    assert len(norm_empty["frames"]) == 6
    assert norm_empty["final_depth_grid_m"].shape == (15, 15)
    assert "flooded_tiles" in norm_empty["summary"]
    assert set(norm_empty["summary"]["district_metrics"].keys()) == {"NORTH", "CENTRAL", "SOUTH"}

    # Partial dict with only final_depth_grid_m and incomplete summary
    partial_grid = np.full((15, 15), 0.55, dtype=np.float32)
    norm_partial = normalize_simulation_output(
        {
            "source": "FLOOD_ENGINE_V1",
            "is_demo": False,
            "final_depth_grid_m": partial_grid,
            "summary": {"flooded_tiles": 99},
        },
        cs,
        rainfall_mm=145.0,
        steps=4,
    )
    assert norm_partial["is_demo"] is False
    assert norm_partial["source"] == "FLOOD_ENGINE_V1"
    assert len(norm_partial["frames"]) == 4
    assert norm_partial["summary"]["flooded_tiles"] == 99
    assert "resilience_score" in norm_partial["summary"]

    # Confirm simulation.flood_engine imports cleanly without pygame loaded
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, simulation.flood_engine; assert 'pygame' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_screens_compatible_with_real_mode_and_partial_simulation(monkeypatch) -> None:
    pygame.init()
    clear_font_cache()
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        cs = CityState()
        toast = ToastManager()

        real_pred = {
            "source": "OPENVINO_MODEL",
            "is_demo": False,
            "model_name": "Intel OpenVINO (flood_model.xml)",
            "fallback_reason": None,
            "rainfall_mm": 145.0,
            "depth_grid_m": np.full((15, 15), 0.35, dtype=np.float32),
            "risk_grid": np.full((15, 15), 0.28, dtype=np.float32),
            "district_risks": {
                "NORTH": {"risk_score": 0.2, "level": "LOW", "mean_depth_m": 0.2, "max_depth_m": 0.35},
                "CENTRAL": {"risk_score": 0.28, "level": "MODERATE", "mean_depth_m": 0.3, "max_depth_m": 0.35},
                "SOUTH": {"risk_score": 0.35, "level": "MODERATE", "mean_depth_m": 0.35, "max_depth_m": 0.35},
            },
            "vulnerable_locations": [],
            "recommendations": ["Model verified: Maintain drainage readiness."],
        }

        intel = IntelligenceCentreScreen(cs, toast, lambda _: None)
        intel.prediction = real_pred
        intel.draw(surface)

        what_if = WhatIfComparisonScreen(cs, toast, lambda _: None)
        what_if.baseline_pred = real_pred
        what_if.current_pred = real_pred
        what_if.draw(surface)

        # Partial external simulation returned to StormSimulationScreen -> ResultsScreen
        monkeypatch.setattr(
            storm_mod,
            "run_flood_simulation",
            lambda state, rainfall_mm, steps=12: {
                "source": "FLOOD_ENGINE_V1",
                "is_demo": False,
                "final_depth_grid_m": np.full((15, 15), 0.5, dtype=np.float32),
            },
        )
        storm = StormSimulationScreen(cs, toast, lambda _: None)
        storm.start_storm()
        assert storm.sim_data["is_demo"] is False
        for _ in range(25):
            storm.update(0.4)
        assert storm.is_complete is True
        storm.draw(surface)

        storm._go_to_results()
        results = ResultsScreen(cs, lambda: None, lambda _: None)
        results.draw(surface)
    finally:
        clear_font_cache()
        pygame.quit()
