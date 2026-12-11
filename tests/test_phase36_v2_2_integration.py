"""Phase 3.6 tests for controlled V2.2 predictor router, UI selector, and simulator authority."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import numpy as np
import pygame
import pytest

from ai.inference import validate_prediction_output
from ai.predictor_router import (
    MODEL_MODE_SIMULATOR,
    MODEL_MODE_V2_1,
    MODEL_MODE_V2_2,
    VALID_MODEL_MODES,
    clear_router_cache,
    compare_model_with_simulator,
    get_configured_model_mode,
    is_model_loaded,
    predict_with_model_mode,
    validate_model_mode,
)
from game.game_state import CityState
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
import game.settings as settings
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)
from simulation.flood_engine import run_flood_simulation


PRESERVED_SHA256 = {
    Path("ai/models/v2_1/flood_cnn_v2_1_best.pth"): "e86905286ef63153a14808f0ed070a9819b7380147ccfeb72caa3339ce651582",
    Path("ai/models/v2_1/flood_cnn_v2_1.onnx"): "4868e3a22235ddba9632a7ba4fd1285585ced8b923e2155f366a9afe028ea20e",
    Path("ai/models/v2_1/flood_cnn_v2_1.xml"): "862d6f820b040a18d9e8b99624469bd3c0efc909d1ce76237bf6368daf6d97b5",
    Path("ai/models/v2_1/flood_cnn_v2_1.bin"): "11895624e07862cb7825aea7ab510e32880c9b8fd97af1b54c707714aa729cd5",
    Path("ai/models/v2_2/flood_cnn_v2_2_best.pth"): "9f966923fb2d45554be8eca814105f10a8ca9123d55a7b5b9d0498fc50c9d163",
    Path("ai/models/v2_2/flood_cnn_v2_2.onnx"): "eb1a4874e71538d0c918920c2c51a0e2d9339e91ba486b4a9875e95b38c6c46d",
    Path("data/navapur_v1/navapur_dataset_pilot.npz"): "6cb1e6588c2588b5eddf6c7d712b4740d7d5348ce0ef4eceedaccb546a493123",
    Path("data/navapur_v1/navapur_dataset_pilot.json"): "21a6e61a7ad5943a32249ca43237fdd5b774373731d2156a75600dd801841737",
    Path("data/navapur_v2_2_challenge/navapur_challenge_dataset.npz"): "667f6f342744b7e4c6a0f0cb7398f8c3fd7a8db208adbeb8d021fede5b0fc26c",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_env_configuration_and_lazy_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_router_cache()
    assert is_model_loaded(MODEL_MODE_V2_1) is False
    assert is_model_loaded(MODEL_MODE_V2_2) is False

    monkeypatch.delenv("FLOODLINE_MODEL", raising=False)
    assert get_configured_model_mode() == MODEL_MODE_SIMULATOR

    for mode in VALID_MODEL_MODES:
        monkeypatch.setenv("FLOODLINE_MODEL", mode)
        assert get_configured_model_mode(strict=True) == mode

    monkeypatch.setenv("FLOODLINE_MODEL", "invalid_model_name")
    assert get_configured_model_mode(strict=False) == MODEL_MODE_SIMULATOR
    with pytest.raises(ValueError):
        validate_model_mode("invalid_model_name")

    # Running simulator must keep both CNN runners unloaded
    cs = CityState()
    res_sim = predict_with_model_mode(cs, 145.0, mode=MODEL_MODE_SIMULATOR)
    assert res_sim["source"] == "NUMERICAL_SIMULATOR_V1"
    assert is_model_loaded(MODEL_MODE_V2_1) is False
    assert is_model_loaded(MODEL_MODE_V2_2) is False

    # Running V2.2 lazily loads ONLY V2.2
    res_v22 = predict_with_model_mode(cs, 145.0, mode=MODEL_MODE_V2_2)
    assert res_v22["source"] == "ONNX_V2_2"
    assert res_v22["runtime_backend"] == "ONNX_RUNTIME"
    assert is_model_loaded(MODEL_MODE_V2_2) is True
    assert is_model_loaded(MODEL_MODE_V2_1) is False


def test_all_three_modes_validation_relocation_invariance_and_non_mutation() -> None:
    cs = CityState()
    before_grid = deepcopy(cs.grid)
    before_rev = cs.revision
    before_budget = cs.budget_lakhs
    before_rain = cs.rainfall_mm
    water_mask = np.array([[t.tile_type == "water" for t in row] for row in cs.grid], dtype=bool)

    for mode, expected_source in (
        (MODEL_MODE_SIMULATOR, "NUMERICAL_SIMULATOR_V1"),
        (MODEL_MODE_V2_1, "ONNX_V2_1"),
        (MODEL_MODE_V2_2, "ONNX_V2_2"),
    ):
        for rain in (0.0, 145.0, 300.0):
            pred = predict_with_model_mode(cs, rain, mode=mode)
            ok, reason = validate_prediction_output(pred, grid_size=15)
            assert ok, reason
            assert pred["source"] == expected_source
            assert pred["is_demo"] is False
            assert pred["fallback_used"] is False
            depth = pred["depth_grid_m"]
            assert depth.shape == (15, 15)
            assert depth.dtype == np.float32
            assert np.all(np.isfinite(depth))
            assert np.all(depth >= 0.0)
            assert np.all(depth[water_mask] == 0.0)
            if rain == 0.0:
                assert float(depth.max()) == 0.0

    # No CityState mutation
    assert cs.grid == before_grid
    assert cs.revision == before_rev
    assert cs.budget_lakhs == before_budget
    assert cs.rainfall_mm == before_rain

    # Exact relocation invariance across simulator, V2.1, and V2.2
    specs = {s.id: s for s in load_interventions_config()}
    cs_reloc = deepcopy(cs)
    res_tile = next(t for row in cs_reloc.grid for t in row if t.tile_type == "residential" and not t.residents_relocated)
    assert apply_tile_intervention(cs_reloc, res_tile.row, res_tile.col, specs["relocate_residents"])[0]
    for mode in VALID_MODEL_MODES:
        p0 = predict_with_model_mode(cs, 195.0, mode=mode)["depth_grid_m"]
        p1 = predict_with_model_mode(cs_reloc, 195.0, mode=mode)["depth_grid_m"]
        assert np.array_equal(p0, p1), f"Relocation changed depth for mode={mode}"


def test_missing_corrupted_artifacts_and_pytorch_fallback(tmp_path: Path) -> None:
    clear_router_cache()
    cs = CityState()

    # 1. Missing ONNX falls back to compatible PyTorch V2.2 checkpoint
    pt_only = predict_with_model_mode(
        cs,
        145.0,
        mode=MODEL_MODE_V2_2,
        onnx_path=tmp_path / "missing.onnx",
        pth_path=Path("ai/models/v2_2/flood_cnn_v2_2_best.pth"),
    )
    assert pt_only["source"] == "PYTORCH_V2_2"
    assert pt_only["runtime_backend"] == "PYTORCH_CPU"
    assert pt_only["fallback_used"] is False

    # 2. Both missing -> explicit simulator fallback without crashing or faking CNN source
    missing_both = predict_with_model_mode(
        cs,
        145.0,
        mode=MODEL_MODE_V2_2,
        onnx_path=tmp_path / "missing.onnx",
        pth_path=tmp_path / "missing.pth",
    )
    assert missing_both["source"] == "NUMERICAL_SIMULATOR_V1"
    assert missing_both["fallback_used"] is True
    assert missing_both["requested_mode"] == MODEL_MODE_V2_2
    assert "unavailable" in (missing_both["fallback_reason"] or "").lower()

    # 3. Corrupted ONNX + corrupted PyTorch -> explicit simulator fallback
    bad_onnx = tmp_path / "corrupt.onnx"
    bad_pth = tmp_path / "corrupt.pth"
    bad_onnx.write_bytes(b"corrupted_onnx")
    bad_pth.write_bytes(b"corrupted_pth")
    corrupt_res = predict_with_model_mode(
        cs,
        145.0,
        mode=MODEL_MODE_V2_2,
        onnx_path=bad_onnx,
        pth_path=bad_pth,
    )
    assert corrupt_res["source"] == "NUMERICAL_SIMULATOR_V1"
    assert corrupt_res["fallback_used"] is True
    assert "Navapur CNN V2.2" in (corrupt_res["fallback_reason"] or "")

    with pytest.raises(RuntimeError):
        predict_with_model_mode(
            cs,
            145.0,
            mode=MODEL_MODE_V2_2,
            onnx_path=bad_onnx,
            pth_path=bad_pth,
            fallback_on_error=False,
        )


def test_ui_selector_what_if_authority_and_save_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import game.game_state as gs_mod

    save_path = tmp_path / "phase36_save.json"
    monkeypatch.setattr(settings, "SAVE_FILE", save_path)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", save_path)
    monkeypatch.delenv("FLOODLINE_MODEL", raising=False)

    game = FloodlineGame(headless=True)
    try:
        assert game.get_model_mode() == MODEL_MODE_SIMULATOR
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()

        # Apply one clean drain intervention
        drain = next(t for row in game.city_state.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
        game.city_state.selected_tile = (drain.row, drain.col)
        ok, _ = game.interventions_panel.trigger_intervention(0)
        assert ok

        snap_budget = game.city_state.budget_lakhs
        snap_rain = game.city_state.rainfall_mm
        snap_hist = deepcopy(game.city_state.intervention_history)
        snap_rev = game.city_state.revision

        # Default Intelligence Centre starts on Numerical Simulator
        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen
        assert intel.model_mode == MODEL_MODE_SIMULATOR
        assert intel.prediction["source"] == "NUMERICAL_SIMULATOR_V1"
        game.update(0.016)
        game.draw()

        # Toggle to V2.2 and V2.1 via UI selector buttons cleanly without mutating CityState
        intel.btn_mode_v2_2.on_click()
        assert game.get_model_mode() == MODEL_MODE_V2_2
        assert intel.prediction["source"] == "ONNX_V2_2"
        assert intel.simulator_prediction["source"] == "NUMERICAL_SIMULATOR_V1"
        assert intel.model_comparison is not None
        game.update(0.016)
        game.draw()

        intel.btn_mode_v2_1.on_click()
        assert game.get_model_mode() == MODEL_MODE_V2_1
        assert intel.prediction["source"] == "ONNX_V2_1"
        game.update(0.016)
        game.draw()

        # Switch back to V2.2 and visit What-If: verify both V2.2 and Simulator reference available
        intel.btn_mode_v2_2.on_click()
        game.switch_screen(SCREEN_WHAT_IF)
        wf = game.what_if_screen
        assert wf.model_mode == MODEL_MODE_V2_2
        assert wf.current_pred["source"] == "ONNX_V2_2"
        assert wf.sim_current_pred["source"] == "NUMERICAL_SIMULATOR_V1"
        assert wf.sim_comparison is not None
        game.update(0.016)
        game.draw()

        # Switching models must never mutate CityState
        assert game.city_state.budget_lakhs == snap_budget
        assert game.city_state.rainfall_mm == snap_rain
        assert game.city_state.intervention_history == snap_hist
        assert game.city_state.revision == snap_rev

        # Save mission while V2.2 is selected; save schema unchanged
        game.save_mission()
        assert save_path.exists()
        saved_json = save_path.read_text(encoding="utf-8")
        assert "v2_2_navapur" not in saved_json

        # Storm & Results MUST remain authoritative numerical simulator even while V2.2 is active
        expected_sim = run_flood_simulation(game.city_state, rainfall_mm=game.city_state.rainfall_mm, steps=12)
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        assert game.storm_screen.sim_data["source"] == "NUMERICAL_SIMULATOR_V1"
        for _ in range(30):
            game.update(0.4)
        assert game.storm_screen.is_complete is True
        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
        game.update(0.016)
        game.draw()
        assert game.results_screen._get_summary() == expected_sim["summary"]
    finally:
        clear_font_cache()
        pygame.quit()

    # Verify FLOODLINE_MODEL env var cleanly initializes FloodlineGame in V2.2 mode
    monkeypatch.setenv("FLOODLINE_MODEL", MODEL_MODE_V2_2)
    game_env = FloodlineGame(headless=True)
    try:
        assert game_env.get_model_mode() == MODEL_MODE_V2_2
        assert game_env.intelligence_screen.model_mode == MODEL_MODE_V2_2
        assert game_env.intelligence_screen.prediction["source"] == "ONNX_V2_2"
        assert game_env.what_if_screen.model_mode == MODEL_MODE_V2_2
        assert game_env.what_if_screen.current_pred["source"] == "ONNX_V2_2"
    finally:
        clear_font_cache()
        pygame.quit()


def test_preserved_artifacts_checksums_and_no_placeholder_ir() -> None:
    for path, expected in PRESERVED_SHA256.items():
        assert path.exists(), f"Missing preserved file: {path}"
        assert _sha256(path) == expected, f"Checksum changed for preserved artifact: {path}"
    assert not Path("ai/models/v2_2/flood_cnn_v2_2.xml").exists()
    assert not Path("ai/models/v2_2/flood_cnn_v2_2.bin").exists()
