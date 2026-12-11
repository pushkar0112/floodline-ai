"""Phase 3.7 comprehensive E2E QA regression suite across all modes, screens, saves, and failure states."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import pygame
import pytest

import ai.predictor_router as router_mod
from ai.predictor_router import (
    MODEL_MODE_SIMULATOR,
    MODEL_MODE_V2_1,
    MODEL_MODE_V2_2,
    clear_router_cache,
    predict_with_model_mode,
)
from game.game_state import CityState
from game.intelligence_centre import build_commissioner_advisor_notes
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
import game.settings as settings
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_MENU,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)
from game.what_if_screen import compute_what_if_comparison


def _snapshot_city_state(cs: CityState) -> dict:
    return {
        "budget_lakhs": cs.budget_lakhs,
        "rainfall_mm": cs.rainfall_mm,
        "revision": cs.revision,
        "selected_tile": cs.selected_tile,
        "intervention_history": deepcopy(cs.intervention_history),
        "baseline_grid_snapshot": deepcopy(cs.baseline_grid_snapshot),
        "grid": [[t.to_dict() for t in row] for row in cs.grid],
    }


def _click_button(screen_obj, btn) -> None:
    pos = btn.rect.center
    screen_obj.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"pos": pos, "button": 1}))
    screen_obj.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"pos": pos, "button": 1}))


def test_mac_ui_mouse_clicks_advisor_and_no_stale_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLOODLINE_MODEL", raising=False)
    clear_router_cache()
    game = FloodlineGame(headless=True)
    try:
        assert game.current_screen_id == SCREEN_MENU
        assert game.get_model_mode() == MODEL_MODE_SIMULATOR

        game.start_new_mission()
        assert game.current_screen_id == SCREEN_PREPARATION
        game.prep_screen.dismiss_briefing()

        # Apply an eligible South drain clean before entering Intelligence
        drain = next(t for row in game.city_state.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
        game.city_state.selected_tile = (drain.row, drain.col)
        ok, _ = game.interventions_panel.trigger_intervention(0)
        assert ok

        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen
        assert intel.prediction["source"] == "NUMERICAL_SIMULATOR_V1"

        # Test genuine mouse-click events on all 3 model-selector buttons and verify instant refresh
        _click_button(intel, intel.btn_mode_v2_2)
        assert game.get_model_mode() == MODEL_MODE_V2_2
        assert intel.prediction["source"] == "ONNX_V2_2"
        assert intel.model_comparison is not None
        assert len(build_commissioner_advisor_notes(game.city_state, intel.prediction)) == 3
        game.update(0.016)
        game.draw()

        _click_button(intel, intel.btn_mode_v2_1)
        assert game.get_model_mode() == MODEL_MODE_V2_1
        assert intel.prediction["source"] == "ONNX_V2_1"
        game.update(0.016)
        game.draw()

        # What-If must sync immediately to active mode and rainfall without calling update first
        _click_button(intel, intel.btn_extreme)  # 195 mm
        _click_button(intel, intel.btn_mode_v2_2)
        game.switch_screen(SCREEN_WHAT_IF)
        wf = game.what_if_screen
        assert wf.model_mode == MODEL_MODE_V2_2
        assert wf.current_pred["source"] == "ONNX_V2_2"
        assert wf.current_pred["rainfall_mm"] == 195.0
        assert wf.sim_current_pred["source"] == "NUMERICAL_SIMULATOR_V1"
        assert wf.sim_current_pred["rainfall_mm"] == 195.0
        game.update(0.016)
        game.draw()

        # Switch back to Simulator -> What-If updates immediately
        game.switch_screen(SCREEN_INTELLIGENCE)
        _click_button(intel, intel.btn_mode_simulator)
        game.switch_screen(SCREEN_WHAT_IF)
        assert wf.model_mode == MODEL_MODE_SIMULATOR
        assert wf.current_pred["source"] == "NUMERICAL_SIMULATOR_V1"
        assert wf.sim_comparison is None
        game.update(0.016)
        game.draw()
    finally:
        clear_font_cache()
        pygame.quit()


def test_state_preservation_across_rapid_model_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLOODLINE_MODEL", raising=False)
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        cs = game.city_state
        # Deploy a mix of interventions to verify every attribute stays intact
        drain = next(t for row in cs.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
        road = next(t for row in cs.grid[10:] for t in row if t.tile_type == "road" and not t.road_raised)
        res = next(t for row in cs.grid[10:] for t in row if t.tile_type == "residential" and not t.residents_relocated)
        for tile, btn_idx in ((drain, 0), (road, 2), (res, 3)):
            cs.selected_tile = (tile.row, tile.col)
            assert game.interventions_panel.trigger_intervention(btn_idx)[0]

        before_snap = _snapshot_city_state(cs)
        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen

        for btn in (
            intel.btn_mode_v2_2,
            intel.btn_mode_v2_1,
            intel.btn_mode_simulator,
            intel.btn_mode_v2_2,
        ):
            _click_button(intel, btn)
            game.switch_screen(SCREEN_WHAT_IF)
            game.update(0.016)
            game.draw()
            assert _snapshot_city_state(cs) == before_snap
            game.switch_screen(SCREEN_INTELLIGENCE)
    finally:
        clear_font_cache()
        pygame.quit()


def test_what_if_multi_rainfall_five_cases_and_sim_invariance() -> None:
    specs = {s.id: s for s in load_interventions_config()}
    cases = [("baseline", CityState())]
    for label, pred_fn, iv_id in (
        ("clean_drains", lambda g: next(t for r in g[10:] for t in r if t.tile_type == "drainage" and t.drain_clogged), "clean_drains"),
        ("retention_pond", lambda g: next(t for r in g[10:] for t in r if t.tile_type == "empty"), "build_retention_pond"),
        ("raise_road", lambda g: next(t for r in g[10:] for t in r if t.tile_type == "road"), "raise_road"),
        ("relocate_residents", lambda g: next(t for r in g[10:] for t in r if t.tile_type == "residential"), "relocate_residents"),
    ):
        c = CityState()
        tile = pred_fn(c.grid)
        assert apply_tile_intervention(c, tile.row, tile.col, specs[iv_id])[0]
        cases.append((label, c))

    for rain in (100.0, 145.0, 195.0, 300.0, 450.0):
        for label, cs_case in cases:
            cs_case.set_rainfall(rain)
            b_dict = cs_case.to_baseline_city_state_dict()
            sim_b = predict_with_model_mode(b_dict, rain, mode=MODEL_MODE_SIMULATOR)
            sim_c = predict_with_model_mode(cs_case, rain, mode=MODEL_MODE_SIMULATOR)
            v21_b = predict_with_model_mode(b_dict, rain, mode=MODEL_MODE_V2_1)
            v21_c = predict_with_model_mode(cs_case, rain, mode=MODEL_MODE_V2_1)
            v22_b = predict_with_model_mode(b_dict, rain, mode=MODEL_MODE_V2_2)
            v22_c = predict_with_model_mode(cs_case, rain, mode=MODEL_MODE_V2_2)

            assert sim_b["source"] == "NUMERICAL_SIMULATOR_V1"
            assert v21_b["source"] == "ONNX_V2_1"
            assert v22_b["source"] == "ONNX_V2_2"
            if rain <= 195.0:
                assert sim_c["flooded_tiles"] == 0
                assert v22_c["flooded_tiles"] == 0
            if label == "relocate_residents":
                assert (sim_b["depth_grid_m"] == sim_c["depth_grid_m"]).all()
                assert (v21_b["depth_grid_m"] == v21_c["depth_grid_m"]).all()
                assert (v22_b["depth_grid_m"] == v22_c["depth_grid_m"]).all()

            comp_v22 = compute_what_if_comparison(cs_case, v22_b, v22_c)
            assert comp_v22["available"] is True
            assert comp_v22["source"] == "ONNX_V2_2"


def test_storm_outcomes_and_save_load_identical_under_all_three_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import game.game_state as gs_mod

    save_path = tmp_path / "qa_mission.json"
    monkeypatch.setattr(settings, "SAVE_FILE", save_path)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", save_path)

    # Create and save one prepared mission at 300 mm while switching & saving under each mode
    saved_payloads: list[dict] = []
    for save_mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
        monkeypatch.setenv("FLOODLINE_MODEL", save_mode)
        g_prep = FloodlineGame(headless=True)
        try:
            g_prep.start_new_mission()
            g_prep.prep_screen.dismiss_briefing()
            g_prep.city_state.set_rainfall(300.0)
            drain = next(t for row in g_prep.city_state.grid[10:] for t in row if t.tile_type == "drainage" and t.drain_clogged)
            empty = next(t for row in g_prep.city_state.grid[10:] for t in row if t.tile_type == "empty")
            for t_obj, idx in ((drain, 0), (empty, 1)):
                g_prep.city_state.selected_tile = (t_obj.row, t_obj.col)
                assert g_prep.interventions_panel.trigger_intervention(idx)[0]
            mode_save = tmp_path / f"save_{save_mode}.json"
            g_prep.city_state.save_to_file(mode_save)
            saved_payloads.append(json.loads(mode_save.read_text(encoding="utf-8")))
        finally:
            clear_font_cache()
            pygame.quit()

    # All 3 saved payloads must match identically and exclude runtime model-mode keys
    assert saved_payloads[0] == saved_payloads[1] == saved_payloads[2]
    assert "model_mode" not in json.dumps(saved_payloads[0])

    # Load identical save under all 3 modes -> Storm & Results outcomes MUST be bit-for-bit identical
    (tmp_path / "qa_mission.json").write_text(json.dumps(saved_payloads[0]), encoding="utf-8")
    outcomes: dict[str, dict] = {}
    for active_mode in (MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2):
        monkeypatch.setenv("FLOODLINE_MODEL", active_mode)
        game = FloodlineGame(headless=True)
        try:
            game.continue_mission()
            assert game.get_model_mode() == active_mode
            assert game.city_state.rainfall_mm == 300.0
            assert len(game.city_state.intervention_history) == 2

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
            outcomes[active_mode] = {
                "summary": deepcopy(game.results_screen._get_summary()),
                "baseline": deepcopy(game.results_screen._baseline_summary),
            }
        finally:
            clear_font_cache()
            pygame.quit()

    assert outcomes[MODEL_MODE_SIMULATOR] == outcomes[MODEL_MODE_V2_1] == outcomes[MODEL_MODE_V2_2]

    # When FLOOLDINE_MODEL is unset on reload, controller cleanly defaults to simulator
    monkeypatch.delenv("FLOODLINE_MODEL", raising=False)
    g_default = FloodlineGame(headless=True)
    try:
        g_default.continue_mission()
        assert g_default.get_model_mode() == MODEL_MODE_SIMULATOR
        assert g_default.city_state.rainfall_mm == 300.0
        assert len(g_default.city_state.intervention_history) == 2
    finally:
        clear_font_cache()
        pygame.quit()


def test_failure_handling_with_corrupt_temp_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_onnx = tmp_path / "broken_v2_2.onnx"
    bad_pth = tmp_path / "broken_v2_2.pth"
    bad_onnx.write_bytes(b"INVALID_ONNX_BYTES")
    bad_pth.write_bytes(b"INVALID_PTH_BYTES")

    monkeypatch.setattr(router_mod, "DEFAULT_V2_2_ONNX", bad_onnx)
    monkeypatch.setattr(router_mod, "DEFAULT_V2_2_PTH", bad_pth)
    monkeypatch.setenv("FLOODLINE_MODEL", MODEL_MODE_V2_2)
    clear_router_cache()

    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen
        assert intel.prediction is not None
        assert intel.prediction["fallback_used"] is True
        assert intel.prediction["requested_mode"] == MODEL_MODE_V2_2
        assert intel.prediction["source"] == "NUMERICAL_SIMULATOR_V1"
        assert "unavailable" in (intel.prediction["fallback_reason"] or "").lower()
        assert len(build_commissioner_advisor_notes(game.city_state, intel.prediction)) == 3
        game.update(0.016)
        game.draw()

        game.switch_screen(SCREEN_WHAT_IF)
        wf = game.what_if_screen
        assert wf.current_pred["fallback_used"] is True
        assert wf.current_pred["source"] == "NUMERICAL_SIMULATOR_V1"
        game.update(0.016)
        game.draw()

        # Numerical simulation still works normally after CNN fallback
        game.switch_screen(SCREEN_STORM)
        game.storm_screen.start_storm()
        assert game.storm_screen.sim_data["source"] == "NUMERICAL_SIMULATOR_V1"
        for _ in range(30):
            game.update(0.4)
        assert game.storm_screen.is_complete is True
        game.storm_screen._go_to_results()
        assert game.current_screen_id == SCREEN_RESULTS
    finally:
        clear_router_cache()
        clear_font_cache()
        pygame.quit()
