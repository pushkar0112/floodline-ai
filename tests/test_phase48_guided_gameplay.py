"""Phase 4.8 automated tests: Persistent Guidance, Explanations, Guided Tour & Non-Mutation."""

from __future__ import annotations

from pathlib import Path
import pygame

import game.preferences as prefs_mod
import game.settings as settings
from ai.predictor_router import MODEL_MODE_SIMULATOR, MODEL_MODE_V2_1, MODEL_MODE_V2_2
from game.guidance import (
    GuidedSessionTracker,
    build_storm_instructions,
    explain_model_mode,
    explain_tile_for_intervention,
    explain_what_if_outcomes,
    get_commissioner_stage_guidance,
)
from game.intelligence_centre import build_commissioner_advisor_notes
from game.interventions_ui import apply_tile_intervention, load_interventions_config
from game.main import FloodlineGame
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)
from game.what_if_screen import compute_what_if_comparison
from ai.predictor_router import predict_with_model_mode


def test_stage_guidance_tracks_state_never_mutates_and_respects_locks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_path / "save.json")

    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        cs = game.city_state
        snap_before = cs.to_dict()

        # Stage 1: initial inspect
        g1 = game.get_stage_guidance()
        assert g1.stage_number == 1
        assert g1.locked_or_active_storm is False
        assert "120" in g1.objective
        game.prep_screen.draw(surface)

        # Guidance must NEVER mutate CityState
        assert cs.to_dict() == snap_before

        # Stage 2: after inspecting tile manually -> Analyse flood risks
        game._mark_tile_inspected()
        g2 = game.get_stage_guidance()
        assert g2.stage_number == 2

        # Stage 3: visiting Intelligence -> Select interventions -> active placement
        game.switch_screen(SCREEN_INTELLIGENCE)
        g3 = game.get_stage_guidance()
        assert g3.stage_number == 3

        game.switch_screen(SCREEN_PREPARATION)
        game.interventions_panel.select_intervention_mode(0)
        g3_place = game.get_stage_guidance()
        assert g3_place.stage_number == 3
        assert "Clean Drains" in g3_place.objective
        assert "₹8L" in g3_place.objective

        # Stage 4: after deployment -> Compare Original & Prepared
        drain = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        game.interventions_panel.request_tile_deployment(drain.row, drain.col)
        game.interventions_panel.confirm_pending_deployment()
        g4 = game.get_stage_guidance()
        assert g4.stage_number == 4
        assert "₹8L spent" in g4.objective
        assert "₹112L remaining" in g4.objective

        # Stage 5: after visiting What-If -> Lock protection plan
        game.switch_screen(SCREEN_WHAT_IF)
        g5 = game.get_stage_guidance()
        assert g5.stage_number == 5

        # Stage 6: Locked plan MUST NOT recommend deploying more interventions
        cs.plan_locked = True
        g_locked = game.get_stage_guidance()
        assert g_locked.stage_number == 6
        assert g_locked.locked_or_active_storm is True
        assert "disabled" in g_locked.objective.lower()
        assert "deploy" not in g_locked.next_action.lower()

        # Running storm -> NEVER recommends deployment
        g_storm = get_commissioner_stage_guidance(cs, SCREEN_STORM, storm_is_running=True)
        assert g_storm.stage_number == 6
        assert g_storm.locked_or_active_storm is True
        assert "deploy" not in g_storm.next_action.lower()

        # Stage 7: Complete / Results
        g_res = get_commissioner_stage_guidance(cs, SCREEN_RESULTS, storm_is_complete=True)
        assert g_res.stage_number == 7
        assert g_res.locked_or_active_storm is True
    finally:
        clear_font_cache()
        pygame.quit()


def test_contextual_explanations_relocation_what_if_ai_and_storm() -> None:
    cs = FloodlineGame(headless=True)
    try:
        cs.start_new_mission("mission_2")  # 450 mm where relocations & flooding clearly show
        city = cs.city_state
        specs = {s.id: s for s in load_interventions_config()}

        # 1. Contextual tile explanations match actual tile eligibility & properties
        drain = next(t for row in city.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        pond_plot = next(t for row in city.grid for t in row if t.tile_type in ("empty", "park") and not t.has_retention_pond)
        road = next(t for row in city.grid for t in row if t.tile_type == "road" and not t.road_raised)
        home = next(t for row in city.grid for t in row if t.tile_type == "residential" and not t.residents_relocated)

        drain_ctx = " ".join(explain_tile_for_intervention(drain, "clean_drains", 8, 120))
        assert "clogged drain" in drain_ctx.lower() and "92%" in drain_ctx
        pond_ctx = " ".join(explain_tile_for_intervention(pond_plot, "build_retention_pond", 18, 120))
        assert "eligible" in pond_ctx.lower() and "96%" in pond_ctx
        road_ctx = " ".join(explain_tile_for_intervention(road, "raise_road", 12, 120))
        assert "+0.90 m" in road_ctx or "+0.90m" in road_ctx
        reloc_ctx = " ".join(explain_tile_for_intervention(home, "relocate_residents", 15, 120))
        assert str(home.households) in reloc_ctx and "without reducing physical water depth" in reloc_ctx.lower()

        # Ineligible tile explanation accurately states reason
        bad_ctx = " ".join(explain_tile_for_intervention(home, "clean_drains", 8, 120))
        assert "ineligible" in bad_ctx.lower()

        # Budget warning shown accurately
        poor_ctx = " ".join(explain_tile_for_intervention(pond_plot, "build_retention_pond", 18, 10))
        assert "budget warning" in poor_ctx.lower() and "₹10l" in poor_ctx.lower()

        # 2. AI mode labels distinguish simulator vs advisory AI
        sim_t, sim_d = explain_model_mode(MODEL_MODE_SIMULATOR)
        v21_t, v21_d = explain_model_mode(MODEL_MODE_V2_1)
        v22_t, v22_d = explain_model_mode(MODEL_MODE_V2_2)
        assert "Authoritative" in sim_t and "Official" in sim_d
        assert "Advisory" in v21_t and "advisory" in v21_d.lower() or "exploratory" in v21_d.lower()
        assert "Advisory" in v22_t and "advisory" in v22_d.lower()

        # 3. Commissioner advisor includes location, concern, action & ₹cost without guaranteeing prevention
        pred = predict_with_model_mode(city, 450.0, mode=MODEL_MODE_SIMULATOR)
        notes = build_commissioner_advisor_notes(city, pred)
        joined_notes = " ".join(notes)
        assert "₹" in joined_notes
        assert "guarantee" not in joined_notes.lower() and "prevent all" not in joined_notes.lower()

        # 4. What-If explanation after relocation accurately explains depth unchanged vs households dropped
        apply_tile_intervention(city, home.row, home.col, specs["relocate_residents"])
        base_pred = predict_with_model_mode(city.to_baseline_city_state_dict(), 450.0, mode=MODEL_MODE_SIMULATOR)
        cur_pred = predict_with_model_mode(city, 450.0, mode=MODEL_MODE_SIMULATOR)
        comp = compute_what_if_comparison(city, base_pred, cur_pred)
        wi_lines = " ".join(explain_what_if_outcomes(comp, city))
        assert "water depth" in wi_lines.lower() and "relocat" in wi_lines.lower()

        # 5. Storm instructions reflect rainfall, spending, remaining & completion cleanly
        t_pre, d_pre = build_storm_instructions(city, None, False, False, {"flooded_tiles": 0, "flooded_roads": 0, "households_affected": 0})
        assert "450 mm" in t_pre and "₹15L" in t_pre and "₹105L" in t_pre
        t_run, d_run = build_storm_instructions(city, {"ok": True}, True, False, {"flooded_tiles": 5, "flooded_roads": 2, "households_affected": 40})
        assert "Simulating" in t_run and "[Space]" in d_run
        t_end, d_end = build_storm_instructions(city, {"ok": True}, False, True, {"flooded_tiles": 56, "flooded_roads": 23, "households_affected": 460})
        assert "56" in d_end and "View Results" in d_end
    finally:
        clear_font_cache()
        pygame.quit()


def test_guided_tour_skip_replay_without_city_mutation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(prefs_mod, "PREFERENCES_FILE", tmp_path / "prefs.json")
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        snap = game.city_state.to_dict()

        tracker = game.guided_tracker
        assert tracker.enabled is True
        assert tracker.skipped is False

        # Skip guided tips via controller toggle -> updates preferences only, not CityState
        game.toggle_guided_mode()
        assert tracker.skipped is True
        assert game.preferences.guided_mode_enabled is False
        assert game.city_state.to_dict() == snap

        # Replay restores guided tips cleanly without mutating CityState
        game.toggle_guided_mode()
        assert tracker.enabled is True
        assert tracker.skipped is False
        assert game.preferences.guided_mode_enabled is True
        assert game.city_state.to_dict() == snap
    finally:
        clear_font_cache()
        pygame.quit()
