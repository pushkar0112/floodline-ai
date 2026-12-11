"""Phase 4.6A tests: Interactive protection planning, placement mode, dialogs, ledger & lock."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pygame

import game.game_state as gs_mod
import game.settings as settings
from game.main import FloodlineGame
from game.settings import (
    SCREEN_PREPARATION,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)
from simulation.flood_engine import run_flood_simulation


def _find_tile_pixel(map_view, row: int, col: int) -> tuple[int, int]:
    """Compute exact screen center pixel inside either isometric or orthographic tile bounds."""
    if hasattr(map_view, "grid_origin"):
        ox, oy = map_view.grid_origin
        hw = map_view.tile_w * 0.5
        hh = hw * 0.5
        cx = int(round(ox + (col - row) * hw))
        cy = int(round(oy + (row + col + 1) * hh))
        return cx, cy
    return tuple(map_view.tile_rect(row, col).center)


def test_all_four_cards_selectable_legal_highlighting_and_cancel_zero_cost() -> None:
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        panel = game.interventions_panel
        cs = game.city_state

        expected_costs = {
            "clean_drains": 8,
            "build_retention_pond": 18,
            "raise_road": 12,
            "relocate_residents": 15,
        }
        assert [s.id for s in panel.specs] == list(expected_costs.keys())
        assert [s.cost_lakhs for s in panel.specs] == list(expected_costs.values())

        for idx, spec in enumerate(panel.specs):
            ok, _ = panel.select_intervention_mode(idx)
            assert ok is True
            assert panel.active_intervention_index == idx

            elig_map = panel.get_placement_eligibility_map()
            assert elig_map is not None and len(elig_map) == 225

            for r in range(cs.grid_size):
                for c in range(cs.grid_size):
                    tile = cs.grid[r][c]
                    if spec.id == "clean_drains":
                        expected = tile.tile_type == "drainage" and tile.drain_clogged
                    elif spec.id == "build_retention_pond":
                        expected = tile.tile_type in ("empty", "park") and not tile.has_retention_pond
                    elif spec.id == "raise_road":
                        expected = tile.tile_type == "road" and not tile.road_raised
                    else:
                        expected = tile.tile_type == "residential" and not tile.residents_relocated
                    assert elig_map[(r, c)] is expected

            game.prep_screen.draw(surface)
            panel.cancel_placement_mode()
            assert panel.active_intervention_index is None
            assert cs.budget_lakhs == 120
    finally:
        clear_font_cache()
        pygame.quit()


def test_click_to_confirm_cancel_duplicate_guard_and_invalid_tile() -> None:
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        panel = game.interventions_panel
        cs = game.city_state

        # Choose Clean Drains (index 0, ₹8L) and enter placement mode via card rect click
        card0 = panel.card_rects[0].center
        game.prep_screen.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, {"pos": card0, "button": 1})
        )
        assert panel.active_intervention_index == 0

        # Invalid tile click (e.g., water channel) must reject and deduct ₹0
        water_tile = next(t for row in cs.grid for t in row if t.tile_type == "water")
        ok_bad, _ = panel.request_tile_deployment(water_tile.row, water_tile.col)
        assert ok_bad is False
        assert panel.pending_confirmation is None
        assert cs.budget_lakhs == 120

        # Click valid clogged drain via map screen pixel coordinate
        drain = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        px, py = _find_tile_pixel(game.prep_screen.map_view, drain.row, drain.col)
        # Ensure clean mouse down + up click on tile (not drag)
        game.prep_screen.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"pos": (px, py), "button": 1})
        )
        game.prep_screen.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, {"pos": (px, py), "button": 1})
        )
        assert panel.pending_confirmation is not None
        assert panel.pending_confirmation["spec_name"] == "Clean Drains"
        assert panel.pending_confirmation["row"] == drain.row
        assert panel.pending_confirmation["col"] == drain.col
        assert panel.pending_confirmation["budget_before_lakhs"] == 120
        assert panel.pending_confirmation["budget_after_lakhs"] == 112

        # Draw confirmation dialog cleanly without crash
        game.prep_screen.draw(surface)

        # Cancel deducts ₹0 and leaves drain clogged
        panel.cancel_pending_deployment()
        assert panel.pending_confirmation is None
        assert cs.budget_lakhs == 120
        assert drain.drain_clogged is True

        # Re-open confirmation and verify double-confirm charges only ONCE
        ok_req, _ = panel.request_tile_deployment(drain.row, drain.col)
        assert ok_req is True
        # Duplicate click while dialog open is blocked
        ok_dup_req, _ = panel.request_tile_deployment(drain.row, drain.col)
        assert ok_dup_req is False

        ok_conf, _ = panel.confirm_pending_deployment()
        assert ok_conf is True
        # Second confirm call does nothing and charges ₹0
        ok_conf2, _ = panel.confirm_pending_deployment()
        assert ok_conf2 is False

        assert cs.budget_lakhs == 112
        assert drain.drain_clogged is False
        assert len(cs.intervention_history) == 1
        assert panel.get_deployment_flash() is not None
    finally:
        clear_font_cache()
        pygame.quit()


def test_ledger_insufficient_budget_visual_change_and_what_if() -> None:
    game = FloodlineGame(headless=True)
    surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        cs = game.city_state
        panel = game.interventions_panel

        # Capture visual baseline pixels on preparation map before deployment
        game.prep_screen.map_view.draw(surface, cs)
        before_px = pygame.surfarray.array3d(surface).copy()

        # Deploy Clean Drain (8) + Retention Pond (18) + Raise Road (12) + Relocate (15) = 53L spent, 67L left
        drain = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        pond_plot = next(t for row in cs.grid for t in row if t.tile_type in ("empty", "park") and not t.has_retention_pond)
        road = next(t for row in cs.grid for t in row if t.tile_type == "road" and not t.road_raised)
        home = next(t for row in cs.grid for t in row if t.tile_type == "residential" and not t.residents_relocated)

        for idx, tile in ((0, drain), (1, pond_plot), (2, road), (3, home)):
            assert panel.select_intervention_mode(idx)[0] is True
            assert panel.request_tile_deployment(tile.row, tile.col)[0] is True
            assert panel.confirm_pending_deployment()[0] is True

        ledger = cs.get_protection_ledger()
        assert ledger["starting_budget_lakhs"] == 120
        assert ledger["total_spent_lakhs"] == 53
        assert ledger["remaining_budget_lakhs"] == 67
        assert ledger["total_interventions"] == 4
        assert ledger["is_consistent"] is True

        # Visual map pixels change cleanly after city upgrades
        game.prep_screen.map_view.draw(surface, cs)
        after_px = pygame.surfarray.array3d(surface).copy()
        assert not np.array_equal(before_px, after_px)

        # Insufficient budget rejection prevents negative balance
        cs.budget_lakhs = 10  # less than ₹18L Retention Pond and ₹12L Raise Road
        ok_pond, msg_pond = panel.select_intervention_mode(1)
        assert ok_pond is False
        assert "Insufficient budget" in msg_pond
        assert cs.budget_lakhs == 10

        # Restore true remaining balance (67) so ledger stays consistent for What-If check
        cs.budget_lakhs = 67
        game.switch_screen(SCREEN_WHAT_IF)
        game.what_if_screen.draw(surface)
        comp = game.what_if_screen.comparison
        assert comp["available"] is True
        assert comp["budget_spent_lakhs"] == 53
        assert comp["interventions_performed"] == 4
        assert comp["source"] == "NUMERICAL_SIMULATOR_V1"
    finally:
        clear_font_cache()
        pygame.quit()


def test_save_load_and_storm_plan_lock_enforcement(tmp_path: Path, monkeypatch) -> None:
    tmp_save = tmp_path / "saved_mission.json"
    monkeypatch.setattr(settings, "SAVE_FILE", tmp_save)
    monkeypatch.setattr(gs_mod, "SAVE_FILE", tmp_save)

    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        cs = game.city_state
        panel = game.interventions_panel

        drain = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        pond_plot = next(t for row in cs.grid for t in row if t.tile_type == "empty" and not t.has_retention_pond)

        assert panel.select_intervention_mode(0)[0] is True
        assert panel.request_tile_deployment(drain.row, drain.col)[0] is True
        assert panel.confirm_pending_deployment()[0] is True

        assert panel.select_intervention_mode(1)[0] is True
        assert panel.request_tile_deployment(pond_plot.row, pond_plot.col)[0] is True
        assert panel.confirm_pending_deployment()[0] is True

        assert cs.budget_lakhs == 94
        assert cs.get_protection_ledger()["total_spent_lakhs"] == 26

        # Lock protection plan & launch storm
        assert panel.open_lock_plan_dialog()[0] is True
        assert panel.pending_lock_confirmation is True
        assert panel.confirm_lock_plan_and_run_storm() is True

        assert cs.plan_locked is True
        assert game.current_screen_id == SCREEN_STORM

        # Even if returning to Prep, locked plan rejects all further interventions & charges ₹0
        game.switch_screen(SCREEN_PREPARATION)
        drain2 = next(t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        cs.selected_tile = (drain2.row, drain2.col)
        assert panel.select_intervention_mode(0)[0] is False
        assert panel.trigger_intervention(0)[0] is False
        assert cs.budget_lakhs == 94
        assert len(cs.intervention_history) == 2

        # Numerical simulator outcome remains authoritative
        sim_out = run_flood_simulation(cs, rainfall_mm=300.0, steps=12)
        assert sim_out["source"] == "NUMERICAL_SIMULATOR_V1"

        game.save_mission()
        assert tmp_save.exists()
    finally:
        clear_font_cache()
        pygame.quit()

    game2 = FloodlineGame(headless=True)
    try:
        game2.continue_mission()
        assert game2.city_state.budget_lakhs == 94
        assert game2.city_state.plan_locked is True
        assert len(game2.city_state.intervention_history) == 2
        assert game2.city_state.get_protection_ledger()["total_spent_lakhs"] == 26
    finally:
        clear_font_cache()
        pygame.quit()
