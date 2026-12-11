"""Phase 4.3 regression tests for isometric camera zoom, trackpad, keyboard, and viewport isolation."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from game.city_map import CityMapView
from game.isometric_city_map import IsometricCityMapView
from game.main import FloodlineGame
from game.map_renderer import MAP_RENDERER_ISOMETRIC, MAP_RENDERER_ORTHOGRAPHIC
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    clear_font_cache,
)


def _click(target, pos: tuple[int, int]) -> None:
    target.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    target.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos}))


def test_visible_zoom_buttons_and_cursor_gated_wheel_trackpad_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ISOMETRIC)
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        prep = game.prep_screen
        mv = prep.map_view
        assert isinstance(mv, IsometricCityMapView)

        prev_sel = game.city_state.selected_tile
        rev_before = game.city_state.revision

        # 1. Click visible '+' button twice -> zoom increases, selected_tile & CityState unchanged
        _click(prep, mv.btn_zoom_in.rect.center)
        _click(prep, mv.btn_zoom_in.rect.center)
        assert mv.zoom == pytest.approx(1.18**2, rel=1e-3)
        assert game.city_state.selected_tile == prev_sel
        assert game.city_state.revision == rev_before

        # 2. Click visible '-' button once -> zoom steps back smoothly
        _click(prep, mv.btn_zoom_out.rect.center)
        assert mv.zoom == pytest.approx(1.18, rel=1e-3)

        # 3. Click 'Fit' reset button -> resets zoom=1.0 and pan=(0,0)
        mv.pan_by(40, -30)
        _click(prep, mv.btn_zoom_reset.rect.center)
        assert mv.zoom == pytest.approx(1.0)
        assert mv.pan_x == pytest.approx(0.0)
        assert mv.pan_y == pytest.approx(0.0)

        # 4. Wheel event OUTSIDE map viewport must be ignored
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (1100, 200))
        prep.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"y": 2, "precise_y": 2.0}))
        assert mv.zoom == pytest.approx(1.0)

        # 5. Trackpad smooth scroll INSIDE map viewport (y=0, precise_y=+0.45) zooms IN around cursor
        anchor = (mv.bounds.x + 210, mv.bounds.y + 230)
        r_before, c_before = mv.unproject(*anchor)
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: anchor)
        prep.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"y": 0, "precise_y": 0.45}))
        assert mv.zoom > 1.0
        r_after, c_after = mv.unproject(*anchor)
        assert r_after == pytest.approx(r_before, abs=0.08)
        assert c_after == pytest.approx(c_before, abs=0.08)

        # Zero-delta wheel event must not mutate zoom
        z_snap = mv.zoom
        prep.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"y": 0, "precise_y": 0.0}))
        assert mv.zoom == pytest.approx(z_snap)

        # 6. Legacy button 4 / button 5 inside vs outside bounds
        prep.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 4, "pos": anchor}))
        assert mv.zoom > z_snap
        z_b4 = mv.zoom
        prep.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 5, "pos": anchor}))
        assert mv.zoom < z_b4
        prep.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 4, "pos": (1100, 100)}))
        assert mv.zoom < z_b4  # Outside bounds did not trigger
    finally:
        clear_font_cache()
        pygame.quit()


def test_keyboard_zoom_pan_bounds_and_accurate_tile_picking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ISOMETRIC)
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()
        prep = game.prep_screen
        mv = prep.map_view

        # Keyboard '+', '-', '0'
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_PLUS, "unicode": "+"}))
        assert mv.zoom == pytest.approx(1.18, rel=1e-3)
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_MINUS, "unicode": "-"}))
        assert mv.zoom == pytest.approx(1.0, rel=1e-3)
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_EQUALS, "unicode": "+"}))
        assert mv.zoom > 1.0
        prep.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_0, "unicode": "0"}))
        assert mv.zoom == pytest.approx(1.0)

        # Drag pan moves camera and clamps strictly inside safe bounds so city stays visible
        mv.set_zoom(2.2)
        p0 = mv.bounds.center
        prep.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": p0}))
        prep.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (p0[0] + 60, p0[1] - 35), "rel": (60, -35), "buttons": (1, 0, 0)}))
        prep.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (p0[0] + 60, p0[1] - 35)}))
        assert mv.pan_x != 0.0 or mv.pan_y != 0.0

        # Excessive pan cannot throw city off-screen
        mv.pan_by(10000, 10000)
        assert mv.tile_at_pos(mv.bounds.center) is not None or abs(mv.pan_x) < 1500

        # After arbitrary zoom + pan, clicking projected center of tile (10, 4) selects exact (10, 4)
        mv.focus_on_tile(10, 4, zoom=1.9)
        tx, ty = mv.project(10.5, 4.5)
        _click(prep, (int(round(tx)), int(round(ty))))
        assert game.city_state.selected_tile == (10, 4)
    finally:
        clear_font_cache()
        pygame.quit()


def test_independent_cameras_across_all_screens_and_orthographic_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ISOMETRIC)
    game = FloodlineGame(headless=True)
    try:
        game.start_new_mission()
        game.prep_screen.dismiss_briefing()

        # 1. Zoom Prep only -> Intel, What-If (before & after), Storm remain at 1.0x
        _click(game.prep_screen, game.prep_screen.map_view.btn_zoom_in.rect.center)
        assert game.prep_screen.map_view.zoom > 1.0
        assert game.intelligence_screen.map_view.zoom == pytest.approx(1.0)
        assert game.what_if_screen.before_map.zoom == pytest.approx(1.0)
        assert game.what_if_screen.after_map.zoom == pytest.approx(1.0)
        assert game.storm_screen.map_view.zoom == pytest.approx(1.0)

        # 2. Intelligence Centre: typing '0' or '-' in focused custom rainfall input does NOT alter camera
        game.switch_screen(SCREEN_INTELLIGENCE)
        intel = game.intelligence_screen
        _click(intel, intel.map_view.btn_zoom_in.rect.center)
        intel_zoom = intel.map_view.zoom
        assert intel_zoom > 1.0
        intel.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": intel.custom_rainfall_rect.center}))
        intel.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_0, "unicode": "0"}))
        assert intel.map_view.zoom == pytest.approx(intel_zoom)

        # 3. What-If: before_map and after_map zoom independently & history scroll does not zoom maps
        game.switch_screen(SCREEN_WHAT_IF)
        wi = game.what_if_screen
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: wi.history_panel_rect.center)
        wi.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"y": -1, "precise_y": -1.0}))
        assert wi.before_map.zoom == pytest.approx(1.0)
        assert wi.after_map.zoom == pytest.approx(1.0)

        _click(wi, wi.before_map.btn_zoom_in.rect.center)
        assert wi.before_map.zoom > 1.0
        assert wi.after_map.zoom == pytest.approx(1.0)

        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: wi.after_map.bounds.center)
        wi.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"y": 1, "precise_y": 1.0}))
        assert wi.after_map.zoom > 1.0

        # 4. Storm Simulation supports zoom + pan while running/completed
        game.switch_screen(SCREEN_STORM)
        st = game.storm_screen
        _click(st, st.map_view.btn_zoom_in.rect.center)
        assert st.map_view.zoom > 1.0
        st.start_storm()
        st.update(0.65)
        st.draw(game.screen)
    finally:
        clear_font_cache()
        pygame.quit()

    # Orthographic fallback continues operating normally
    monkeypatch.setenv("FLOODLINE_MAP_RENDERER", MAP_RENDERER_ORTHOGRAPHIC)
    g_ortho = FloodlineGame(headless=True)
    try:
        assert isinstance(g_ortho.prep_screen.map_view, CityMapView)
        g_ortho.start_new_mission()
        g_ortho.prep_screen.dismiss_briefing()
        g_ortho.switch_screen(SCREEN_STORM)
        g_ortho.storm_screen.start_storm()
        g_ortho.storm_screen.update(0.65)
        g_ortho.draw()
    finally:
        clear_font_cache()
        pygame.quit()
