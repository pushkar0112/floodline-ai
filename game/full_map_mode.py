"""Immersive Full-Screen City Map controller and floating toolbar for FLOODLINE AI (Phase 4.9)."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pygame

from game.game_state import CityState
from game.map_renderer import MapView
from game.settings import COLORS, WINDOW_HEIGHT, WINDOW_WIDTH, get_font
from game.ui_components import Button, draw_badge, draw_panel, draw_text_wrapped

TOP_NAV_HEIGHT = 62


class FullMapController:
    """Manages Full Map Mode across Preparation, AI Intelligence, What-If, and Storm screens.

    Expands the active screen's map view across nearly the full application window
    beneath the main navigation bar while preserving camera state on exit and never
    mutating CityState or simulation outcomes.
    """

    def __init__(self) -> None:
        self.active: bool = False
        self.source_screen_name: Optional[str] = None
        self.source_label: str = ""
        self.source_map_view: Optional[MapView] = None
        self.source_city_state: Optional[CityState] = None

        self._saved_camera: Optional[dict[str, Any]] = None
        self._get_heatmap: Optional[Callable[[], Optional[np.ndarray]]] = None
        self._get_water: Optional[Callable[[], Optional[np.ndarray]]] = None
        self._get_placement_eligibility: Optional[Callable[[], Optional[dict[tuple[int, int], bool]]]] = None
        self._get_deployment_flash: Optional[Callable[[], Optional[tuple[int, int, float]]]] = None
        self._on_tile_click: Optional[Callable[[int, int], None]] = None
        self._has_open_modal: Optional[Callable[[], bool]] = None
        self._handle_modal_event: Optional[Callable[[pygame.event.Event], None]] = None
        self._draw_modal: Optional[Callable[[pygame.Surface], None]] = None
        self._draw_weather_overlay: Optional[Callable[[pygame.Surface, pygame.Rect], None]] = None
        self._get_model_label: Optional[Callable[[], str]] = None
        self._on_cycle_overlay: Optional[Callable[[], str]] = None
        self._get_overlay_label: Optional[Callable[[], str]] = None
        self._get_comparison_markers: Optional[
            Callable[[], tuple[list[tuple[int, int]], Optional[tuple[int, int]]]]
        ] = None
        self._budget_city_state: Optional[CityState] = None

        self._win_w: int = WINDOW_WIDTH
        self._win_h: int = WINDOW_HEIGHT
        self.toolbar_rect = pygame.Rect(16, TOP_NAV_HEIGHT + 4, WINDOW_WIDTH - 32, 38)
        self.map_viewport_rect = pygame.Rect(16, TOP_NAV_HEIGHT + 46, WINDOW_WIDTH - 32, WINDOW_HEIGHT - TOP_NAV_HEIGHT - 60)
        self.inspector_rect = pygame.Rect(28, WINDOW_HEIGHT - 178, 336, 150)
        self.zoom_badge_rect = pygame.Rect(0, 0, 56, 28)

        self.btn_zoom_out = Button(pygame.Rect(0, 0, 30, 28), "-", self._zoom_out, font_size=15, radius=6)
        self.btn_zoom_in = Button(pygame.Rect(0, 0, 30, 28), "+", self._zoom_in, font_size=15, radius=6)
        self.btn_fit = Button(pygame.Rect(0, 0, 74, 28), "Fit City", self._fit_city, font_size=12, radius=6)
        self.btn_labels = Button(pygame.Rect(0, 0, 68, 28), "Labels", self._toggle_labels, font_size=12, radius=6)
        self.btn_grid = Button(pygame.Rect(0, 0, 56, 28), "Grid", self._toggle_grid, font_size=12, radius=6)
        self.btn_traffic = Button(pygame.Rect(0, 0, 66, 28), "Traffic", self._toggle_traffic, font_size=12, radius=6)
        self.btn_ambient = Button(pygame.Rect(0, 0, 72, 28), "Ambient", self._toggle_ambient, font_size=12, radius=6)
        self.btn_weather = Button(pygame.Rect(0, 0, 74, 28), "Weather", self._toggle_weather, font_size=12, radius=6)
        self.btn_overlay = Button(pygame.Rect(0, 0, 146, 28), "Overlay: Off", self._cycle_overlay, font_size=12, radius=6)
        self.btn_exit = Button(
            pygame.Rect(0, 0, 146, 28),
            "Exit Full Map [Esc]",
            self.exit,
            bg_color=(26, 48, 84),
            hover_color=(36, 68, 118),
            border_color=COLORS.ACCENT_BLUE,
            font_size=12,
            radius=6,
        )
        self.toolbar_buttons = [
            self.btn_zoom_out,
            self.btn_zoom_in,
            self.btn_fit,
            self.btn_labels,
            self.btn_grid,
            self.btn_traffic,
            self.btn_ambient,
            self.btn_weather,
            self.btn_overlay,
            self.btn_exit,
        ]
        self.btn_inspector_close = Button(
            pygame.Rect(0, 0, 22, 22),
            "x",
            self._clear_selected_tile,
            font_size=12,
            radius=5,
        )
        self.layout(self._win_w, self._win_h)

    def layout(self, win_w: int, win_h: int) -> None:
        """Recompute toolbar, expanded map viewport, and inspector layout for `win_w x win_h`."""
        self._win_w = max(960, int(win_w))
        self._win_h = max(640, int(win_h))
        tb_y = TOP_NAV_HEIGHT + 4
        tb_h = 38
        self.toolbar_rect = pygame.Rect(16, tb_y, self._win_w - 32, tb_h)
        self.map_viewport_rect = pygame.Rect(
            16,
            self.toolbar_rect.bottom + 4,
            self._win_w - 32,
            self._win_h - (self.toolbar_rect.bottom + 18),
        )
        self.inspector_rect = pygame.Rect(
            28,
            self.map_viewport_rect.bottom - 156,
            344,
            144,
        )
        self.btn_inspector_close.rect = pygame.Rect(
            self.inspector_rect.right - 30,
            self.inspector_rect.top + 8,
            22,
            22,
        )

        # Position toolbar buttons cleanly left-to-right; reserve right edge for info strip + Exit
        x = self.toolbar_rect.left + 8
        by = self.toolbar_rect.top + 5
        gap = 5
        for item in (
            (self.btn_zoom_out, 28),
            (None, 52),
            (self.btn_zoom_in, 28),
            (self.btn_fit, 68),
            (self.btn_labels, 62),
            (self.btn_grid, 52),
            (self.btn_traffic, 62),
            (self.btn_ambient, 68),
            (self.btn_weather, 70),
            (self.btn_overlay, 146),
        ):
            widget, w = item
            if widget is None:
                self.zoom_badge_rect = pygame.Rect(x, by, w, 28)
            else:
                widget.rect = pygame.Rect(x, by, w, 28)
            x += w + gap

        self.btn_exit.rect = pygame.Rect(self.toolbar_rect.right - 148, by, 140, 28)

        if self.active and self.source_map_view is not None:
            self.source_map_view.set_bounds(
                self.map_viewport_rect.x,
                self.map_viewport_rect.y,
                self.map_viewport_rect.width,
                self.map_viewport_rect.height,
            )

    def enter(
        self,
        *,
        screen_name: str,
        map_view: MapView,
        city_state: CityState,
        source_label: str = "",
        budget_city_state: Optional[CityState] = None,
        get_heatmap: Optional[Callable[[], Optional[np.ndarray]]] = None,
        get_water: Optional[Callable[[], Optional[np.ndarray]]] = None,
        get_placement_eligibility: Optional[Callable[[], Optional[dict[tuple[int, int], bool]]]] = None,
        get_deployment_flash: Optional[Callable[[], Optional[tuple[int, int, float]]]] = None,
        on_tile_click: Optional[Callable[[int, int], None]] = None,
        has_open_modal: Optional[Callable[[], bool]] = None,
        handle_modal_event: Optional[Callable[[pygame.event.Event], None]] = None,
        draw_modal: Optional[Callable[[pygame.Surface], None]] = None,
        draw_weather_overlay: Optional[Callable[[pygame.Surface, pygame.Rect], None]] = None,
        get_model_label: Optional[Callable[[], str]] = None,
        on_cycle_overlay: Optional[Callable[[], str]] = None,
        get_overlay_label: Optional[Callable[[], str]] = None,
        get_comparison_markers: Optional[
            Callable[[], tuple[list[tuple[int, int]], Optional[tuple[int, int]]]]
        ] = None,
        win_size: Optional[tuple[int, int]] = None,
    ) -> None:
        """Enter Full Map Mode for `map_view`, saving its previous camera state."""
        if self.active and self.source_map_view is not None:
            self.exit()

        if win_size is not None:
            self.layout(win_size[0], win_size[1])

        self.active = True
        self.source_screen_name = screen_name
        self.source_label = source_label or screen_name.replace("_", " ").title()
        self.source_map_view = map_view
        self.source_city_state = city_state
        self._budget_city_state = budget_city_state or city_state

        self._get_heatmap = get_heatmap
        self._get_water = get_water
        self._get_placement_eligibility = get_placement_eligibility
        self._get_deployment_flash = get_deployment_flash
        self._on_tile_click = on_tile_click
        self._has_open_modal = has_open_modal
        self._handle_modal_event = handle_modal_event
        self._draw_modal = draw_modal
        self._draw_weather_overlay = draw_weather_overlay
        self._get_model_label = get_model_label
        self._on_cycle_overlay = on_cycle_overlay
        self._get_overlay_label = get_overlay_label
        self._get_comparison_markers = get_comparison_markers

        self._saved_camera = {
            "bounds": (map_view.bounds.x, map_view.bounds.y, map_view.bounds.width, map_view.bounds.height),
            "zoom": float(getattr(map_view, "zoom", 1.0)),
            "pan_x": float(getattr(map_view, "pan_x", 0.0)),
            "pan_y": float(getattr(map_view, "pan_y", 0.0)),
            "show_grid": bool(getattr(map_view, "show_grid", False)),
            "show_district_labels": bool(getattr(map_view, "show_district_labels", True)),
            "traffic_enabled": bool(getattr(map_view, "traffic_enabled", True)),
            "env_animation_enabled": bool(getattr(map_view, "env_animation_enabled", True)),
            "weather_enabled": bool(getattr(map_view, "weather_enabled", True)),
            "show_zoom_controls": bool(getattr(map_view, "show_zoom_controls", True)),
            "show_living_controls": bool(getattr(map_view, "show_living_controls", True)),
            "show_expand_button": bool(getattr(map_view, "show_expand_button", True)),
        }

        map_view.set_bounds(
            self.map_viewport_rect.x,
            self.map_viewport_rect.y,
            self.map_viewport_rect.width,
            self.map_viewport_rect.height,
        )
        map_view.reset_camera()
        map_view.set_controls_visible(zoom=False, living=False, expand=False)
        self._sync_toggle_states()

    def exit(self) -> Optional[str]:
        """Exit Full Map Mode and restore previous bounds and camera state cleanly."""
        if not self.active:
            return None
        mv = self.source_map_view
        saved = self._saved_camera
        prev_screen = self.source_screen_name
        if mv is not None and saved is not None:
            bx, by, bw, bh = saved["bounds"]
            mv.set_bounds(bx, by, bw, bh)
            mv.zoom = float(saved["zoom"])
            mv.pan_x = float(saved["pan_x"])
            mv.pan_y = float(saved["pan_y"])
            if hasattr(mv, "_clamp_pan"):
                mv._clamp_pan()
            mv.show_grid = bool(saved["show_grid"])
            mv.show_district_labels = bool(saved["show_district_labels"])
            mv.traffic_enabled = bool(saved["traffic_enabled"])
            mv.env_animation_enabled = bool(saved["env_animation_enabled"])
            mv.weather_enabled = bool(saved["weather_enabled"])
            mv.set_controls_visible(
                zoom=saved["show_zoom_controls"],
                living=saved["show_living_controls"],
                expand=saved["show_expand_button"],
            )

        self.active = False
        self.source_screen_name = None
        self.source_label = ""
        self.source_map_view = None
        self.source_city_state = None
        self._budget_city_state = None
        self._saved_camera = None
        return prev_screen

    def _zoom_out(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.zoom_by(1.0 / 1.18)

    def _zoom_in(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.zoom_by(1.18)

    def _fit_city(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.reset_camera()

    def _toggle_labels(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.toggle_district_labels()
            self._sync_toggle_states()

    def _toggle_grid(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.toggle_grid()
            self._sync_toggle_states()

    def _toggle_traffic(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.toggle_traffic()
            self._sync_toggle_states()

    def _toggle_ambient(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.toggle_env_animation()
            self._sync_toggle_states()

    def _toggle_weather(self) -> None:
        if self.source_map_view is not None:
            self.source_map_view.toggle_weather()
            self._sync_toggle_states()

    def _cycle_overlay(self) -> None:
        if self._on_cycle_overlay is not None:
            self._on_cycle_overlay()
            self._sync_toggle_states()

    def _clear_selected_tile(self) -> None:
        if self.source_city_state is not None:
            self.source_city_state.selected_tile = None

    def _sync_toggle_states(self) -> None:
        mv = self.source_map_view
        if mv is None:
            return
        self.btn_labels.active = bool(getattr(mv, "show_district_labels", True))
        self.btn_grid.active = bool(getattr(mv, "show_grid", False))
        self.btn_traffic.active = bool(getattr(mv, "traffic_enabled", True))
        self.btn_ambient.active = bool(getattr(mv, "env_animation_enabled", True))
        self.btn_weather.active = bool(getattr(mv, "weather_enabled", True))
        if self._on_cycle_overlay is not None and self._get_overlay_label is not None:
            ov_lbl = self._get_overlay_label()
            self.btn_overlay.enabled = True
            self.btn_overlay.text = f"Overlay: {ov_lbl}"
            self.btn_overlay.active = ov_lbl != "Off"
        else:
            self.btn_overlay.enabled = False
            self.btn_overlay.text = "Overlay: Screen"
            self.btn_overlay.active = False

    def handle_event(self, event: pygame.event.Event, nav_bar: Any) -> bool:
        """Process events while Full Map Mode is active. Returns True if handled/consumed."""
        if not self.active or self.source_map_view is None or self.source_city_state is None:
            return False

        # Confirmation modal from City Preparation takes priority
        if self._has_open_modal is not None and self._has_open_modal():
            if self._handle_modal_event is not None:
                self._handle_modal_event(event)
            return True

        # TopNavBar stays reachable so user can switch tabs (which exits Full Map first)
        if nav_bar.handle_event(event):
            return True

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.exit()
                return True
            if event.key == pygame.K_v and self._on_cycle_overlay is not None:
                self._cycle_overlay()
                return True
            if event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                self._handle_keyboard_nav(event.key)
                return True

        # Floating toolbar controls
        for btn in self.toolbar_buttons:
            if btn.handle_event(event):
                return True

        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and self.toolbar_rect.collidepoint(event.pos):
            return True

        # Floating inspector card close button & click shield
        if self.source_city_state.selected_tile is not None:
            if self.btn_inspector_close.handle_event(event):
                return True
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and self.inspector_rect.collidepoint(event.pos):
                return True

        clicked = self.source_map_view.handle_event(event, self.source_city_state)
        if clicked is not None and self._on_tile_click is not None:
            self._on_tile_click(clicked[0], clicked[1])
        return True

    def _handle_keyboard_nav(self, key: int) -> None:
        if self.source_city_state is None:
            return
        if self.source_city_state.selected_tile is None:
            self.source_city_state.selected_tile = (0, 0)
            return
        r, c = self.source_city_state.selected_tile
        n = self.source_city_state.grid_size
        if key == pygame.K_UP:
            r = max(0, r - 1)
        elif key == pygame.K_DOWN:
            r = min(n - 1, r + 1)
        elif key == pygame.K_LEFT:
            c = max(0, c - 1)
        elif key == pygame.K_RIGHT:
            c = min(n - 1, c + 1)
        self.source_city_state.selected_tile = (r, c)

    def update(self, dt: float, nav_bar: Optional[Any] = None) -> None:
        if not self.active or self.source_map_view is None:
            return
        mouse_pos = pygame.mouse.get_pos()
        if nav_bar is not None and self.source_screen_name is not None:
            nav_bar.update(dt, self.source_screen_name)
        self.source_map_view.update(dt)
        self._sync_toggle_states()
        mv = self.source_map_view
        zoom_val = float(getattr(mv, "zoom", 1.0))
        pan_x = float(getattr(mv, "pan_x", 0.0))
        pan_y = float(getattr(mv, "pan_y", 0.0))
        min_z = float(getattr(mv, "MIN_ZOOM", 0.70))
        max_z = float(getattr(mv, "MAX_ZOOM", 3.20))
        self.btn_zoom_in.enabled = zoom_val < max_z - 1e-3
        self.btn_zoom_out.enabled = zoom_val > min_z + 1e-3
        self.btn_fit.enabled = abs(zoom_val - 1.0) > 1e-2 or abs(pan_x) > 1.0 or abs(pan_y) > 1.0
        for btn in self.toolbar_buttons:
            btn.update(dt, mouse_pos)
        if self.source_city_state is not None and self.source_city_state.selected_tile is not None:
            self.btn_inspector_close.update(dt, mouse_pos)

    def draw(self, surface: pygame.Surface, nav_bar: Any) -> None:
        """Draw expanded map, compact toolbar, optional tile inspector, and modals."""
        if not self.active or self.source_map_view is None or self.source_city_state is None:
            return

        w, h = surface.get_size()
        if (w, h) != (self._win_w, self._win_h):
            self.layout(w, h)

        surface.fill(COLORS.BG_DEEP)
        budget_cs = self._budget_city_state or self.source_city_state
        nav_bar.draw(
            surface,
            budget_cs.city_name,
            budget_cs.budget_lakhs,
            budget_cs.initial_budget_lakhs,
            budget_cs.countdown_seconds,
            mission_label=budget_cs.active_mission_title,
        )

        heatmap = self._get_heatmap() if self._get_heatmap is not None else None
        water = self._get_water() if self._get_water is not None else None
        elig = self._get_placement_eligibility() if self._get_placement_eligibility is not None else None
        flash = self._get_deployment_flash() if self._get_deployment_flash is not None else None
        comp_markers, best_marker = (
            self._get_comparison_markers()
            if self._get_comparison_markers is not None
            else ([], None)
        )

        self.source_map_view.draw(
            surface,
            self.source_city_state,
            heatmap_matrix=heatmap,
            water_matrix=water,
            placement_eligibility=elig,
            deployment_flash=flash,
            comparison_markers=comp_markers or None,
            best_marker=best_marker,
        )

        if self._draw_weather_overlay is not None:
            self._draw_weather_overlay(surface, self.source_map_view.bounds)

        self._draw_toolbar(surface)
        if self.source_city_state.selected_tile is not None:
            self._draw_floating_inspector(surface, heatmap, water)

        if self._draw_modal is not None:
            self._draw_modal(surface)

    def _draw_toolbar(self, surface: pygame.Surface) -> None:
        draw_panel(surface, self.toolbar_rect, radius=8)
        for btn in self.toolbar_buttons:
            btn.draw(surface)

        mv = self.source_map_view
        pct_text = f"{int(round(float(getattr(mv, 'zoom', 1.0)) * 100))}%"
        pygame.draw.rect(surface, COLORS.BG_DEEP, self.zoom_badge_rect, border_radius=6)
        pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, self.zoom_badge_rect, width=1, border_radius=6)
        pct_font = get_font(12, bold=True)
        pct_surf = pct_font.render(pct_text, True, COLORS.ACCENT_BLUE)
        surface.blit(
            pct_surf,
            (
                self.zoom_badge_rect.centerx - pct_surf.get_width() // 2,
                self.zoom_badge_rect.centery - pct_surf.get_height() // 2,
            ),
        )

        # Compact status info strip between Weather button and Exit Full Map
        budget_cs = self._budget_city_state or self.source_city_state
        rain_val = budget_cs.rainfall_mm if budget_cs is not None else 0.0
        budget_val = int(budget_cs.budget_lakhs) if budget_cs is not None else 0
        model_label = self._get_model_label() if self._get_model_label is not None else "Numerical Simulator"

        strip_left = self.btn_overlay.rect.right + 12
        strip_right = self.btn_exit.rect.left - 12
        if strip_right - strip_left > 140:
            info_font = get_font(12, bold=True)
            info_txt = f"{self.source_label}  •  {rain_val:.0f} mm  •  {model_label}  •  Budget ₹{budget_val}L"
            surf = info_font.render(info_txt, True, COLORS.TEXT_PRIMARY)
            if surf.get_width() > strip_right - strip_left:
                short_txt = f"{rain_val:.0f} mm • {model_label} • ₹{budget_val}L"
                surf = info_font.render(short_txt, True, COLORS.TEXT_PRIMARY)
            surface.blit(surf, (strip_left, self.toolbar_rect.centery - surf.get_height() // 2))

    def _draw_floating_inspector(
        self,
        surface: pygame.Surface,
        heatmap: Optional[np.ndarray],
        water: Optional[np.ndarray],
    ) -> None:
        if self.source_city_state is None:
            return
        tile = self.source_city_state.get_selected_tile()
        if tile is None:
            return

        has_live = False
        r, c = tile.row, tile.col
        if water is not None and 0 <= r < water.shape[0] and 0 <= c < water.shape[1]:
            has_live = True
        hm_val: Optional[float] = None
        if heatmap is not None and 0 <= r < heatmap.shape[0] and 0 <= c < heatmap.shape[1]:
            val = float(heatmap[r, c])
            if val >= -0.5:
                hm_val = val
                has_live = True

        insp_h = 148 if has_live else 108
        insp_rect = pygame.Rect(
            self.inspector_rect.x,
            self.map_viewport_rect.bottom - insp_h - 12,
            self.inspector_rect.width,
            insp_h,
        )
        self.inspector_rect = insp_rect
        self.btn_inspector_close.rect = pygame.Rect(
            insp_rect.right - 30,
            insp_rect.top + 8,
            22,
            22,
        )

        draw_panel(surface, insp_rect, bg_color=(12, 22, 40), radius=10)
        self.btn_inspector_close.draw(surface)

        ix = insp_rect.left + 14
        iy = insp_rect.top + 10
        header_font = get_font(15, bold=True)
        body_font = get_font(13)
        sub_font = get_font(12, bold=True)

        title = f"({r}, {c}) • {tile.display_type}"
        surface.blit(header_font.render(title, True, COLORS.WHITE), (ix, iy))
        draw_badge(
            surface,
            (self.btn_inspector_close.rect.left - 84, iy + 1),
            tile.district_id,
            (20, 42, 74),
            COLORS.ACCENT_BLUE,
            font_size=12,
        )

        # Row stats
        stats_parts = [
            f"Elev {tile.elevation_m:.2f} m",
            f"Drain {int(round(tile.drainage_capacity * 100))}%",
        ]
        if tile.tile_type == "drainage":
            stats_parts.append("CLOGGED" if tile.drain_clogged else "CLEAN")
        if tile.tile_type == "residential":
            stats_parts.append("Evacuated" if tile.residents_relocated else f"{tile.households} homes • {tile.population} ppl")
        if tile.has_retention_pond:
            stats_parts.append("Retention Pond")
        if tile.road_raised:
            stats_parts.append("Raised Road (+0.9m)")

        draw_text_wrapped(
            surface,
            "  |  ".join(stats_parts),
            body_font,
            COLORS.TEXT_SECONDARY,
            pygame.Rect(ix, iy + 28, self.inspector_rect.width - 28, 42),
        )

        # Live predicted / simulated depth & risk when available
        metrics_y = iy + 76
        if water is not None and 0 <= r < water.shape[0] and 0 <= c < water.shape[1]:
            depth_m = float(water[r, c])
            col = COLORS.DANGER if depth_m >= 0.45 else (COLORS.WARNING if depth_m >= 0.12 else COLORS.ACCENT_GREEN_BRIGHT)
            surface.blit(
                sub_font.render(f"Live Water Depth: {depth_m:.2f} m", True, col),
                (ix, metrics_y),
            )
            metrics_y += 22
        if hm_val is not None:
            risk_pct = int(round(max(0.0, min(1.0, hm_val)) * 100))
            rcol = COLORS.DANGER if risk_pct >= 65 else (COLORS.WARNING if risk_pct >= 35 else COLORS.ACCENT_GREEN_BRIGHT)
            ov_lbl = self._get_overlay_label() if self._get_overlay_label is not None else "Flood Risk"
            metric_lbl = "Predicted Flood Risk" if ov_lbl in ("Off", "Screen", "Flood Depth") else ov_lbl
            surface.blit(
                sub_font.render(f"{metric_lbl}: {risk_pct}%", True, rcol),
                (ix, metrics_y),
            )
            metrics_y += 22

        hint = "Drag to pan • Wheel/+/- to zoom • Esc to exit Full Map"
        surface.blit(get_font(12).render(hint, True, COLORS.TEXT_MUTED), (ix, self.inspector_rect.bottom - 24))
