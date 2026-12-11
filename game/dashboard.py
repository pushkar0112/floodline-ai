"""Screen 2: City Preparation screen (City grid, districts, tile inspector, and dashboard)."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pygame

from game.city_map import DISTRICT_ACCENTS, TILE_BASE_COLORS
from game.game_state import CityState, TileState, classify_rainfall_forecast
from game.guidance import GuidedSessionTracker, StageGuidance, get_commissioner_stage_guidance
from game.map_renderer import create_map_view
from game.protection_planner import (
    OVERLAY_NONE,
    RISK_OVERLAY_MODES,
    VALID_OVERLAY_IDS,
    compute_risk_overlay_data,
)
from game.settings import (
    COLORS,
    SCREEN_PREPARATION,
    SCREEN_STORM,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    get_font,
)
from game.ui_components import (
    Button,
    TopNavBar,
    ToastManager,
    draw_badge,
    draw_panel,
    draw_progress_bar,
    draw_text_wrapped,
)


def build_commissioner_briefing_data(city_state: CityState) -> dict[str, object]:
    """Assemble live, non-fabricated briefing facts strictly from active CityState."""
    severity, weather_label, alert_level = classify_rainfall_forecast(city_state.rainfall_mm)
    infra = city_state.get_infrastructure_status()
    district_rows: list[dict[str, object]] = []
    for district in city_state.districts:
        stats = city_state.get_district_stats(district.id)
        district_rows.append(
            {
                "id": district.id,
                "name": district.name,
                "avg_elevation_m": stats["avg_elevation_m"],
                "active_population": stats["active_population"],
                "total_households": stats["total_households"],
                "clogged_drains": stats["clogged_drains"],
                "drain_count": stats["drain_count"],
                "risk_note": (
                    "Low coastal basin — highest gravity runoff exposure"
                    if district.id == "SOUTH"
                    else "Dense transit & commercial canal spine"
                    if district.id == "CENTRAL"
                    else "Upland headwaters feeding central & south runoff"
                ),
            }
        )
    district_rows.sort(key=lambda item: (float(item["avg_elevation_m"]), -int(item["active_population"])))
    return {
        "rainfall_mm": float(city_state.rainfall_mm),
        "severity": severity,
        "weather_label": weather_label,
        "alert_level": alert_level,
        "budget_lakhs": int(city_state.budget_lakhs),
        "initial_budget_lakhs": int(city_state.initial_budget_lakhs),
        "infra": infra,
        "district_rows": district_rows,
        "most_vulnerable_district": district_rows[0]["name"] if district_rows else "South District",
    }


class CityPreparationScreen:
    """Main gameplay preparation screen showing city grid, status, tile inspector, and interventions."""

    def __init__(
        self,
        city_state: CityState,
        toast: ToastManager,
        on_navigate: Callable[[str], None],
        on_save: Optional[Callable[[], None]] = None,
        interventions_panel: Optional[object] = None,
        map_renderer_mode: Optional[str] = None,
        on_play_sfx: Optional[Callable[[str], None]] = None,
        get_stage_guidance_fn: Optional[Callable[[], StageGuidance]] = None,
        guided_tracker: Optional[GuidedSessionTracker] = None,
        on_toggle_guided_fn: Optional[Callable[[], None]] = None,
        on_tile_inspected_fn: Optional[Callable[[], None]] = None,
        on_expand_map: Optional[Callable[[], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.toast = toast
        self.on_navigate = on_navigate
        self.interventions_panel = interventions_panel
        self.on_play_sfx = on_play_sfx
        self.get_stage_guidance_fn = get_stage_guidance_fn
        self.guided_tracker = guided_tracker
        self.on_toggle_guided_fn = on_toggle_guided_fn
        self.on_tile_inspected_fn = on_tile_inspected_fn
        self.on_expand_map = on_expand_map
        self._win_w = WINDOW_WIDTH
        self._win_h = WINDOW_HEIGHT

        self.nav_bar = TopNavBar(on_navigate=on_navigate, on_save=on_save)
        self.map_view = create_map_view(
            origin_x=24,
            origin_y=114,
            tile_size=34,
            width=556,
            height=486,
            mode=map_renderer_mode,
            show_grid=True,
            on_expand=on_expand_map,
        )
        self._countdown_alerted = False
        self.show_briefing = False
        self.active_overlay_mode: str = OVERLAY_NONE
        self._overlay_cache_key: Optional[tuple[Any, ...]] = None
        self._overlay_cache_data: Optional[dict[str, Any]] = None

        self.overlay_buttons: list[tuple[str, Button]] = []
        for mode_id, short_lbl, _ in RISK_OVERLAY_MODES:
            self.overlay_buttons.append(
                (
                    mode_id,
                    Button(
                        rect=pygame.Rect(0, 0, 86, 26),
                        text=short_lbl,
                        on_click=lambda mid=mode_id: self.set_risk_overlay(mid),
                        font_size=12,
                        radius=6,
                    ),
                )
            )

        self.btn_toggle_guide = Button(
            rect=pygame.Rect(1140, 74, 108, 26),
            text="Skip Guide",
            on_click=self._handle_toggle_guide,
            font_size=12,
            radius=6,
        )

        self.btn_grid_toggle = Button(
            rect=pygame.Rect(340, 646, 102, 26),
            text="Grid: On [G]" if self.map_view.show_grid else "Grid: Off [G]",
            on_click=self.toggle_grid_overlay,
            font_size=12,
            radius=6,
            active=self.map_view.show_grid,
        )
        self.btn_briefing_open = Button(
            rect=pygame.Rect(450, 646, 108, 26),
            text="Guide [H]",
            on_click=self.open_briefing,
            font_size=12,
            radius=6,
        )
        self.btn_briefing_skip = Button(
            rect=pygame.Rect(WINDOW_WIDTH // 2 - 220, 608, 196, 44),
            text="Skip Briefing",
            on_click=self.dismiss_briefing,
            font_size=14,
        )
        self.btn_briefing_start = Button(
            rect=pygame.Rect(WINDOW_WIDTH // 2 + 24, 608, 216, 44),
            text="Start Preparing",
            on_click=self.dismiss_briefing,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=14,
        )
        self._layout(self._win_w, self._win_h)

    def _layout(self, win_w: int, win_h: int) -> None:
        self._win_w = max(1080, int(win_w))
        self._win_h = max(700, int(win_h))
        self.nav_bar.set_width(self._win_w)

        map_w = max(556, int((self._win_w - 64) * 0.455))
        legend_h = 102
        legend_y = self._win_h - legend_h - 14
        overlay_bar_h = 30
        overlay_bar_y = legend_y - overlay_bar_h - 6
        map_h = max(460, overlay_bar_y - 120)

        self._overlay_bar_rect = pygame.Rect(24, overlay_bar_y, map_w, overlay_bar_h)
        self._legend_rect = pygame.Rect(24, legend_y, map_w, legend_h)
        self._rx = 24 + map_w + 16
        self._rw = max(580, self._win_w - 24 - self._rx)

        if hasattr(self.map_view, "set_bounds"):
            self.map_view.set_bounds(24, 114, map_w, map_h)

        # Evenly space the 6 selectable overlay pills inside _overlay_bar_rect
        n_ov = max(1, len(self.overlay_buttons))
        gap_ov = 6
        btn_ov_w = (map_w - gap_ov * (n_ov - 1)) // n_ov
        for idx_o, (_, btn_o) in enumerate(self.overlay_buttons):
            bw = btn_ov_w if idx_o < n_ov - 1 else (map_w - idx_o * (btn_ov_w + gap_ov))
            btn_o.rect = pygame.Rect(24 + idx_o * (btn_ov_w + gap_ov), overlay_bar_y + 2, bw, 26)

        self.btn_toggle_guide.rect = pygame.Rect(self._win_w - 140, 74, 108, 26)
        self.btn_briefing_open.rect = pygame.Rect(self._legend_rect.right - 116, self._legend_rect.y + 8, 104, 24)
        self.btn_grid_toggle.rect = pygame.Rect(self.btn_briefing_open.rect.left - 110, self._legend_rect.y + 8, 102, 24)
        self.btn_briefing_skip.rect = pygame.Rect(self._win_w // 2 - 220, self._win_h // 2 + 228, 196, 44)
        self.btn_briefing_start.rect = pygame.Rect(self._win_w // 2 + 24, self._win_h // 2 + 228, 216, 44)

        if self.interventions_panel is not None and hasattr(self.interventions_panel, "recompute_layout"):
            inter_bounds = pygame.Rect(self._rx, 396, self._rw, max(280, self._win_h - 410))
            self.interventions_panel.recompute_layout(inter_bounds, self._win_w, self._win_h)

    def on_resize(self, win_w: int, win_h: int) -> None:
        self._layout(win_w, win_h)

    def _handle_toggle_guide(self) -> None:
        if self.on_toggle_guided_fn is not None:
            self.on_toggle_guided_fn()
        elif self.guided_tracker is not None:
            if self.guided_tracker.enabled and not self.guided_tracker.skipped:
                self.guided_tracker.skip()
            else:
                self.guided_tracker.replay()

    def set_map_renderer_mode(self, mode: str) -> None:
        show_grid = bool(getattr(self.map_view, "show_grid", True))
        map_w = max(556, int((self._win_w - 64) * 0.455))
        legend_y = self._win_h - 102 - 14
        overlay_bar_y = legend_y - 30 - 6
        map_h = max(460, overlay_bar_y - 120)
        self.map_view = create_map_view(
            origin_x=24,
            origin_y=114,
            tile_size=34,
            width=map_w,
            height=map_h,
            mode=mode,
            show_grid=show_grid,
            on_expand=self.on_expand_map,
        )

    def set_risk_overlay(self, mode_id: str) -> str:
        """Select a City Risk Analysis map overlay cleanly without leaving City Prep / Full Map."""
        self.active_overlay_mode = mode_id if mode_id in VALID_OVERLAY_IDS else OVERLAY_NONE
        self._overlay_cache_key = None
        if self.on_play_sfx is not None:
            self.on_play_sfx("click")
        return self.active_overlay_mode

    def cycle_risk_overlay(self) -> str:
        """Cycle through the 6 City Risk Analysis overlays."""
        ids = [item[0] for item in RISK_OVERLAY_MODES]
        cur_idx = ids.index(self.active_overlay_mode) if self.active_overlay_mode in ids else 0
        next_mode = ids[(cur_idx + 1) % len(ids)]
        return self.set_risk_overlay(next_mode)

    def get_active_overlay_label(self) -> str:
        return next((item[1] for item in RISK_OVERLAY_MODES if item[0] == self.active_overlay_mode), "Off")

    def get_active_overlay_data(self) -> dict[str, Any]:
        active_spec = self.interventions_panel.get_active_spec() if self.interventions_panel is not None else None
        all_specs = self.interventions_panel.specs if self.interventions_panel is not None else None
        key = (
            self.active_overlay_mode,
            int(self.city_state.revision),
            round(float(self.city_state.rainfall_mm), 3),
            int(self.city_state.budget_lakhs),
            bool(self.city_state.plan_locked),
            active_spec.id if active_spec is not None else None,
        )
        if self._overlay_cache_key == key and self._overlay_cache_data is not None:
            return self._overlay_cache_data
        data = compute_risk_overlay_data(
            self.city_state,
            self.active_overlay_mode,
            active_spec=active_spec,
            all_specs=all_specs,
        )
        self._overlay_cache_key = key
        self._overlay_cache_data = data
        return data

    def get_overlay_heatmap(self) -> Optional[np.ndarray]:
        return self.get_active_overlay_data().get("heatmap_matrix")

    def get_overlay_placement_eligibility(self) -> Optional[dict[tuple[int, int], bool]]:
        if self.interventions_panel is not None and self.interventions_panel.is_placement_mode():
            return self.interventions_panel.get_placement_eligibility_map()
        return self.get_active_overlay_data().get("placement_eligibility")

    def reset_for_new_mission(self, show_briefing: bool = True) -> None:
        self._countdown_alerted = False
        self.show_briefing = show_briefing
        self.active_overlay_mode = OVERLAY_NONE
        self._overlay_cache_key = None
        self._overlay_cache_data = None

    def open_briefing(self) -> None:
        self.show_briefing = True

    def dismiss_briefing(self) -> None:
        self.show_briefing = False

    def toggle_grid_overlay(self) -> None:
        visible = self.map_view.toggle_grid()
        self.btn_grid_toggle.text = "Grid: On [G]" if visible else "Grid: Off [G]"
        self.btn_grid_toggle.active = visible

    def attach_interventions_panel(self, panel: object) -> None:
        self.interventions_panel = panel
        self._layout(self._win_w, self._win_h)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.show_briefing:
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE):
                self.dismiss_briefing()
                return
            self.btn_briefing_skip.handle_event(event)
            self.btn_briefing_start.handle_event(event)
            return

        if self.interventions_panel is not None and self.interventions_panel.has_open_modal():
            self.interventions_panel.handle_modal_event(event)
            return

        self.nav_bar.handle_event(event)
        self.btn_toggle_guide.handle_event(event)
        self.btn_grid_toggle.handle_event(event)
        self.btn_briefing_open.handle_event(event)
        for _, ov_btn in self.overlay_buttons:
            if ov_btn.handle_event(event):
                return

        if self.interventions_panel is not None:
            if self.interventions_panel.handle_event(event):
                return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_h:
                self.open_briefing()
                return
            if event.key == pygame.K_g:
                self.toggle_grid_overlay()
                return
            if event.key == pygame.K_v:
                self.cycle_risk_overlay()
                return
            self._handle_keyboard_navigation(event.key)

        clicked = self.map_view.handle_event(event, self.city_state)
        if clicked is not None:
            if self.on_tile_inspected_fn is not None:
                self.on_tile_inspected_fn()
            if self.interventions_panel is not None and self.interventions_panel.is_placement_mode():
                self.interventions_panel.request_tile_deployment(clicked[0], clicked[1])
                return
            if self.on_play_sfx is not None:
                self.on_play_sfx("tile_select")
            tile = self.city_state.get_selected_tile()
            if tile:
                self.toast.show(
                    f"Tile ({tile.row}, {tile.col}) • {tile.display_type} ({tile.district_id})",
                    kind="info",
                    duration=1.6,
                )

    def _handle_keyboard_navigation(self, key: int) -> None:
        if self.city_state.selected_tile is None:
            self.city_state.selected_tile = (0, 0)
            return
        r, c = self.city_state.selected_tile
        if key == pygame.K_UP:
            r = max(0, r - 1)
        elif key == pygame.K_DOWN:
            r = min(self.city_state.grid_size - 1, r + 1)
        elif key == pygame.K_LEFT:
            c = max(0, c - 1)
        elif key == pygame.K_RIGHT:
            c = min(self.city_state.grid_size - 1, c + 1)
        else:
            return
        self.city_state.selected_tile = (r, c)

    def update(self, dt: float) -> None:
        self.nav_bar.update(dt, SCREEN_PREPARATION)
        self.map_view.update(dt)
        mouse_pos = pygame.mouse.get_pos()

        if self.show_briefing:
            self.btn_briefing_skip.update(dt, mouse_pos)
            self.btn_briefing_start.update(dt, mouse_pos)
            return

        self.btn_grid_toggle.active = self.map_view.show_grid
        self.btn_grid_toggle.update(dt, mouse_pos)
        self.btn_briefing_open.update(dt, mouse_pos)
        for mode_id, ov_btn in self.overlay_buttons:
            ov_btn.active = self.active_overlay_mode == mode_id
            ov_btn.update(dt, mouse_pos)
        if self.guided_tracker is not None and self.guided_tracker.enabled and not self.guided_tracker.skipped:
            self.btn_toggle_guide.text = "Skip Guide"
        else:
            self.btn_toggle_guide.text = "Replay Guide"
        self.btn_toggle_guide.update(dt, mouse_pos)
        if self.city_state.countdown_seconds > 0:
            self.city_state.countdown_seconds = max(0.0, self.city_state.countdown_seconds - dt)
            if self.city_state.countdown_seconds <= 15 and not self._countdown_alerted:
                self._countdown_alerted = True
                if self.on_play_sfx is not None:
                    self.on_play_sfx("warning")
                self.toast.show("Monsoon arrival imminent! Finalize interventions or start storm.", kind="warning")
        if self.interventions_panel is not None:
            self.interventions_panel.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        if surface.get_size() != (self._win_w, self._win_h):
            self._layout(*surface.get_size())
        surface.fill(COLORS.BG_DEEP)

        self.nav_bar.draw(
            surface,
            city_name=self.city_state.city_name,
            budget_lakhs=self.city_state.budget_lakhs,
            initial_budget_lakhs=self.city_state.initial_budget_lakhs,
            countdown_seconds=self.city_state.countdown_seconds,
            mission_label=self.city_state.active_mission_title,
        )

        # Persistent Commissioner Objective & Guidance Strip (y=68..106)
        self._draw_guidance_strip(surface)

        # Left column: 15x15 city map + risk overlay pills + compact legend below
        overlay_data = self.get_active_overlay_data()
        placement_map = (
            self.interventions_panel.get_placement_eligibility_map()
            if self.interventions_panel is not None and self.interventions_panel.is_placement_mode()
            else overlay_data.get("placement_eligibility")
        )
        deploy_flash = (
            self.interventions_panel.get_deployment_flash()
            if self.interventions_panel is not None
            else None
        )
        comp_markers, best_marker = (
            self.interventions_panel.get_comparison_markers()
            if self.interventions_panel is not None
            else ([], None)
        )
        self.map_view.draw(
            surface,
            self.city_state,
            heatmap_matrix=overlay_data.get("heatmap_matrix"),
            placement_eligibility=placement_map,
            deployment_flash=deploy_flash,
            comparison_markers=comp_markers or None,
            best_marker=best_marker,
        )
        for _, ov_btn in self.overlay_buttons:
            ov_btn.draw(surface)
        self._draw_legend(surface, overlay_data)

        # Right column:
        # Row 1 (y=114..216): Budget Ledger, Weather & Infrastructure Status strip
        self._draw_status_strip(surface)

        # Row 2 (y=222..374): Selected Tile Inspector + Selected District Info
        self._draw_tile_and_district_inspector(surface)

        # Row 3 (y=382..740): Protection Planning Cards & Ledger Panel
        if self.interventions_panel is not None:
            self.interventions_panel.draw(surface)
        else:
            inter_rect = pygame.Rect(588, 376, 668, 364)
            draw_panel(
                surface,
                inter_rect,
                header_title="Flood Prevention Interventions",
                accent_color=COLORS.ACCENT_GREEN,
            )
            msg = get_font(14).render(
                "Intervention actions will be enabled in Phase 5.",
                True,
                COLORS.TEXT_SECONDARY,
            )
            surface.blit(msg, (inter_rect.x + 20, inter_rect.y + 58))

        if self.show_briefing:
            self._draw_briefing_overlay(surface)
        elif self.interventions_panel is not None and self.interventions_panel.has_open_modal():
            self.interventions_panel.draw_modals(surface)

    def _draw_legend(self, surface: pygame.Surface, overlay_data: Optional[dict[str, Any]] = None) -> None:
        legend_panel = self._legend_rect
        active_spec = (
            self.interventions_panel.get_active_spec()
            if self.interventions_panel is not None and self.interventions_panel.is_placement_mode()
            else None
        )
        if active_spec is not None:
            is_cmp = bool(getattr(self.interventions_panel, "compare_mode", False))
            hdr = (
                f"COMPARE: {active_spec.name} ({len(self.interventions_panel.comparison_candidates)}/3)"
                if is_cmp
                else f"PLACE: {active_spec.name} (₹{active_spec.cost_lakhs}L)"
            )
            draw_panel(
                surface,
                legend_panel,
                header_title=hdr,
                accent_color=COLORS.ACCENT_BLUE,
                radius=10,
            )
            self.btn_grid_toggle.draw(surface)
            self.btn_briefing_open.draw(surface)
            swatch_elig = pygame.Rect(legend_panel.x + 18, legend_panel.y + 44, 16, 16)
            pygame.draw.rect(surface, (24, 224, 152), swatch_elig, border_radius=3)
            pygame.draw.rect(surface, (110, 255, 200), swatch_elig, width=1, border_radius=3)
            lbl_elig = (
                "Eligible Target (Click up to 3 to Compare)"
                if is_cmp
                else "Eligible Target (Click for Simulator Preview)"
            )
            surface.blit(
                get_font(12, bold=True).render(lbl_elig, True, COLORS.ACCENT_GREEN_BRIGHT),
                (swatch_elig.right + 8, swatch_elig.y - 1),
            )
            surface.blit(
                get_font(12).render(f"Action: {active_spec.target_label}   •   Press [Esc] to Cancel", True, COLORS.TEXT_SECONDARY),
                (legend_panel.x + 18, legend_panel.y + 72),
            )
            return

        if overlay_data is not None and overlay_data.get("mode", OVERLAY_NONE) != OVERLAY_NONE:
            draw_panel(
                surface,
                legend_panel,
                header_title=f"Overlay: {self.get_active_overlay_label()}",
                accent_color=COLORS.ACCENT_BLUE,
                radius=10,
            )
            self.btn_grid_toggle.draw(surface)
            self.btn_briefing_open.draw(surface)
            lx = legend_panel.x + 18
            ly = legend_panel.y + 44
            for lbl_txt, col in overlay_data.get("legend", []):
                swatch = pygame.Rect(lx, ly + 1, 14, 14)
                pygame.draw.rect(surface, col, swatch, border_radius=3)
                pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, swatch, width=1, border_radius=3)
                ts = get_font(12, bold=True).render(lbl_txt, True, COLORS.TEXT_PRIMARY)
                surface.blit(ts, (lx + 20, ly - 1))
                lx += ts.get_width() + 34
            surface.blit(
                get_font(12).render(str(overlay_data.get("stats_line", "")), True, COLORS.TEXT_SECONDARY),
                (legend_panel.x + 18, legend_panel.y + 72),
            )
            return

        draw_panel(surface, legend_panel, header_title="Map Legend • Click/Arrows to Select", radius=10)
        self.btn_grid_toggle.draw(surface)
        self.btn_briefing_open.draw(surface)
        items = [
            ("residential", "Residential"),
            ("road", "Road"),
            ("park", "Park / Green"),
            ("drainage", "Drainage"),
            ("empty", "Empty Plot"),
            ("water", "Water Channel"),
        ]
        for idx, (key, label) in enumerate(items):
            col_idx = idx % 3
            row_idx = idx // 3
            lx = legend_panel.x + 18 + col_idx * 176
            ly = legend_panel.y + 44 + row_idx * 26
            swatch = pygame.Rect(lx, ly, 15, 15)
            pygame.draw.rect(surface, TILE_BASE_COLORS[key], swatch, border_radius=3)
            pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, swatch, width=1, border_radius=3)
            txt = get_font(12).render(label, True, COLORS.TEXT_PRIMARY)
            surface.blit(txt, (lx + 22, ly - 1))

    def _draw_guidance_strip(self, surface: pygame.Surface) -> None:
        strip = pygame.Rect(24, 68, self._win_w - 48, 38)
        if self.get_stage_guidance_fn is not None:
            guidance = self.get_stage_guidance_fn()
        else:
            active_spec = self.interventions_panel.get_active_spec() if self.interventions_panel is not None else None
            guidance = get_commissioner_stage_guidance(
                self.city_state,
                SCREEN_PREPARATION,
                active_placement_name=active_spec.name if active_spec else None,
                active_placement_cost=active_spec.cost_lakhs if active_spec else None,
            )

        bg_c = (44, 34, 18) if guidance.locked_or_active_storm else (16, 36, 62)
        bd_c = COLORS.WARNING if guidance.locked_or_active_storm else COLORS.ACCENT_BLUE
        pygame.draw.rect(surface, bg_c, strip, border_radius=9)
        pygame.draw.rect(surface, bd_c, strip, width=1, border_radius=9)

        pill_txt = f"STAGE {guidance.stage_number}/7 • {guidance.stage_title.upper()}"
        pill_rect = draw_badge(
            surface,
            (strip.x + 10, strip.y + 7),
            pill_txt,
            (22, 58, 96) if not guidance.locked_or_active_storm else (66, 44, 18),
            COLORS.ACCENT_GREEN_BRIGHT if not guidance.locked_or_active_storm else COLORS.WARNING,
            font_size=12,
            padding_x=8,
            padding_y=2,
        )
        if self.guided_tracker is not None and self.guided_tracker.enabled and not self.guided_tracker.skipped:
            _, tip = self.guided_tracker.current_tip()
            msg = f"GUIDED TIP: {tip}"
        else:
            msg = guidance.next_action

        msg_x = pill_rect.right + 12
        max_w = self.btn_toggle_guide.rect.left - msg_x - 14
        font_g = get_font(12, bold=True)
        while font_g.size(msg)[0] > max_w and len(msg) > 16:
            msg = msg[:-4] + "..."
        surface.blit(font_g.render(msg, True, COLORS.TEXT_PRIMARY), (msg_x, strip.y + 11))
        self.btn_toggle_guide.draw(surface)

    def _draw_status_strip(self, surface: pygame.Surface) -> None:
        # Card A: Authoritative Budget Spending Ledger & Countdown
        ledger = self.city_state.get_protection_ledger()
        gap = 10
        w_budget = int((self._rw - gap * 2) * 0.41)
        w_weather = int((self._rw - gap * 2) * 0.30)
        w_infra = self._rw - gap * 2 - w_budget - w_weather
        budget_card = pygame.Rect(self._rx, 114, w_budget, 106)
        draw_panel(
            surface,
            budget_card,
            header_title="Budget & Ledger",
            accent_color=COLORS.WARNING if ledger["plan_locked"] else COLORS.ACCENT_GREEN,
        )
        f_b = get_font(12, bold=True)
        surface.blit(
            f_b.render(
                f"INITIAL: ₹{ledger['starting_budget_lakhs']}L  •  SPENT: ₹{ledger['total_spent_lakhs']}L",
                True,
                COLORS.TEXT_SECONDARY,
            ),
            (budget_card.x + 12, budget_card.y + 39),
        )
        rem_col = (
            COLORS.ACCENT_GREEN_BRIGHT
            if ledger["remaining_budget_lakhs"] > 30
            else COLORS.WARNING
            if ledger["remaining_budget_lakhs"] > 0
            else COLORS.DANGER
        )
        surface.blit(
            get_font(16, bold=True).render(
                f"REMAINING: ₹{ledger['remaining_budget_lakhs']}L",
                True,
                rem_col,
            ),
            (budget_card.x + 12, budget_card.y + 56),
        )
        spent_ratio = ledger["total_spent_lakhs"] / max(1, ledger["starting_budget_lakhs"])
        draw_progress_bar(
            surface,
            pygame.Rect(budget_card.x + 12, budget_card.y + 78, w_budget - 24, 7),
            spent_ratio,
            fill_color=COLORS.WARNING if spent_ratio > 0.75 else COLORS.ACCENT_BLUE,
        )
        mins = max(0, int(self.city_state.countdown_seconds) // 60)
        secs = max(0, int(self.city_state.countdown_seconds) % 60)
        cd_text = get_font(12, bold=True).render(
            f"T-{mins:02d}:{secs:02d}"
            + ("  •  LOCKED" if ledger["plan_locked"] else f"  •  {int(round(spent_ratio * 100))}% Spent"),
            True,
            COLORS.WARNING if ledger["plan_locked"] else COLORS.TEXT_SECONDARY,
        )
        surface.blit(cd_text, (budget_card.x + 12, budget_card.y + 87))

        # Card B: Current Weather
        weather_card = pygame.Rect(budget_card.right + gap, 114, w_weather, 106)
        alert_styles = {
            "BLUE": ((20, 48, 76), COLORS.ACCENT_BLUE),
            "GREEN": ((18, 56, 44), COLORS.ACCENT_GREEN_BRIGHT),
            "ORANGE": ((72, 46, 16), COLORS.WARNING),
            "RED": ((78, 26, 28), COLORS.DANGER),
            "CRITICAL": ((92, 18, 26), COLORS.DANGER),
        }
        badge_bg, badge_fg = alert_styles.get(
            str(self.city_state.alert_level).upper(),
            ((72, 46, 16), COLORS.WARNING),
        )
        draw_panel(surface, weather_card, header_title="Monsoon Weather", accent_color=badge_fg)
        draw_badge(
            surface,
            (weather_card.x + 12, weather_card.y + 40),
            f"{self.city_state.alert_level} ALERT",
            badge_bg,
            badge_fg,
            font_size=12,
            padding_x=8,
            padding_y=2,
        )
        w_surf = get_font(12, bold=True).render(self.city_state.weather_label, True, COLORS.TEXT_PRIMARY)
        r_surf = get_font(12).render(f"Forecast: {self.city_state.rainfall_mm:.0f} mm", True, COLORS.ACCENT_BLUE)
        surface.blit(w_surf, (weather_card.x + 12, weather_card.y + 66))
        surface.blit(r_surf, (weather_card.x + 12, weather_card.y + 84))

        # Card C: Infrastructure Status
        infra_card = pygame.Rect(weather_card.right + gap, 114, w_infra, 106)
        draw_panel(surface, infra_card, header_title="Infrastructure", accent_color=COLORS.ACCENT_BLUE)
        infra = self.city_state.get_infrastructure_status()
        readiness_txt = get_font(18, bold=True).render(f"{infra['readiness_pct']}% Ready", True, COLORS.ACCENT_BLUE)
        surface.blit(readiness_txt, (infra_card.x + 12, infra_card.y + 40))
        draw_progress_bar(
            surface,
            pygame.Rect(infra_card.x + 12, infra_card.y + 66, w_infra - 24, 7),
            infra["readiness_pct"] / 100.0,
            fill_color=COLORS.ACCENT_BLUE,
        )
        stat_line = get_font(12).render(
            f"Drains {infra['clean_drains']}/{infra['total_drains']} • Ponds {infra['retention_ponds']}",
            True,
            COLORS.TEXT_SECONDARY,
        )
        surface.blit(stat_line, (infra_card.x + 12, infra_card.y + 81))

    def _draw_tile_and_district_inspector(self, surface: pygame.Surface) -> None:
        # Selected Tile Inspector (left half of right column)
        half_w = (self._rw - 12) // 2
        tile_card = pygame.Rect(self._rx, 226, half_w, 162)
        draw_panel(surface, tile_card, header_title="Selected Tile Inspector", accent_color=COLORS.ACCENT_BLUE)
        tile: Optional[TileState] = self.city_state.get_selected_tile()

        if tile is None:
            hint = get_font(13).render("Click any map tile to inspect properties.", True, COLORS.TEXT_SECONDARY)
            surface.blit(hint, (tile_card.x + 14, tile_card.y + 52))
        else:
            accent = DISTRICT_ACCENTS.get(tile.district_id, COLORS.ACCENT_BLUE)
            draw_badge(
                surface,
                (tile_card.x + 14, tile_card.y + 40),
                f"({tile.row}, {tile.col}) • {tile.district_id}",
                (22, 38, 64),
                accent,
                font_size=12,
                padding_x=8,
                padding_y=2,
            )
            type_lbl = get_font(15, bold=True).render(tile.display_type, True, COLORS.TEXT_PRIMARY)
            surface.blit(type_lbl, (tile_card.x + 14, tile_card.y + 66))

            drain_status = "N/A"
            if tile.tile_type == "drainage":
                drain_status = "CLOGGED" if tile.drain_clogged else "CLEAN"

            details = [
                f"Elev: {tile.elevation_m:.2f} m  •  Drain Cap: {int(tile.drainage_capacity * 100)}%"
                + (f" ({drain_status})" if tile.tile_type == "drainage" else ""),
                f"Residents: {0 if tile.residents_relocated else tile.population} "
                + ("(Evacuated)" if tile.residents_relocated else f"({tile.households} homes)"),
            ]
            y = tile_card.y + 90
            for ln in details:
                surface.blit(get_font(12).render(ln, True, COLORS.TEXT_SECONDARY), (tile_card.x + 14, y))
                y += 18

            if tile.interventions_applied:
                tag = ", ".join(tile.interventions_applied)
                surface.blit(
                    get_font(12, bold=True).render(f"Upgrades: {tag}", True, COLORS.ACCENT_GREEN_BRIGHT),
                    (tile_card.x + 14, tile_card.bottom - 24),
                )
            elif tile.tile_type == "drainage" and tile.drain_clogged:
                surface.blit(get_font(12, bold=True).render("[1] Clean Drains (₹8L) -> 92% cap", True, COLORS.WARNING), (tile_card.x + 14, tile_card.bottom - 24))
            elif tile.tile_type in ("empty", "park") and not tile.has_retention_pond:
                surface.blit(get_font(12, bold=True).render("[2] Retention Pond (₹18L) adds storage", True, COLORS.ACCENT_GREEN_BRIGHT), (tile_card.x + 14, tile_card.bottom - 24))
            elif tile.tile_type == "road" and not tile.road_raised:
                surface.blit(get_font(12, bold=True).render("[3] Raise Road (₹12L) adds +0.90m", True, COLORS.ACCENT_BLUE), (tile_card.x + 14, tile_card.bottom - 24))
            elif tile.tile_type == "residential" and not tile.residents_relocated:
                surface.blit(get_font(12, bold=True).render("[4] Relocate (₹15L) cuts exposure", True, COLORS.ACCENT_GREEN_BRIGHT), (tile_card.x + 14, tile_card.bottom - 24))

        # District Info Panel (right half of right column)
        dist_card = pygame.Rect(tile_card.right + 12, 226, self._rw - half_w - 12, 162)
        active_district_id = tile.district_id if tile else "CENTRAL"
        d_info = self.city_state.get_district_info(active_district_id)
        d_stats = self.city_state.get_district_stats(active_district_id)
        d_accent = DISTRICT_ACCENTS.get(active_district_id, COLORS.ACCENT_BLUE)

        draw_panel(
            surface,
            dist_card,
            header_title="District Intelligence",
            accent_color=d_accent,
        )
        d_name = get_font(15, bold=True).render(d_info.name, True, d_accent)
        d_sub = get_font(12).render(d_info.subtitle, True, COLORS.TEXT_SECONDARY)
        surface.blit(d_name, (dist_card.x + 14, dist_card.y + 40))
        surface.blit(d_sub, (dist_card.x + 14, dist_card.y + 60))

        summary = (
            f"Avg Elev: {d_stats['avg_elevation_m']} m  •  Pop: {d_stats['active_population']:,}\n"
            f"Clogged: {d_stats['clogged_drains']}/{d_stats['drain_count']}  •  Ponds: {d_stats['retention_ponds']}  •  Raised: {d_stats['raised_roads']}"
        )
        draw_text_wrapped(
            surface,
            summary,
            get_font(12),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(dist_card.x + 14, dist_card.y + 80, dist_card.width - 28, 40),
            line_spacing=2,
        )
        draw_text_wrapped(
            surface,
            d_info.description,
            get_font(12),
            COLORS.TEXT_MUTED,
            pygame.Rect(dist_card.x + 14, dist_card.y + 122, dist_card.width - 28, 36),
            line_spacing=2,
        )

    def _draw_briefing_overlay(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        overlay = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 212))
        surface.blit(overlay, (0, 0))

        data = build_commissioner_briefing_data(self.city_state)
        infra = data["infra"]
        modal = pygame.Rect(w // 2 - 460, max(54, h // 2 - 294), 920, 584)
        draw_panel(
            surface,
            modal,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.ACCENT_BLUE,
            radius=16,
            header_title=f"Mission Briefing — {self.city_state.active_mission_title}",
            accent_color=COLORS.ACCENT_GREEN,
        )

        # Live Weather & Readiness Summary Banner
        banner = pygame.Rect(modal.x + 24, modal.y + 46, modal.width - 48, 66)
        pygame.draw.rect(surface, COLORS.PANEL, banner, border_radius=12)
        pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, banner, width=1, border_radius=12)

        alert_col = (
            COLORS.DANGER
            if data["alert_level"] in ("RED", "CRITICAL")
            else COLORS.WARNING
            if data["alert_level"] == "ORANGE"
            else COLORS.ACCENT_BLUE
        )
        draw_badge(
            surface,
            (banner.x + 16, banner.y + 12),
            f"{data['alert_level']} ALERT • {data['severity'].upper()} ({data['rainfall_mm']:.0f} mm)",
            bg_color=(48, 28, 36) if data["alert_level"] in ("RED", "CRITICAL") else (22, 46, 78),
            text_color=alert_col,
            font_size=12,
        )
        surface.blit(
            get_font(13, bold=True).render(
                f"Forecast: {data['weather_label']}   |   Priority Focus: {data['most_vulnerable_district']}",
                True,
                COLORS.TEXT_PRIMARY,
            ),
            (banner.x + 16, banner.y + 40),
        )
        right_summary = (
            f"Budget: ₹{data['budget_lakhs']}L / ₹{data['initial_budget_lakhs']}L   |   "
            f"Readiness: {infra['readiness_pct']}%   |   "
            f"Clogged Drains: {infra['clogged_drains']}/{infra['total_drains']}"
        )
        rs_surf = get_font(12, bold=True).render(right_summary, True, COLORS.ACCENT_GREEN_BRIGHT)
        surface.blit(rs_surf, (banner.right - rs_surf.get_width() - 16, banner.y + 24))

        # Left column: Mission Objective + Vulnerable Districts (live ranked)
        left_col = pygame.Rect(modal.x + 24, banner.bottom + 14, 428, 382)
        draw_panel(
            surface,
            left_col,
            bg_color=COLORS.PANEL,
            border_color=COLORS.BORDER,
            radius=12,
            header_title="1. Mission & Vulnerable Districts",
            accent_color=COLORS.ACCENT_BLUE,
        )
        base_hh = self.city_state.baseline_affected_households
        base_phrase = (
            f" Unprepared baseline: {base_hh:,} exposed homes."
            if base_hh is not None
            else ""
        )
        draw_text_wrapped(
            surface,
            f"{self.city_state.active_mission_objective}{base_phrase}",
            get_font(12),
            COLORS.TEXT_SECONDARY,
            pygame.Rect(left_col.x + 16, left_col.y + 44, left_col.width - 32, 60),
            line_spacing=3,
        )

        f_d_title = get_font(13, bold=True)
        f_d_sub = get_font(12)
        card_y = left_col.y + 112
        for idx, drow in enumerate(data["district_rows"]):
            card = pygame.Rect(left_col.x + 14, card_y + idx * 86, left_col.width - 28, 76)
            accent = DISTRICT_ACCENTS.get(str(drow["id"]), COLORS.ACCENT_BLUE)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, card, border_radius=10)
            pygame.draw.rect(surface, accent, card, width=2 if idx == 0 else 1, border_radius=10)
            rank_tag = "MOST VULNERABLE" if idx == 0 else f"PRIORITY {idx + 1}"
            surface.blit(
                f_d_title.render(f"{drow['name']} ({rank_tag})", True, accent),
                (card.x + 12, card.y + 10),
            )
            surface.blit(
                f_d_sub.render(
                    f"Avg Elev: {drow['avg_elevation_m']:.1f} m  |  Active Pop: {drow['active_population']:,}  |  Clogged: {drow['clogged_drains']}/{drow['drain_count']}",
                    True,
                    COLORS.TEXT_PRIMARY,
                ),
                (card.x + 12, card.y + 32),
            )
            surface.blit(
                f_d_sub.render(str(drow["risk_note"]), True, COLORS.TEXT_SECONDARY),
                (card.x + 12, card.y + 52),
            )

        # Right column: Budget Trade-offs & Workflow
        right_col = pygame.Rect(left_col.right + 16, banner.bottom + 14, 428, 382)
        draw_panel(
            surface,
            right_col,
            bg_color=COLORS.PANEL,
            border_color=COLORS.BORDER,
            radius=12,
            header_title="2. Interventions & Decision Workflow",
            accent_color=COLORS.ACCENT_GREEN,
        )
        trades = [
            ("[1] Clean Drains — ₹8L", "Unclogs blocked drains locally; great early value.", COLORS.ACCENT_BLUE),
            ("[2] Build Retention Pond — ₹18L", "Converts Empty/Park into high-capacity surge basin.", COLORS.ACCENT_GREEN_BRIGHT),
            ("[3] Raise Road — ₹12L", "Elevates transit corridors (+0.45 m) above flood crest.", COLORS.WARNING),
            ("[4] Relocate Residents — ₹15L", "Evacuates households on severe flood-prone residential blocks.", (251, 146, 60)),
        ]
        ty = right_col.y + 44
        for idx, (head, desc, col) in enumerate(trades):
            box = pygame.Rect(right_col.x + 14, ty + idx * 62, right_col.width - 28, 54)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, box, border_radius=9)
            pygame.draw.rect(surface, col, box, width=1, border_radius=9)
            surface.blit(f_d_title.render(head, True, col), (box.x + 12, box.y + 8))
            surface.blit(f_d_sub.render(desc, True, COLORS.TEXT_PRIMARY), (box.x + 12, box.y + 30))

        flow_box = pygame.Rect(right_col.x + 14, right_col.bottom - 76, right_col.width - 28, 62)
        pygame.draw.rect(surface, (16, 44, 62), flow_box, border_radius=10)
        pygame.draw.rect(surface, COLORS.ACCENT_TEAL, flow_box, width=1, border_radius=10)
        draw_text_wrapped(
            surface,
            "Recommended Flow: Inspect Risks in AI Intelligence -> Verify Savings in What-If -> Launch Storm Sim -> Review Resilience Score.",
            get_font(12, bold=True),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(flow_box.x + 12, flow_box.y + 10, flow_box.width - 24, 44),
            line_spacing=3,
        )

        self.btn_briefing_skip.draw(surface)
        self.btn_briefing_start.draw(surface)
