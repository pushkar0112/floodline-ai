"""Screen 6: Storm Simulation with animated rainfall and progressive flood-depth rendering."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
import numpy as np
import pygame

from game.city_map import DISTRICT_ACCENTS
from game.game_state import CityState
from game.guidance import build_storm_instructions
from game.map_renderer import create_map_view
from game.monsoon_weather import MonsoonWeatherOverlay
from game.settings import (
    COLORS,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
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
)
from simulation.flood_engine import (
    compute_storm_summary,
    normalize_simulation_output,
    run_flood_simulation,
)


class StormSimulationScreen:
    """Visual storm animation player consuming water-depth steps from flood_engine."""

    def __init__(
        self,
        city_state: CityState,
        toast: ToastManager,
        on_navigate: Callable[[str], None],
        on_save: Optional[Callable[[], None]] = None,
        map_renderer_mode: Optional[str] = None,
        on_play_sfx: Optional[Callable[[str], None]] = None,
        on_start_rain_ambience: Optional[Callable[[float], None]] = None,
        on_stop_rain_ambience: Optional[Callable[[], None]] = None,
        on_expand_map: Optional[Callable[[], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.toast = toast
        self.on_navigate = on_navigate
        self.on_play_sfx = on_play_sfx
        self.on_start_rain_ambience = on_start_rain_ambience
        self.on_stop_rain_ambience = on_stop_rain_ambience
        self.on_expand_map = on_expand_map
        self._thunder_timer = 0.0
        self._win_w = WINDOW_WIDTH
        self._win_h = 760
        self.nav_bar = TopNavBar(on_navigate=on_navigate, on_save=on_save)
        self.map_view = create_map_view(
            origin_x=24,
            origin_y=114,
            tile_size=34,
            width=550,
            height=506,
            mode=map_renderer_mode,
            show_grid=False,
            on_expand=on_expand_map,
        )

        self.sim_data: Optional[dict[str, Any]] = None
        self.total_steps = 12
        self.step_duration = 0.65
        self.elapsed = 0.0
        self.is_running = False
        self.is_complete = False
        self.current_depth_grid: np.ndarray = np.zeros(
            (city_state.grid_size, city_state.grid_size),
            dtype=np.float32,
        )
        self.live_summary: dict[str, Any] = compute_storm_summary(
            self.city_state,
            self.current_depth_grid,
        )
        self._rain_time = 0.0
        self.weather_overlay = MonsoonWeatherOverlay()

        self.btn_start = Button(
            rect=pygame.Rect(588, 668, 198, 52),
            text="Start Storm",
            on_click=self.start_storm,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=15,
        )
        self.btn_pause = Button(
            rect=pygame.Rect(798, 668, 146, 52),
            text="Pause",
            on_click=self.toggle_pause,
            font_size=14,
        )
        self.btn_results = Button(
            rect=pygame.Rect(956, 668, 174, 52),
            text="View Results",
            on_click=self._go_to_results,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=14,
            enabled=False,
        )
        self.btn_back = Button(
            rect=pygame.Rect(1142, 668, 114, 52),
            text="Back",
            on_click=lambda: self.on_navigate(SCREEN_PREPARATION),
            font_size=13,
        )
        self.buttons = [self.btn_start, self.btn_pause, self.btn_results, self.btn_back]

        # Precompute deterministic raindrop seeds for multi-intensity monsoon rain
        self._drops = [
            ((i * 73) % 540, (i * 139) % 520, 280 + (i % 6) * 55)
            for i in range(140)
        ]
        self._layout(self._win_w, self._win_h)

    def _layout(self, win_w: int, win_h: int) -> None:
        self._win_w = max(1080, int(win_w))
        self._win_h = max(700, int(win_h))
        self.nav_bar.set_width(self._win_w)

        map_w = max(550, int((self._win_w - 64) * 0.45))
        prog_h = 114
        prog_y = self._win_h - prog_h - 14
        map_h = max(486, prog_y - 122)
        self._map_w = map_w
        self._prog_rect = pygame.Rect(24, prog_y, map_w, prog_h)
        self._rx = 24 + map_w + 16
        self._rw = max(560, self._win_w - 24 - self._rx)

        if hasattr(self.map_view, "set_bounds"):
            self.map_view.set_bounds(24, 114, map_w, map_h)

        by = self._win_h - 72
        gap = 12
        w_start = int((self._rw - gap * 3) * 0.30)
        w_pause = int((self._rw - gap * 3) * 0.22)
        w_res = int((self._rw - gap * 3) * 0.28)
        w_back = self._rw - gap * 3 - w_start - w_pause - w_res
        self.btn_start.rect = pygame.Rect(self._rx, by, w_start, 52)
        self.btn_pause.rect = pygame.Rect(self.btn_start.rect.right + gap, by, w_pause, 52)
        self.btn_results.rect = pygame.Rect(self.btn_pause.rect.right + gap, by, w_res, 52)
        self.btn_back.rect = pygame.Rect(self.btn_results.rect.right + gap, by, w_back, 52)

    def on_resize(self, win_w: int, win_h: int) -> None:
        self._layout(win_w, win_h)

    def get_water_matrix(self) -> np.ndarray:
        return self.current_depth_grid

    def draw_weather_in_bounds(self, surface: pygame.Surface, clip: pygame.Rect) -> None:
        if (self.is_running or self.is_complete) and getattr(self.map_view, "weather_enabled", True):
            self.weather_overlay.enabled = True
            self.weather_overlay.draw(
                surface,
                clip,
                rainfall_mm=self.city_state.rainfall_mm,
                progress=self._storm_progress(),
                active=True,
            )

    def update_simulation_only(self, dt: float) -> None:
        """Advance storm simulation & weather state while Full Map Mode owns the viewport."""
        self.update(dt)

    def set_map_renderer_mode(self, mode: str) -> None:
        show_grid = bool(getattr(self.map_view, "show_grid", False))
        map_w = max(550, int((self._win_w - 64) * 0.45))
        prog_y = self._win_h - 114 - 14
        map_h = max(486, prog_y - 122)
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

    def reset_view(self) -> None:
        if self.on_stop_rain_ambience is not None:
            self.on_stop_rain_ambience()
        self._thunder_timer = 0.0
        self.sim_data = None
        self.elapsed = 0.0
        self.is_running = False
        self.is_complete = False
        self.current_depth_grid = np.zeros(
            (self.city_state.grid_size, self.city_state.grid_size),
            dtype=np.float32,
        )
        self.city_state.reset_water_depths()
        self.live_summary = compute_storm_summary(self.city_state, self.current_depth_grid)
        self.btn_start.text = "Start Storm"
        self.btn_pause.text = "Pause"
        self.btn_results.enabled = False

    def start_storm(self) -> None:
        if self.city_state.active_mission_id is not None:
            self.city_state.plan_locked = True
        self.city_state.reset_water_depths()
        exec_error: Optional[str] = None
        try:
            raw_sim = run_flood_simulation(
                self.city_state,
                rainfall_mm=self.city_state.rainfall_mm,
                steps=self.total_steps,
            )
        except Exception as exc:
            raw_sim = {}
            exec_error = f"Flood engine error: {exc}"
        self.sim_data = normalize_simulation_output(
            raw_sim,
            self.city_state,
            rainfall_mm=self.city_state.rainfall_mm,
            steps=self.total_steps,
            fallback_reason=exec_error,
        )
        self.elapsed = 0.0
        self.is_running = True
        self.is_complete = False
        self.current_depth_grid = np.zeros(
            (self.city_state.grid_size, self.city_state.grid_size),
            dtype=np.float32,
        )
        self.live_summary = compute_storm_summary(self.city_state, self.current_depth_grid)
        self.btn_start.text = "Restart Storm"
        self.btn_pause.text = "Pause"
        self.btn_results.enabled = False
        if self.on_start_rain_ambience is not None:
            self.on_start_rain_ambience(self.city_state.rainfall_mm)
        if self.on_play_sfx is not None:
            self.on_play_sfx("thunder" if self.city_state.rainfall_mm >= 375.0 else "click")
        self._thunder_timer = 4.5
        is_demo = self.sim_data.get("is_demo", True)
        fb_reason = self.sim_data.get("fallback_reason")
        if fb_reason:
            self.toast.show(
                f"Demo fallback active: {fb_reason}",
                kind="warning",
                duration=3.2,
            )
        else:
            msg = (
                "Monsoon storm simulation started (using temporary demo flood depths)."
                if is_demo
                else f"Monsoon storm simulation started ({self.sim_data.get('source', 'ENGINE')})."
            )
            self.toast.show(msg, kind="info", duration=2.4)

    def toggle_pause(self) -> None:
        if self.sim_data is None or self.is_complete:
            return
        self.is_running = not self.is_running
        self.btn_pause.text = "Resume" if not self.is_running else "Pause"
        if hasattr(self.map_view, "pause_living_city"):
            self.map_view.pause_living_city(not self.is_running)
        if not self.is_running and self.on_stop_rain_ambience is not None:
            self.on_stop_rain_ambience()
        elif self.is_running and self.on_start_rain_ambience is not None:
            self.on_start_rain_ambience(self.city_state.rainfall_mm)
        if self.on_play_sfx is not None:
            self.on_play_sfx("click")

    def _go_to_results(self) -> None:
        if self.sim_data is None:
            return
        self.city_state.storm_results = self.sim_data["summary"]
        self.on_navigate(SCREEN_RESULTS)

    def _storm_progress(self) -> float:
        if self.sim_data is None:
            return 0.0
        total_duration = self.total_steps * self.step_duration
        return max(0.0, min(1.0, self.elapsed / max(0.001, total_duration)))

    def handle_event(self, event: pygame.event.Event) -> None:
        self.nav_bar.handle_event(event)
        for btn in self.buttons:
            btn.handle_event(event)
        self.map_view.handle_event(event, self.city_state)

        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if self.sim_data is None:
                self.start_storm()
            else:
                self.toggle_pause()

    def update(self, dt: float) -> None:
        self.nav_bar.update(dt, SCREEN_STORM)
        self.map_view.update(dt)

        if (
            self.sim_data is not None
            and abs(float(self.sim_data.get("rainfall_mm", -1.0)) - self.city_state.rainfall_mm) > 1e-6
        ):
            self.reset_view()

        paused = self.sim_data is not None and (not self.is_running) and (not self.is_complete)
        if hasattr(self.map_view, "pause_living_city"):
            self.map_view.pause_living_city(paused)
        weather_on = bool(getattr(self.map_view, "weather_enabled", True))
        self.weather_overlay.enabled = weather_on
        if self.is_running or self.is_complete:
            w_dt = dt if self.is_running else dt * 0.45
            self.weather_overlay.update(w_dt, paused=paused)
        if hasattr(self.map_view, "_inclement_weather"):
            self.map_view._inclement_weather = weather_on and (self.is_running or self.is_complete)

        if self.is_running and self.sim_data is not None and not self.is_complete:
            self._rain_time += dt
            if self.city_state.rainfall_mm >= 300.0:
                self._thunder_timer -= dt
                if self._thunder_timer <= 0.0:
                    self._thunder_timer = 5.0
                    if self.on_play_sfx is not None:
                        self.on_play_sfx("thunder")
            total_duration = self.total_steps * self.step_duration
            self.elapsed = min(total_duration, self.elapsed + dt)
            progress = self.elapsed / total_duration
            frames: list[np.ndarray] = self.sim_data["frames"]

            if self.elapsed >= total_duration:
                self.current_depth_grid = np.array(self.sim_data["final_depth_grid_m"], dtype=np.float32)
                self.live_summary = self.sim_data["summary"]
                self.is_running = False
                self.is_complete = True
                self.btn_results.enabled = True
                self.city_state.storm_results = self.sim_data["summary"]
                if self.on_stop_rain_ambience is not None:
                    self.on_stop_rain_ambience()
                if self.on_play_sfx is not None:
                    score = float(self.live_summary.get("resilience_score", 0))
                    cue = "success" if score >= 65.0 else ("critical" if score < 45.0 else "warning")
                    self.on_play_sfx(cue)
                self.toast.show(
                    "Storm simulation complete! Click 'View Results' for full impact report.",
                    kind="success",
                )
            else:
                exact_idx = progress * (len(frames) - 1)
                lo = int(math.floor(exact_idx))
                hi = min(len(frames) - 1, lo + 1)
                alpha = exact_idx - lo
                self.current_depth_grid = (1.0 - alpha) * frames[lo] + alpha * frames[hi]
                self.live_summary = compute_storm_summary(self.city_state, self.current_depth_grid)

            for r in range(self.city_state.grid_size):
                for c in range(self.city_state.grid_size):
                    self.city_state.grid[r][c].water_depth_m = float(self.current_depth_grid[r, c])
        elif self.is_complete and self.sim_data is not None:
            self._rain_time += dt * 0.35

        mouse_pos = pygame.mouse.get_pos()
        self.btn_pause.enabled = self.sim_data is not None and not self.is_complete
        self.btn_results.enabled = self.is_complete
        for btn in self.buttons:
            btn.update(dt, mouse_pos)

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

        # Demo vs Real simulation mode banner
        is_demo = self.sim_data.get("is_demo", True) if self.sim_data else True
        fb_reason = self.sim_data.get("fallback_reason") if self.sim_data else None
        banner = pygame.Rect(24, 72, self._win_w - 48, 30)
        pygame.draw.rect(surface, (46, 38, 18) if is_demo else (18, 48, 42), banner, border_radius=8)
        pygame.draw.rect(surface, COLORS.WARNING if is_demo else COLORS.ACCENT_GREEN, banner, width=1, border_radius=8)
        if fb_reason:
            mode_prefix = f"DEMO FALLBACK ({fb_reason})"
        elif is_demo:
            mode_prefix = "TEMPORARY DEMO SIMULATION VALUES"
        else:
            mode_prefix = f"CONNECTED FLOOD ENGINE ({self.sim_data.get('source', 'ENGINE')})"
        b_txt = f"{mode_prefix}  •  Rainfall: {self.city_state.rainfall_mm:.0f} mm"
        surface.blit(
            get_font(12, bold=True).render(b_txt, True, COLORS.WARNING if is_demo else COLORS.ACCENT_GREEN_BRIGHT),
            (banner.x + 14, banner.y + 7),
        )

        # City map + water depth overlay
        self.map_view.draw(
            surface,
            self.city_state,
            water_matrix=self.current_depth_grid,
        )

        # Dynamic severity-scaled monsoon weather overlay over map viewport
        if (self.is_running or self.is_complete) and getattr(self.map_view, "weather_enabled", True):
            self._draw_rain_animation(surface)

        # Simulation progress & water-depth legend below map
        self._draw_progress_panel(surface)

        # Right column: live flooded roads/buildings + district flood indicators
        self._draw_live_impact_panel(surface)
        self._draw_district_flood_panel(surface)

        for btn in self.buttons:
            btn.draw(surface)

    def _draw_rain_animation(self, surface: pygame.Surface) -> None:
        clip = self.map_view.bounds
        self.weather_overlay.enabled = bool(getattr(self.map_view, "weather_enabled", True))
        self.weather_overlay.draw(
            surface,
            clip,
            rainfall_mm=self.city_state.rainfall_mm,
            progress=self._storm_progress(),
            active=self.is_running or self.is_complete,
        )

    def _draw_progress_panel(self, surface: pygame.Surface) -> None:
        panel = self._prog_rect
        title, instruction = build_storm_instructions(
            self.city_state,
            self.sim_data,
            self.is_running,
            self.is_complete,
            self.live_summary,
        )
        draw_panel(surface, panel, header_title=title, radius=10)
        ratio = self._storm_progress()
        current_step = int(round(ratio * self.total_steps))
        intensity_pct = int((0.25 + 0.75 * ratio) * 100) if self.sim_data else 0

        status = (
            "COMPLETE — Storm Passed" if self.is_complete
            else f"STORM ACTIVE ({intensity_pct}% intensity)" if self.is_running
            else "PAUSED" if self.sim_data is not None
            else "READY TO LAUNCH"
        )
        surface.blit(get_font(12, bold=True).render(status, True, COLORS.ACCENT_BLUE), (panel.x + 14, panel.y + 38))
        step_surf = get_font(12, bold=True).render(f"Step {current_step} / {self.total_steps}", True, COLORS.TEXT_SECONDARY)
        surface.blit(
            step_surf,
            (panel.right - step_surf.get_width() - 14, panel.y + 38),
        )
        draw_progress_bar(
            surface,
            pygame.Rect(panel.x + 14, panel.y + 56, panel.width - 28, 8),
            ratio,
            fill_color=COLORS.ACCENT_GREEN_BRIGHT if self.is_complete else COLORS.ACCENT_BLUE,
        )
        surface.blit(
            get_font(12).render(instruction, True, COLORS.TEXT_PRIMARY),
            (panel.x + 14, panel.y + 68),
        )

        # Compact water depth legend
        key_items = [
            ("Dry", COLORS.PANEL_ALT),
            ("Slight (0.12m+)", (125, 211, 252)),
            ("Moderate (0.45m+)", (14, 136, 224)),
            ("Deep (0.90m+)", (23, 62, 184)),
        ]
        kx = panel.x + 14
        ky = panel.y + 90
        for lbl, col in key_items:
            pygame.draw.rect(surface, col, pygame.Rect(kx, ky + 1, 11, 11), border_radius=2)
            s = get_font(12).render(lbl, True, COLORS.TEXT_SECONDARY)
            surface.blit(s, (kx + 15, ky - 2))
            kx += s.get_width() + 24

    def _draw_live_impact_panel(self, surface: pygame.Surface) -> None:
        panel = pygame.Rect(self._rx, 114, self._rw, 174)
        draw_panel(surface, panel, header_title="Live Storm Telemetry", accent_color=COLORS.DANGER)

        summary = self.live_summary
        dm_all = summary.get("district_metrics", {})
        peak_land_depth = max((float(dm.get("max_depth_m", 0.0)) for dm in dm_all.values()), default=0.0)

        cards = [
            ("Flooded Tiles", str(summary["flooded_tiles"]), COLORS.ACCENT_BLUE),
            ("Flooded Roads", str(summary["flooded_roads"]), COLORS.WARNING),
            ("Flooded Homes", str(summary["flooded_buildings"]), COLORS.DANGER),
            ("Peak Surge", f"{peak_land_depth:.2f} m", COLORS.ACCENT_BLUE),
        ]
        gap = 12
        cw = (panel.width - 32 - gap * 3) // 4
        for idx, (lbl, val, col) in enumerate(cards):
            box = pygame.Rect(panel.x + 16 + idx * (cw + gap), panel.y + 52, cw, 102)
            draw_panel(surface, box, bg_color=COLORS.PANEL_ALT, radius=10, accent_color=col)
            surface.blit(get_font(12).render(lbl, True, COLORS.TEXT_SECONDARY), (box.x + 12, box.y + 18))
            surface.blit(get_font(24, bold=True).render(val, True, col), (box.x + 12, box.y + 48))

    def _draw_district_flood_panel(self, surface: pygame.Surface) -> None:
        dist_h = max(340, (self._win_h - 86) - 302)
        panel = pygame.Rect(self._rx, 302, self._rw, dist_h)
        draw_panel(surface, panel, header_title="District-Level Flood Indicators", accent_color=COLORS.ACCENT_BLUE)

        dm_all = self.live_summary.get("district_metrics", {})
        card_h = max(86, min(110, (dist_h - 74) // 3))
        row_step = card_h + 10
        y = panel.y + 48
        for d in self.city_state.districts:
            accent = DISTRICT_ACCENTS.get(d.id, COLORS.ACCENT_BLUE)
            dm = dm_all.get(
                d.id,
                {"flooded_tiles": 0, "land_tiles": 0, "mean_depth_m": 0.0, "max_depth_m": 0.0},
            )
            mean_d = float(dm["mean_depth_m"])
            max_d = float(dm["max_depth_m"])
            flood_cnt = int(dm["flooded_tiles"])
            land_cnt = int(dm.get("land_tiles", 75))

            card = pygame.Rect(panel.x + 16, y, panel.width - 32, card_h)
            draw_panel(surface, card, bg_color=COLORS.PANEL_ALT, radius=10, accent_color=accent)

            surface.blit(get_font(15, bold=True).render(d.name, True, accent), (card.x + 14, card.y + 12))
            if flood_cnt >= 14 or mean_d >= 0.65:
                status = "CRITICAL"
            elif flood_cnt >= 5 or mean_d >= 0.35:
                status = "FLOODING"
            elif flood_cnt > 0 or mean_d >= 0.14:
                status = "ELEVATED"
            else:
                status = "STABLE"

            badge_bg = (
                (80, 22, 28) if status == "CRITICAL"
                else (72, 46, 16) if status in ("FLOODING", "ELEVATED")
                else (18, 62, 48)
            )
            badge_fg = (
                COLORS.DANGER if status == "CRITICAL"
                else COLORS.WARNING if status in ("FLOODING", "ELEVATED")
                else COLORS.ACCENT_GREEN_BRIGHT
            )
            draw_badge(surface, (card.right - 114, card.y + 10), status, badge_bg, badge_fg, font_size=12, padding_x=8, padding_y=2)

            draw_progress_bar(
                surface,
                pygame.Rect(card.x + 14, card.y + 42, card.width - 28, 8),
                min(1.0, mean_d / 1.1),
                fill_color=badge_fg,
            )
            stats_str = (
                f"Mean Depth: {mean_d:.2f} m   •   Peak: {max_d:.2f} m   •   "
                f"Submerged Land Cells: {flood_cnt}/{land_cnt}"
            )
            surface.blit(get_font(12).render(stats_str, True, COLORS.TEXT_SECONDARY), (card.x + 14, card.y + 58))
            y += row_step
