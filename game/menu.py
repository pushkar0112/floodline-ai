"""Screen 1: Professional Main Menu with live Navapur isometric city preview."""

from __future__ import annotations

import math
from typing import Callable, Optional
import pygame

from game.game_state import CityState
from game.map_renderer import create_map_view
from game.preferences import UserPreferences
from game.settings import (
    COLORS,
    SUBTITLE_TAG,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    get_font,
)
from game.settings_modal import SettingsModal
from game.tutorial import InteractiveTutorialModal
from game.ui_components import (
    Button,
    draw_badge,
    draw_panel,
    draw_text_wrapped,
)


class MainMenuScreen:
    """Opening screen featuring branding, Navapur isometric preview, tutorial, and settings."""

    def __init__(
        self,
        on_start_new: Callable[[], None],
        on_continue: Callable[[], None],
        on_exit: Callable[[], None],
        has_saved_game_fn: Callable[[], bool],
        on_apply_preferences: Optional[Callable[[UserPreferences], None]] = None,
        preferences: Optional[UserPreferences] = None,
        map_renderer_mode: Optional[str] = None,
        on_play_sfx: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.on_start_new = on_start_new
        self.on_continue = on_continue
        self.on_exit = on_exit
        self.has_saved_game_fn = has_saved_game_fn
        self.on_apply_preferences = on_apply_preferences
        self.on_play_sfx = on_play_sfx
        self.preferences = (preferences or UserPreferences()).sanitized()

        self.show_how_to_play = False
        self.show_settings = False
        self._anim_time = 0.0

        # Read-only preview CityState for the isometric city showcase
        self.preview_city = CityState()
        self.preview_rect = pygame.Rect(46, 136, 706, 512)
        self._preview_mode = map_renderer_mode or self.preferences.map_renderer
        self.preview_map = self._build_preview_map(self._preview_mode)

        # Right-hand command panel buttons
        self.menu_panel_rect = pygame.Rect(780, 136, 454, 512)
        btn_w = 398
        btn_h = 56
        btn_x = self.menu_panel_rect.x + 28
        start_y = self.menu_panel_rect.y + 84
        gap = 14

        self.btn_new = Button(
            rect=pygame.Rect(btn_x, start_y, btn_w, btn_h),
            text="Start New Mission",
            on_click=self._handle_start_new,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=18,
        )
        self.btn_continue = Button(
            rect=pygame.Rect(btn_x, start_y + (btn_h + gap), btn_w, btn_h),
            text="Continue Mission",
            on_click=self._handle_continue,
            bg_color=(20, 74, 62),
            hover_color=(26, 98, 82),
            border_color=COLORS.ACCENT_GREEN,
            font_size=17,
        )
        self.btn_how_to = Button(
            rect=pygame.Rect(btn_x, start_y + 2 * (btn_h + gap), btn_w, btn_h),
            text="How to Play",
            on_click=self._open_tutorial,
            font_size=17,
        )
        self.btn_settings = Button(
            rect=pygame.Rect(btn_x, start_y + 3 * (btn_h + gap), btn_w, btn_h),
            text="Settings",
            on_click=self._open_settings,
            font_size=17,
        )
        self.btn_exit = Button(
            rect=pygame.Rect(btn_x, start_y + 4 * (btn_h + gap), btn_w, btn_h),
            text="Quit",
            on_click=self._handle_quit,
            bg_color=(52, 24, 34),
            hover_color=(84, 34, 46),
            border_color=COLORS.DANGER,
            font_size=17,
        )

        self.buttons = [
            self.btn_new,
            self.btn_continue,
            self.btn_how_to,
            self.btn_settings,
            self.btn_exit,
        ]
        can_cont = self._can_continue()
        self.btn_continue.enabled = can_cont
        self.btn_continue.text = "Continue Mission" if can_cont else "Continue Mission (No Save)"

        self.tutorial_modal = InteractiveTutorialModal(
            on_close=self._close_tutorial,
            on_play_sfx=self.on_play_sfx,
        )
        self.settings_modal = SettingsModal(
            preferences=self.preferences,
            on_apply=self._apply_settings,
            on_close=self._close_settings,
            on_play_sfx=self.on_play_sfx,
        )

    def _build_preview_map(self, mode: str):
        if mode == "isometric":
            view = create_map_view(
                origin_x=self.preview_rect.x + 14,
                origin_y=self.preview_rect.y + 46,
                tile_size=34,
                mode="isometric",
                show_grid=False,
            )
            if hasattr(view, "bounds"):
                view.bounds = pygame.Rect(
                    self.preview_rect.x + 14,
                    self.preview_rect.y + 46,
                    self.preview_rect.width - 28,
                    self.preview_rect.height - 96,
                )
            if hasattr(view, "reset_camera"):
                view.reset_camera()
            if hasattr(view, "zoom"):
                view.zoom = 1.24
            if hasattr(view, "set_ambient_options"):
                view.set_ambient_options(
                    traffic_enabled=self.preferences.traffic_enabled,
                    env_animation_enabled=self.preferences.env_animation_enabled,
                    weather_enabled=self.preferences.weather_enabled,
                )
            return view
        return create_map_view(
            origin_x=self.preview_rect.x + 122,
            origin_y=self.preview_rect.y + 58,
            tile_size=28,
            mode="orthographic",
            show_grid=False,
        )

    def set_preferences(self, prefs: UserPreferences, map_renderer_mode: Optional[str] = None) -> None:
        self.preferences = prefs.sanitized()
        self.settings_modal.sync_preferences(self.preferences)
        target_mode = map_renderer_mode or self.preferences.map_renderer
        if target_mode != self._preview_mode:
            self._preview_mode = target_mode
            self.preview_map = self._build_preview_map(target_mode)
        if hasattr(self.preview_map, "set_ambient_options"):
            self.preview_map.set_ambient_options(
                traffic_enabled=self.preferences.traffic_enabled,
                env_animation_enabled=self.preferences.env_animation_enabled,
                weather_enabled=self.preferences.weather_enabled,
            )

    def _emit_sfx(self, name: str) -> None:
        if self.on_play_sfx is not None:
            self.on_play_sfx(name)

    def _can_continue(self) -> bool:
        try:
            return bool(self.has_saved_game_fn())
        except Exception:
            return False

    def _handle_start_new(self) -> None:
        self._emit_sfx("click")
        self.on_start_new()

    def _handle_continue(self) -> None:
        if self._can_continue():
            self._emit_sfx("click")
            self.on_continue()
        else:
            self._emit_sfx("warning")

    def _handle_quit(self) -> None:
        self._emit_sfx("click")
        self.on_exit()

    def _open_tutorial(self) -> None:
        self._emit_sfx("click")
        self.tutorial_modal.reset()
        self.show_how_to_play = True
        self.show_settings = False

    def _close_tutorial(self) -> None:
        self.show_how_to_play = False

    def _open_settings(self) -> None:
        self._emit_sfx("click")
        self.settings_modal.sync_preferences(self.preferences)
        self.show_settings = True
        self.show_how_to_play = False

    def _close_settings(self) -> None:
        self.show_settings = False

    def _apply_settings(self, prefs: UserPreferences) -> None:
        self.set_preferences(prefs)
        if self.on_apply_preferences is not None:
            self.on_apply_preferences(prefs)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.show_how_to_play:
            self.tutorial_modal.handle_event(event)
            return
        if self.show_settings:
            self.settings_modal.handle_event(event)
            return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_RETURN:
                self._handle_start_new()
                return
            if event.key == pygame.K_h:
                self._open_tutorial()
                return
            if event.key == pygame.K_s:
                self._open_settings()
                return

        self.btn_continue.enabled = self._can_continue()
        for btn in self.buttons:
            btn.handle_event(event)

    def update(self, dt: float) -> None:
        self._anim_time += dt
        can_cont = self._can_continue()
        self.btn_continue.enabled = can_cont
        self.btn_continue.text = "Continue Mission" if can_cont else "Continue Mission (No Save)"

        mouse_pos = pygame.mouse.get_pos()
        if not self.show_how_to_play and not self.show_settings:
            for btn in self.buttons:
                btn.update(dt, mouse_pos)

        self.preview_map.update(dt)

        if self.show_how_to_play:
            self.tutorial_modal.update(dt)
        elif self.show_settings:
            self.settings_modal.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        self._draw_backdrop(surface)

        # Header Branding Banner
        title_font = get_font(42, bold=True)
        sub_font = get_font(19, bold=True)
        tag_font = get_font(13)

        draw_badge(
            surface,
            (46, 26),
            "GAME FOR GOOD 2026 • INTELLIGENT CITIES",
            bg_color=(16, 48, 86),
            text_color=COLORS.ACCENT_BLUE,
            font_size=11,
        )
        title_surf = title_font.render("FLOODLINE AI", True, COLORS.TEXT_PRIMARY)
        surface.blit(title_surf, (46, 56))
        sub_surf = sub_font.render("Monsoon Survival Challenge", True, COLORS.ACCENT_GREEN_BRIGHT)
        surface.blit(sub_surf, (46 + title_surf.get_width() + 18, 72))
        surface.blit(
            tag_font.render(SUBTITLE_TAG, True, COLORS.TEXT_SECONDARY),
            (46, 106),
        )

        # Left Hero Isometric City Preview Panel
        draw_panel(
            surface,
            self.preview_rect,
            bg_color=(13, 21, 38),
            border_color=COLORS.BORDER_BRIGHT,
            radius=16,
            header_title="Navapur Urban Flood Basin — Live Isometric Preview",
            accent_color=COLORS.ACCENT_BLUE,
        )
        self.preview_map.draw(surface, self.preview_city)

        strip_rect = pygame.Rect(
            self.preview_rect.x + 14,
            self.preview_rect.bottom - 42,
            self.preview_rect.width - 28,
            30,
        )
        pygame.draw.rect(surface, COLORS.PANEL, strip_rect, border_radius=8)
        pygame.draw.rect(surface, COLORS.BORDER, strip_rect, width=1, border_radius=8)
        strip_font = get_font(12)
        strip_text = (
            f"City: Navapur (15x15)  |  Districts: North, Central, South  |  "
            f"Budget: ₹{self.preview_city.initial_budget_lakhs}L  |  View: {self._preview_mode.title()}"
        )
        surface.blit(strip_font.render(strip_text, True, COLORS.TEXT_SECONDARY), (strip_rect.x + 12, strip_rect.y + 7))

        # Right Command Panel
        draw_panel(
            surface,
            self.menu_panel_rect,
            bg_color=COLORS.PANEL,
            border_color=COLORS.BORDER_BRIGHT,
            radius=16,
            header_title="Commissioner Command Deck",
            accent_color=COLORS.ACCENT_GREEN,
        )
        lead_font = get_font(13)
        draw_text_wrapped(
            surface,
            "Inspect Navapur's urban flood risk, compare simulator & ONNX AI forecasts, and protect residents before the monsoon hits.",
            lead_font,
            COLORS.TEXT_SECONDARY,
            pygame.Rect(self.menu_panel_rect.x + 28, self.menu_panel_rect.y + 42, self.menu_panel_rect.width - 56, 38),
            line_spacing=2,
        )

        for btn in self.buttons:
            btn.draw(surface)

        footer_note = (
            "Saved mission ready to resume."
            if self._can_continue()
            else "Start a new mission to unlock Continue Mission & saved progress."
        )
        note_col = COLORS.ACCENT_GREEN_BRIGHT if self._can_continue() else COLORS.TEXT_MUTED
        surface.blit(
            get_font(12).render(footer_note, True, note_col),
            (self.menu_panel_rect.x + 28, self.menu_panel_rect.bottom - 42),
        )

        w, h = surface.get_size()
        bottom_font = get_font(12)
        audio_state = "Muted" if self.preferences.muted else f"Audio {int(round(self.preferences.master_volume * 100))}%"
        surface.blit(
            bottom_font.render(
                f"Engines: Numerical Simulator (Authoritative) • General CNN V2.1 • Navapur CNN V2.2   |   {audio_state}",
                True,
                COLORS.TEXT_MUTED,
            ),
            (46, h - 36),
        )

        if self.show_how_to_play:
            self.tutorial_modal.draw(surface)
        elif self.show_settings:
            self.settings_modal.draw(surface)

    def _draw_backdrop(self, surface: pygame.Surface) -> None:
        surface.fill(COLORS.BG_DEEP)
        w, h = surface.get_size()
        grid_surface = pygame.Surface((w, h), pygame.SRCALPHA)
        for gx in range(0, w, 48):
            pygame.draw.line(grid_surface, (36, 62, 108, 22), (gx, 0), (gx, h))
        for gy in range(0, h, 48):
            pygame.draw.line(grid_surface, (36, 62, 108, 22), (0, gy), (w, gy))

        pulse = 0.5 + 0.5 * math.sin(self._anim_time * 1.4)
        pygame.draw.circle(grid_surface, (37, 99, 235, int(22 + 10 * pulse)), (260, 180), 280)
        pygame.draw.circle(grid_surface, (16, 185, 129, int(16 + 8 * pulse)), (1040, 580), 240)
        surface.blit(grid_surface, (0, 0))
