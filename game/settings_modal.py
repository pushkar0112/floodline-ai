"""Presentation-only Settings modal for FLOODLINE AI (Phase 4.5)."""

from __future__ import annotations

from typing import Callable, Optional
import pygame

from game.preferences import UserPreferences
from game.settings import COLORS, WINDOW_HEIGHT, WINDOW_WIDTH, get_font
from game.ui_components import Button, draw_panel, draw_progress_bar


class SettingsModal:
    """Audio, ambient city visuals, and map renderer preferences modal."""

    def __init__(
        self,
        preferences: UserPreferences,
        on_apply: Callable[[UserPreferences], None],
        on_close: Callable[[], None],
        on_play_sfx: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.preferences = preferences.sanitized()
        self.on_apply = on_apply
        self.on_close = on_close
        self.on_play_sfx = on_play_sfx

        self.modal_rect = pygame.Rect(WINDOW_WIDTH // 2 - 340, 108, 680, 544)
        left_x = self.modal_rect.x + 28
        ctrl_x = self.modal_rect.right - 228

        # Volume controls
        self.master_bar = pygame.Rect(ctrl_x + 42, self.modal_rect.y + 82, 114, 16)
        self.ambient_bar = pygame.Rect(ctrl_x + 42, self.modal_rect.y + 134, 114, 16)

        self.btn_master_minus = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 74, 34, 30),
            text="-",
            on_click=lambda: self._adjust_master(-0.1),
            font_size=16,
        )
        self.btn_master_plus = Button(
            rect=pygame.Rect(ctrl_x + 166, self.modal_rect.y + 74, 34, 30),
            text="+",
            on_click=lambda: self._adjust_master(0.1),
            font_size=16,
        )
        self.btn_ambient_minus = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 126, 34, 30),
            text="-",
            on_click=lambda: self._adjust_ambient(-0.1),
            font_size=16,
        )
        self.btn_ambient_plus = Button(
            rect=pygame.Rect(ctrl_x + 166, self.modal_rect.y + 126, 34, 30),
            text="+",
            on_click=lambda: self._adjust_ambient(0.1),
            font_size=16,
        )

        # Toggle buttons
        self.btn_sfx = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 178, 200, 34),
            text="",
            on_click=self._toggle_sfx,
            font_size=13,
        )
        self.btn_mute = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 224, 200, 34),
            text="",
            on_click=self._toggle_mute,
            font_size=13,
        )
        self.btn_traffic = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 282, 200, 34),
            text="",
            on_click=self._toggle_traffic,
            font_size=13,
        )
        self.btn_env_anim = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 328, 200, 34),
            text="",
            on_click=self._toggle_env_anim,
            font_size=13,
        )
        self.btn_weather = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 374, 200, 34),
            text="",
            on_click=self._toggle_weather,
            font_size=13,
        )
        self.btn_renderer_iso = Button(
            rect=pygame.Rect(ctrl_x, self.modal_rect.y + 422, 96, 34),
            text="Isometric",
            on_click=lambda: self._set_renderer("isometric"),
            font_size=12,
        )
        self.btn_renderer_ortho = Button(
            rect=pygame.Rect(ctrl_x + 104, self.modal_rect.y + 422, 96, 34),
            text="2D Grid",
            on_click=lambda: self._set_renderer("orthographic"),
            font_size=12,
        )

        self.btn_defaults = Button(
            rect=pygame.Rect(left_x, self.modal_rect.bottom - 58, 160, 40),
            text="Reset Defaults",
            on_click=self._reset_defaults,
            font_size=13,
        )
        self.btn_save_close = Button(
            rect=pygame.Rect(self.modal_rect.right - 196, self.modal_rect.bottom - 58, 168, 40),
            text="Save & Close",
            on_click=self.save_and_close,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=14,
        )
        self.buttons = [
            self.btn_master_minus,
            self.btn_master_plus,
            self.btn_ambient_minus,
            self.btn_ambient_plus,
            self.btn_sfx,
            self.btn_mute,
            self.btn_traffic,
            self.btn_env_anim,
            self.btn_weather,
            self.btn_renderer_iso,
            self.btn_renderer_ortho,
            self.btn_defaults,
            self.btn_save_close,
        ]
        self._sync_labels()

    def sync_preferences(self, preferences: UserPreferences) -> None:
        self.preferences = preferences.sanitized()
        self._sync_labels()

    def _emit_sfx(self, name: str) -> None:
        if self.on_play_sfx is not None:
            self.on_play_sfx(name)

    def _apply_now(self) -> None:
        self.preferences = self.preferences.sanitized()
        self._sync_labels()
        self.on_apply(self.preferences)

    def _adjust_master(self, delta: float) -> None:
        self.preferences.master_volume = max(0.0, min(1.0, round(self.preferences.master_volume + delta, 2)))
        self._apply_now()
        self._emit_sfx("click")

    def _adjust_ambient(self, delta: float) -> None:
        self.preferences.ambient_volume = max(0.0, min(1.0, round(self.preferences.ambient_volume + delta, 2)))
        self._apply_now()
        self._emit_sfx("click")

    def _toggle_sfx(self) -> None:
        self.preferences.sfx_enabled = not self.preferences.sfx_enabled
        self._apply_now()
        self._emit_sfx("click")

    def _toggle_mute(self) -> None:
        self.preferences.muted = not self.preferences.muted
        self._apply_now()
        if not self.preferences.muted:
            self._emit_sfx("click")

    def _toggle_traffic(self) -> None:
        self.preferences.traffic_enabled = not self.preferences.traffic_enabled
        self._apply_now()
        self._emit_sfx("click")

    def _toggle_env_anim(self) -> None:
        self.preferences.env_animation_enabled = not self.preferences.env_animation_enabled
        self._apply_now()
        self._emit_sfx("click")

    def _toggle_weather(self) -> None:
        self.preferences.weather_enabled = not self.preferences.weather_enabled
        self._apply_now()
        self._emit_sfx("click")

    def _set_renderer(self, mode: str) -> None:
        self.preferences.map_renderer = mode
        self._apply_now()
        self._emit_sfx("click")

    def _reset_defaults(self) -> None:
        self.preferences.reset_defaults()
        self._apply_now()
        self._emit_sfx("click")

    def save_and_close(self) -> None:
        self.preferences.save()
        self.on_apply(self.preferences)
        self._emit_sfx("click")
        self.on_close()

    def _sync_labels(self) -> None:
        p = self.preferences
        self.btn_sfx.text = "SFX: ON" if p.sfx_enabled else "SFX: OFF"
        self.btn_sfx.bg_color = (18, 92, 68) if p.sfx_enabled else COLORS.PANEL_ALT
        self.btn_sfx.border_color = COLORS.ACCENT_GREEN if p.sfx_enabled else COLORS.BORDER

        self.btn_mute.text = "Audio: MUTED" if p.muted else "Audio: ACTIVE"
        self.btn_mute.bg_color = (96, 36, 44) if p.muted else (22, 54, 96)
        self.btn_mute.border_color = COLORS.DANGER if p.muted else COLORS.ACCENT_BLUE

        for btn, active in (
            (self.btn_traffic, p.traffic_enabled),
            (self.btn_env_anim, p.env_animation_enabled),
            (self.btn_weather, p.weather_enabled),
        ):
            btn.text = "Enabled" if active else "Disabled"
            btn.bg_color = (18, 92, 68) if active else COLORS.PANEL_ALT
            btn.border_color = COLORS.ACCENT_GREEN if active else COLORS.BORDER

        iso_active = p.map_renderer == "isometric"
        self.btn_renderer_iso.bg_color = COLORS.PRIMARY_BLUE if iso_active else COLORS.PANEL_ALT
        self.btn_renderer_iso.border_color = COLORS.ACCENT_BLUE if iso_active else COLORS.BORDER
        self.btn_renderer_ortho.bg_color = COLORS.PRIMARY_BLUE if not iso_active else COLORS.PANEL_ALT
        self.btn_renderer_ortho.border_color = COLORS.ACCENT_BLUE if not iso_active else COLORS.BORDER

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.save_and_close()
            return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.master_bar.collidepoint(event.pos):
                ratio = (event.pos[0] - self.master_bar.x) / max(1, self.master_bar.width)
                self.preferences.master_volume = max(0.0, min(1.0, round(ratio, 2)))
                self._apply_now()
                self._emit_sfx("click")
                return True
            if self.ambient_bar.collidepoint(event.pos):
                ratio = (event.pos[0] - self.ambient_bar.x) / max(1, self.ambient_bar.width)
                self.preferences.ambient_volume = max(0.0, min(1.0, round(ratio, 2)))
                self._apply_now()
                self._emit_sfx("click")
                return True

        for btn in self.buttons:
            if btn.handle_event(event):
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and not self.modal_rect.collidepoint(event.pos):
            self.save_and_close()
            return True
        return True

    def update(self, dt: float) -> None:
        self._sync_labels()
        mouse_pos = pygame.mouse.get_pos()
        for btn in self.buttons:
            btn.update(dt, mouse_pos)

    def draw(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 210))
        surface.blit(overlay, (0, 0))

        draw_panel(
            surface,
            self.modal_rect,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.ACCENT_BLUE,
            radius=16,
            header_title="Presentation & Audio Settings",
            accent_color=COLORS.ACCENT_BLUE,
        )

        f_label = get_font(14, bold=True)
        f_sub = get_font(12)
        left_x = self.modal_rect.x + 28
        p = self.preferences

        rows = [
            (self.modal_rect.y + 72, f"Master Audio ({int(round(p.master_volume * 100))}%)", "Controls overall SFX & monsoon audio"),
            (self.modal_rect.y + 124, f"Rain Ambience ({int(round(p.ambient_volume * 100))}%)", "Storm rainfall loop intensity"),
            (self.modal_rect.y + 176, "Sound Effects (SFX)", "Menu clicks, tile inspection & deployment cues"),
            (self.modal_rect.y + 222, "Mute All Audio", "Silence mixer immediately for silent presentations"),
            (self.modal_rect.y + 280, "Animated City Traffic", "Visual cars, vans & buses along Navapur roads"),
            (self.modal_rect.y + 326, "Ambient City Motion", "Tree canopy breeze & canal water shimmer"),
            (self.modal_rect.y + 372, "Dynamic Monsoon Weather", "Animated rain streaks & overcast atmosphere"),
            (self.modal_rect.y + 420, "Map Renderer View", "Switch visual map view (simulation unchanged)"),
        ]
        for ry, title, desc in rows:
            surface.blit(f_label.render(title, True, COLORS.TEXT_PRIMARY), (left_x, ry))
            surface.blit(f_sub.render(desc, True, COLORS.TEXT_SECONDARY), (left_x, ry + 20))

        pygame.draw.line(
            surface,
            COLORS.BORDER,
            (left_x, self.modal_rect.y + 269),
            (self.modal_rect.right - 28, self.modal_rect.y + 269),
            1,
        )

        draw_progress_bar(surface, self.master_bar, p.master_volume, fill_color=COLORS.ACCENT_BLUE)
        draw_progress_bar(surface, self.ambient_bar, p.ambient_volume, fill_color=COLORS.ACCENT_TEAL)

        for btn in self.buttons:
            btn.draw(surface)
