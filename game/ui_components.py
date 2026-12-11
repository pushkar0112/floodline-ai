"""Reusable UI components for FLOODLINE AI (buttons, panels, pills, toasts, bars)."""

from __future__ import annotations

from typing import Callable, Optional
import pygame

from game.settings import COLORS, get_font


def lerp_color(
    color_a: tuple[int, int, int],
    color_b: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors."""
    t = max(0.0, min(1.0, t))
    return (
        int(color_a[0] + (color_b[0] - color_a[0]) * t),
        int(color_a[1] + (color_b[1] - color_a[1]) * t),
        int(color_a[2] + (color_b[2] - color_a[2]) * t),
    )


def draw_text_wrapped(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color: tuple[int, int, int],
    rect: pygame.Rect,
    line_spacing: int = 4,
) -> int:
    """Render word-wrapped text inside a rect and return the final y bottom."""
    y = rect.y
    line_height = font.get_linesize() + line_spacing

    for paragraph in text.split("\n"):
        if not paragraph.strip():
            y += line_height // 2
            continue
        words = paragraph.split(" ")
        current_line = ""
        for word in words:
            test_line = f"{current_line} {word}".strip()
            if font.size(test_line)[0] <= rect.width:
                current_line = test_line
            else:
                if current_line:
                    if y + line_height > rect.bottom + 2:
                        return y
                    surf = font.render(current_line, True, color)
                    surface.blit(surf, (rect.x, y))
                    y += line_height
                current_line = word
        if current_line:
            if y + line_height > rect.bottom + 2:
                return y
            surf = font.render(current_line, True, color)
            surface.blit(surf, (rect.x, y))
            y += line_height
    return y


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    bg_color: tuple[int, int, int] = COLORS.PANEL,
    border_color: tuple[int, int, int] = COLORS.BORDER,
    radius: int = 12,
    border_width: int = 1,
    header_title: Optional[str] = None,
    accent_color: Optional[tuple[int, int, int]] = None,
) -> None:
    """Draw a rounded card panel with optional header and top accent stripe."""
    pygame.draw.rect(surface, bg_color, rect, border_radius=radius)
    pygame.draw.rect(surface, border_color, rect, width=border_width, border_radius=radius)

    if accent_color is not None:
        stripe_rect = pygame.Rect(rect.x + 12, rect.y, rect.width - 24, 3)
        pygame.draw.rect(surface, accent_color, stripe_rect, border_radius=2)

    if header_title:
        font = get_font(14, bold=True)
        label = font.render(header_title.upper(), True, COLORS.ACCENT_BLUE)
        surface.blit(label, (rect.x + 16, rect.y + 12))
        divider_y = rect.y + 36
        pygame.draw.line(
            surface,
            COLORS.BORDER,
            (rect.x + 14, divider_y),
            (rect.right - 14, divider_y),
            1,
        )


def draw_badge(
    surface: pygame.Surface,
    pos: tuple[int, int],
    text: str,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLORS.TEXT_PRIMARY,
    font_size: int = 12,
    padding_x: int = 10,
    padding_y: int = 4,
) -> pygame.Rect:
    """Draw a compact pill badge and return its bounding rect."""
    font = get_font(font_size, bold=True)
    text_surf = font.render(text, True, text_color)
    rect = pygame.Rect(
        pos[0],
        pos[1],
        text_surf.get_width() + padding_x * 2,
        text_surf.get_height() + padding_y * 2,
    )
    pygame.draw.rect(surface, bg_color, rect, border_radius=rect.height // 2)
    surface.blit(text_surf, (rect.x + padding_x, rect.y + padding_y))
    return rect


def draw_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    ratio: float,
    fill_color: tuple[int, int, int] = COLORS.ACCENT_GREEN,
    bg_color: tuple[int, int, int] = COLORS.BG_DEEP,
    border_color: tuple[int, int, int] = COLORS.BORDER,
) -> None:
    """Draw a rounded progress bar for ratios in [0.0, 1.0]."""
    clamped = max(0.0, min(1.0, ratio))
    pygame.draw.rect(surface, bg_color, rect, border_radius=rect.height // 2)
    if clamped > 0:
        fill_width = max(rect.height, int(rect.width * clamped))
        fill_width = min(fill_width, rect.width)
        fill_rect = pygame.Rect(rect.x, rect.y, fill_width, rect.height)
        pygame.draw.rect(surface, fill_color, fill_rect, border_radius=rect.height // 2)
    pygame.draw.rect(surface, border_color, rect, width=1, border_radius=rect.height // 2)


class Button:
    """Interactive rounded button with smooth hover/press state and optional subtitle."""

    def __init__(
        self,
        rect: pygame.Rect,
        text: str,
        on_click: Optional[Callable[[], None]] = None,
        bg_color: tuple[int, int, int] = COLORS.PANEL_ALT,
        hover_color: tuple[int, int, int] = COLORS.PANEL_HOVER,
        border_color: tuple[int, int, int] = COLORS.BORDER_BRIGHT,
        text_color: tuple[int, int, int] = COLORS.TEXT_PRIMARY,
        font_size: int = 16,
        subtitle: Optional[str] = None,
        enabled: bool = True,
        active: bool = False,
        radius: int = 10,
    ) -> None:
        self.rect = rect
        self.text = text
        self.on_click = on_click
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.border_color = border_color
        self.text_color = text_color
        self.font_size = font_size
        self.subtitle = subtitle
        self.enabled = enabled
        self.active = active
        self.radius = radius

        self._hover_t = 0.0
        self._pressed = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process mouse events. Return True if the button was clicked."""
        if not self.enabled:
            self._pressed = False
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self._pressed = True
                return False

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was_pressed = self._pressed
            self._pressed = False
            if was_pressed and self.rect.collidepoint(event.pos):
                if self.on_click:
                    self.on_click()
                return True

        return False

    def update(self, dt: float, mouse_pos: tuple[int, int]) -> None:
        """Animate hover state smoothly."""
        hovered = self.enabled and self.rect.collidepoint(mouse_pos)
        target = 1.0 if hovered else 0.0
        speed = 10.0
        self._hover_t += (target - self._hover_t) * min(1.0, dt * speed)

    def draw(self, surface: pygame.Surface) -> None:
        """Render the button to the given surface."""
        if not self.enabled:
            fill = COLORS.BG_NAVY
            border = COLORS.BORDER
            fg = COLORS.TEXT_MUTED
        elif self.active:
            fill = lerp_color(self.hover_color, COLORS.PRIMARY_BLUE, 0.35)
            border = COLORS.ACCENT_BLUE
            fg = COLORS.WHITE
        else:
            fill = lerp_color(self.bg_color, self.hover_color, self._hover_t)
            border = lerp_color(self.border_color, COLORS.ACCENT_BLUE, self._hover_t * 0.7)
            fg = self.text_color

        draw_rect = self.rect.copy()
        if self._pressed and self.enabled:
            draw_rect.y += 1

        pygame.draw.rect(surface, fill, draw_rect, border_radius=self.radius)
        pygame.draw.rect(surface, border, draw_rect, width=1, border_radius=self.radius)

        title_font = get_font(self.font_size, bold=True)
        title_surf = title_font.render(self.text, True, fg)

        if self.subtitle:
            sub_font = get_font(max(11, self.font_size - 4))
            sub_color = COLORS.TEXT_SECONDARY if self.enabled else COLORS.TEXT_MUTED
            sub_surf = sub_font.render(self.subtitle, True, sub_color)
            total_h = title_surf.get_height() + sub_surf.get_height() + 2
            top_y = draw_rect.centery - total_h // 2
            surface.blit(title_surf, (draw_rect.centerx - title_surf.get_width() // 2, top_y))
            surface.blit(
                sub_surf,
                (draw_rect.centerx - sub_surf.get_width() // 2, top_y + title_surf.get_height() + 2),
            )
        else:
            surface.blit(
                title_surf,
                (
                    draw_rect.centerx - title_surf.get_width() // 2,
                    draw_rect.centery - title_surf.get_height() // 2,
                ),
            )


class ToastManager:
    """Non-blocking toast notifications for confirmations, tips, and validation errors."""

    def __init__(self) -> None:
        self.message: str = ""
        self.kind: str = "info"  # "info" | "success" | "warning" | "error"
        self.timer: float = 0.0
        self.duration: float = 3.2

    def show(self, message: str, kind: str = "info", duration: float = 3.2) -> None:
        self.message = message
        self.kind = kind
        self.duration = duration
        self.timer = duration

    def update(self, dt: float) -> None:
        if self.timer > 0.0:
            self.timer = max(0.0, self.timer - dt)

    def draw(self, surface: pygame.Surface) -> None:
        if self.timer <= 0.0 or not self.message:
            return

        palette = {
            "info": (COLORS.PANEL_ALT, COLORS.ACCENT_BLUE),
            "success": (17, 56, 46) if False else ((16, 48, 42), COLORS.ACCENT_GREEN),
            "warning": ((58, 42, 16), COLORS.WARNING),
            "error": ((62, 22, 28), COLORS.DANGER),
        }
        bg, accent = palette.get(self.kind, (COLORS.PANEL_ALT, COLORS.ACCENT_BLUE))

        font = get_font(14, bold=True)
        text_surf = font.render(self.message, True, COLORS.TEXT_PRIMARY)
        width = min(surface.get_width() - 80, max(280, text_surf.get_width() + 44))
        rect = pygame.Rect((surface.get_width() - width) // 2, surface.get_height() - 62, width, 42)

        pygame.draw.rect(surface, bg, rect, border_radius=10)
        pygame.draw.rect(surface, accent, rect, width=2, border_radius=10)
        pygame.draw.circle(surface, accent, (rect.x + 18, rect.centery), 5)
        surface.blit(text_surf, (rect.x + 32, rect.centery - text_surf.get_height() // 2))


class TopNavBar:
    """Shared top navigation bar across City Prep, AI Intelligence, What-If, and Storm."""

    def __init__(
        self,
        on_navigate: Callable[[str], None],
        on_save: Optional[Callable[[], None]] = None,
    ) -> None:
        from game.settings import (
            SCREEN_INTELLIGENCE,
            SCREEN_MENU,
            SCREEN_PREPARATION,
            SCREEN_STORM,
            SCREEN_WHAT_IF,
            WINDOW_WIDTH,
        )

        self.on_navigate = on_navigate
        self.on_save = on_save
        self.window_width = WINDOW_WIDTH

        self.tab_buttons: dict[str, Button] = {
            SCREEN_PREPARATION: Button(
                pygame.Rect(270, 12, 126, 38),
                "City Prep",
                on_click=lambda: on_navigate(SCREEN_PREPARATION),
                font_size=13,
            ),
            SCREEN_INTELLIGENCE: Button(
                pygame.Rect(404, 12, 150, 38),
                "AI Intelligence",
                on_click=lambda: on_navigate(SCREEN_INTELLIGENCE),
                font_size=13,
            ),
            SCREEN_WHAT_IF: Button(
                pygame.Rect(562, 12, 122, 38),
                "What-If",
                on_click=lambda: on_navigate(SCREEN_WHAT_IF),
                font_size=13,
            ),
            SCREEN_STORM: Button(
                pygame.Rect(692, 12, 134, 38),
                "Storm Sim",
                on_click=lambda: on_navigate(SCREEN_STORM),
                bg_color=(18, 74, 58),
                hover_color=(22, 102, 78),
                border_color=COLORS.ACCENT_GREEN,
                font_size=13,
            ),
        }

        self.btn_save = Button(
            rect=pygame.Rect(WINDOW_WIDTH - 196, 12, 86, 38),
            text="Save",
            on_click=self._handle_save,
            font_size=13,
        )
        self.btn_menu = Button(
            rect=pygame.Rect(WINDOW_WIDTH - 102, 12, 82, 38),
            text="Menu",
            on_click=lambda: on_navigate(SCREEN_MENU),
            font_size=13,
        )

    def _handle_save(self) -> None:
        if self.on_save:
            self.on_save()

    def set_width(self, width: int) -> None:
        """Reposition right-aligned top bar buttons for the active native window width."""
        w = max(960, int(width))
        if w == self.window_width:
            return
        self.window_width = w
        self.btn_save.rect.x = w - 196
        self.btn_menu.rect.x = w - 102

    def handle_event(self, event: pygame.event.Event) -> None:
        for btn in self.tab_buttons.values():
            btn.handle_event(event)
        if self.on_save is not None:
            self.btn_save.handle_event(event)
        self.btn_menu.handle_event(event)

    def update(self, dt: float, active_screen_id: str) -> None:
        mouse_pos = pygame.mouse.get_pos()
        for sid, btn in self.tab_buttons.items():
            btn.active = sid == active_screen_id
            btn.update(dt, mouse_pos)
        if self.on_save is not None:
            self.btn_save.update(dt, mouse_pos)
        self.btn_menu.update(dt, mouse_pos)

    def draw(
        self,
        surface: pygame.Surface,
        city_name: str,
        budget_lakhs: int,
        initial_budget_lakhs: int,
        countdown_seconds: float,
        mission_label: Optional[str] = None,
    ) -> None:
        if surface.get_width() != self.window_width:
            self.set_width(surface.get_width())
        bar = pygame.Rect(0, 0, self.window_width, 62)
        pygame.draw.rect(surface, COLORS.BG_NAVY, bar)
        pygame.draw.line(surface, COLORS.BORDER, (0, 62), (self.window_width, 62), 1)

        title = get_font(19, bold=True).render("FLOODLINE AI", True, COLORS.ACCENT_BLUE)
        sub_txt = mission_label if mission_label else f"City: {city_name} • Commissioner Desk"
        sub_font = get_font(12)
        while sub_font.size(sub_txt)[0] > 224 and len(sub_txt) > 12:
            sub_txt = sub_txt[:-4] + "..."
        sub = sub_font.render(sub_txt, True, COLORS.TEXT_SECONDARY)
        surface.blit(title, (20, 10))
        surface.blit(sub, (20, 35))

        for btn in self.tab_buttons.values():
            btn.draw(surface)

        # Compact status pills: Budget & Countdown
        mins = max(0, int(countdown_seconds) // 60)
        secs = max(0, int(countdown_seconds) % 60)
        timer_color = COLORS.DANGER if countdown_seconds <= 30 else COLORS.ACCENT_BLUE
        bx_budget = max(842, self.window_width - 438)
        bx_timer = max(964, self.window_width - 316)
        draw_badge(
            surface,
            (bx_budget, 17),
            f"Budget: ₹{budget_lakhs}L",
            (18, 48, 42) if budget_lakhs >= 25 else (60, 32, 22),
            COLORS.ACCENT_GREEN_BRIGHT if budget_lakhs >= 25 else COLORS.WARNING,
            font_size=12,
        )
        draw_badge(
            surface,
            (bx_timer, 17),
            f"T-{mins:02d}:{secs:02d}",
            (20, 38, 66),
            timer_color,
            font_size=12,
        )

        if self.on_save is not None:
            self.btn_save.draw(surface)
        self.btn_menu.draw(surface)
