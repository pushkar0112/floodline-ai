"""UI helpers: font loading and small reusable widgets.

Keeps font creation in one place so the renderer and main loop share the
same typography.
"""

from __future__ import annotations

from typing import Dict

import pygame

from . import settings


def load_fonts() -> Dict[str, pygame.font.Font]:
    """Create the font set used across the game.

    Falls back to pygame's default font if the requested system font is
    unavailable, keeping the game runnable on both macOS and Windows.
    """
    candidates = ["Consolas", "Menlo", "DejaVu Sans Mono", "Courier New", "monospace"]
    base_font_name = None
    for name in candidates:
        try:
            f = pygame.font.SysFont(name, settings.FONT_BODY)
            base_font_name = name
            break
        except Exception:
            continue

    def make(size: int, bold: bool = False) -> pygame.font.Font:
        if base_font_name:
            try:
                return pygame.font.SysFont(base_font_name, size, bold=bold)
            except Exception:
                pass
        return pygame.font.Font(None, size)

    return {
        "title": make(settings.FONT_TITLE, bold=True),
        "heading": make(settings.FONT_HEADING, bold=True),
        "body": make(settings.FONT_BODY),
        "small": make(settings.FONT_SMALL),
    }


def format_money(amount: int) -> str:
    return f"Rs. {amount:,}"