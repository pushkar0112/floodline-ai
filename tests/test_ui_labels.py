"""Readability and control tests for the fixed-width Pygame panels.

The left panel and the AI panel have fixed pixel widths, so long labels used to
be clipped. These tests fail if a future label no longer fits.
"""
import os

import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from game import settings
from game.interventions import INTERVENTIONS


@pytest.fixture(scope="module", autouse=True)
def display():
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT))
    yield
    pygame.display.quit()


def test_intervention_labels_fit_left_panel():
    from game.ui import load_fonts

    fonts = load_fonts()
    # Text starts 32 px inside the 20 px inset card, so this is the distance
    # from the label origin to the panel edge.
    available = settings.LEFT_PANEL_WIDTH - 42

    for iv in INTERVENTIONS:
        assert fonts["body"].size(iv.name)[0] <= available, iv.name
        assert fonts["small"].size(iv.hint)[0] <= available, iv.hint


def test_ai_panel_labels_fit_panel_width():
    grid_right = settings.GRID_ORIGIN_X + settings.GRID_PIXEL_WIDTH
    panel_right = settings.WINDOW_WIDTH - settings.RIGHT_PANEL_WIDTH
    width = max(0, panel_right - grid_right - 16)
    inner = width - 16
    font = pygame.font.Font(None, 19)

    labels = [
        "OpenVINO FP32 (4T)",
        "Simulator fallback",
        "Rain: 1000 mm / 3h",
        "Flooded: 210/214",
        "Residents: 3,905",
        "Mean: 0.855 m",
        "Unflooded: 98.6%",
        "AI: 0.86 ms",
        "Sim-trained depth",
        "not a real forecast",
        "AI tile: 0.856 m",
    ]
    for label in labels:
        assert font.size(label)[0] <= inner, label


def test_reset_and_historical_storm_still_work_headless(monkeypatch):
    """Drive R, Y and T through the real event loop and check the captions."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    from main import run_game

    frames = []
    flip = pygame.display.flip
    keys = [pygame.K_r, pygame.K_y, pygame.K_t]

    def render():
        flip()
        frames.append(pygame.display.get_caption()[0])
        if len(frames) <= len(keys):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=keys[len(frames) - 1]))
        else:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(pygame.display, "flip", render)
    with pytest.raises(SystemExit):
        run_game()

    assert any("Game scenario" in frame for frame in frames), frames
    assert any("ERA5 estimate ending 2022-09-06T14:00:00Z" in frame for frame in frames), frames
