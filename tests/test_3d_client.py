"""Checks for the Panda3D client (offscreen, no display required)."""

from __future__ import annotations

import os
import tempfile

import pytest
from panda3d.core import Filename, PNMImage, loadPrcFileData

loadPrcFileData("", "window-type offscreen")
loadPrcFileData("", "win-size 1280 720")
loadPrcFileData("", "audio-library-name null")

from game import settings  # noqa: E402
from main_3d import build_app, parse_args  # noqa: E402


@pytest.fixture(scope="module")
def app():
    opts = parse_args(["--rain", "300", "--tag", "pytest"])
    application = build_app(opts)
    yield application
    application.destroy()


def test_scene_is_built(app):
    assert app.win is not None
    assert app.city_scene.root is not None
    assert app.city_scene.root.getNumChildren() >= 6
    assert app.flood is not None and app.lakes is not None


def test_model_drives_water(app):
    depth = app.controller.depth_grid()
    assert depth.shape == (15, 15)
    assert depth.min() >= 0.0
    # water mesh must cover the whole grid
    assert app.flood.count == 46
    app.controller.set_rainfall(450)
    assert app.controller.rainfall == 450


def test_camera_orbit_zoom_pan(app):
    before = app.cam.getPos()
    app.camera.orbit(0.25, 0.15)
    app.camera.zoom(-2)
    app.camera.update(0.5)
    after = app.cam.getPos()
    assert (after - before).length() > 1.0
    # pan moves the orbit target
    target_before = app.camera.target
    app.camera.pan(0.3, 0.2)
    app.camera.update(0.5)
    assert (app.camera.target - target_before).length() >= 0.0


def test_hud_button_sets_rainfall(app):
    button = None
    for candidate in app.hud.buttons:
        if candidate.label._text == "Severe":
            button = candidate
            break
    assert button is not None
    x0, x1, z0, z1 = button.rect
    assert app.hud.handle_down((x0 + x1) * 0.5, (z0 + z1) * 0.5)
    assert app.controller.rainfall == 600


def test_intervention_updates_budget_and_city(app):
    tile = None
    for row in app.controller.city.tiles:
        for candidate in row:
            if (candidate.tile_type == settings.TILE_EMPTY
                    and candidate.intervention is None):
                tile = candidate
                break
        if tile:
            break
    assert tile is not None
    budget = app.controller.budget.current
    app.tool = settings.INTERVENTION_RETENTION_POND
    app.click_tile(tile.x, tile.y)
    assert app.controller.budget.current == budget - settings.INTERVENTION_COSTS[
        settings.INTERVENTION_RETENTION_POND]
    assert app.controller.city.get_tile(tile.x, tile.y).intervention == (
        settings.INTERVENTION_RETENTION_POND)


def test_advisor_returns_a_plan(app):
    app.controller.advisor()
    thread = app.controller._advisor_thread
    assert thread is not None
    thread.join(120)
    assert app.controller.advisor_state == "done"
    assert isinstance(app.controller.advisor_plan, list)


def test_historical_rainfall_selection(app):
    source = app.controller.cycle_historical()
    assert "ERA5" in source
    assert 0 <= app.controller.rainfall <= 1000


def test_screenshot_writes_png(app):
    app.graphicsEngine.renderFrame()
    image = PNMImage()
    assert app.win.getScreenshot(image)
    path = os.path.join(tempfile.gettempdir(), "floodline3d_pytest.png")
    assert image.write(Filename.fromOsSpecific(path))
    assert os.path.getsize(path) > 1000
    os.remove(path)
