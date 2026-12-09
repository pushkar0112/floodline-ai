"""FLOODLINE AI 3D command centre (Panda3D).

Run:
    ./.venv/Scripts/python.exe main_3d.py

The 2D Pygame client (``main.py``) is unchanged and stays available as a
fallback.  This application reads the same city, the same trained OpenVINO
model and the same simulator.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    ClockObject,
    DirectionalLight,
    Filename,
    PNMImage,
    Point3,
    Vec4,
    loadPrcFileData,
)

from city3d import theme
from city3d.bridge import ScenarioController
from city3d.camera_rig import OrbitCamera
from city3d.city_scene import CityScene, SelectionMarker
from city3d.geo import TerrainField, world_to_grid
from city3d.hud import Hud
from city3d.theme import Label
from city3d.water import (FloodSurface, LakeSurface, RainField, Storm, build_horizon,
                          make_fog)
from game import settings

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "3d"
TOOL_NAMES = {
    None: "inspect",
    settings.INTERVENTION_CLEAN_DRAIN: "clean drains",
    settings.INTERVENTION_RETENTION_POND: "retention pond",
    settings.INTERVENTION_RAISE_ROAD: "raise road",
    settings.INTERVENTION_RELOCATE: "relocate residents",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="FLOODLINE AI 3D command centre")
    parser.add_argument("--rain", type=float, default=600.0, help="starting rainfall in mm")
    parser.add_argument("--screenshot", type=str, default=None,
                        help="save a screenshot of frame --frames to this path")
    parser.add_argument("--frames", type=int, default=120,
                        help="frames to render before the screenshot is taken")
    parser.add_argument("--show", action="store_true",
                        help="keep a visible window in screenshot mode")
    parser.add_argument("--advise", action="store_true",
                        help="run the AI advisor at start-up")
    parser.add_argument("--tag", default="run", help="suffix for the performance log")
    return parser.parse_args(argv)


def build_app(opts):
    from direct.showbase.ShowBase import ShowBase

    class App(ShowBase):
        def __init__(self) -> None:
            ShowBase.__init__(self)
            self.opts = opts
            self.disableMouse()
            self.camLens.setFov(52)
            self.camLens.setNearFar(0.4, 500)
            self.win.setClearColor(Vec4(0.085, 0.11, 0.15, 1.0))
            render = self.render
            render.setAntialias(AntialiasAttrib.MMultisample)
            render.setShaderAuto()

            # ---------------- lighting ---------------- #
            self.sun = DirectionalLight("sun")
            self.sun.setColor(Vec4(1.28, 1.20, 1.03, 1.0))
            self.sun.setShadowCaster(True, 2048, 2048)
            self.sun_np = render.attachNewNode(self.sun)
            self.sun_np.setPos(0, 0, 60)
            self.sun_np.setHpr(34, -54, 0)
            render.setLight(self.sun_np)

            self.fill = DirectionalLight("fill")
            self.fill.setColor(Vec4(0.34, 0.42, 0.56, 1.0))
            fill_np = render.attachNewNode(self.fill)
            fill_np.setHpr(-140, -26, 0)
            render.setLight(fill_np)

            self.ambient = AmbientLight("ambient")
            self.ambient.setColor(Vec4(0.30, 0.34, 0.43, 1.0))
            ambient_np = render.attachNewNode(self.ambient)
            render.setLight(ambient_np)

            self.fog = make_fog()
            render.setFog(self.fog)
            self.sky = build_horizon(render)

            # ---------------- state ---------------- #
            self.controller = ScenarioController(rainfall=opts.rain)
            self.gpu_name = self.win.getGsg().getDriverRenderer() or "Intel GPU"
            self.gpu_short = ("Intel RaptorLake-S iGPU" if "RaptorLake" in self.gpu_name
                              else self.gpu_name[:24])
            self.threads = int(getattr(self.controller.predictor, "threads", 0) or 0)
            self.resolution = f"{self.win.getXSize()}×{self.win.getYSize()}"
            self.controller.refresh()
            self.stats = self.controller.stats()

            self.world = None
            self.terrain = None
            self.wet = self.controller.rainfall > 20

            self.rain = RainField(render)
            self.storm = Storm(self.sun, self.ambient, self.sun_np, self.fog, self.sky)
            self.storm.set_level(min(1.0, self.controller.rainfall / 900.0))
            self.rain.set_intensity(self.controller.rainfall / 700.0)

            self.camera = OrbitCamera(self.cam, target=(0.0, 0.0, 1.4),
                                      distance=42.0, yaw=-40.0, pitch=36.0)

            self.tool = None
            self.selected = None
            self.hover = None
            self.reveal = 0.0
            self.replay_frames = None
            self.replay_pending = False
            self.replay_t = 0.0
            self.replay_deadline = 0.0
            self.final_depth = self.controller.depth_grid()
            self.water_timer = 0.0
            self.clock_time = 0.0
            self.frame_times: list[float] = []
            self.frame_count = 0
            self.fps = 0.0
            self.ui_timer = 0.0
            self.toast_timer = 0.0
            self.replay_label = "AI PREDICTION"
            self.left_down = False
            self.left_origin = None
            self.left_moved = False
            self.pressed_ui = False
            self.dragging = None
            self.last_mouse = (0.0, 0.0)

            self.build_world()
            if opts.screenshot:
                self.reveal = 1.0
                self.apply_water(force=True)
            self.hud = Hud(self, self)
            self.toast = Label(self.aspect2d, 0.0, -0.885, "", 0.024, theme.CYAN,
                               align="center")
            self.toast.node.setBin("fixed", 40)
            self.hud.state()

            self.bind_events()
            self.taskMgr.add(self.update, "floodline-update")
            self.print_startup()

            if opts.advise:
                self.on_advise()
                if opts.screenshot and self.controller._advisor_thread is not None:
                    self.controller._advisor_thread.join(120)
                    self.hud.state()

        # ------------------------------------------------------------------ #
        def print_startup(self) -> None:
            print("FLOODLINE AI 3D: window", self.win.getXSize(), "x", self.win.getYSize())
            print("FLOODLINE AI 3D: GPU", self.gpu_name)
            print("FLOODLINE AI 3D: model", self.controller.backend,
                  f"latency {self.stats['latency_ms']:.2f} ms")
            print("FLOODLINE AI 3D: 2D fallback is main.py")

        # ------------------------------------------------------------------ #
        def build_world(self) -> None:
            if self.world is not None:
                self.world.removeNode()
            self.world = self.render.attachNewNode("world")
            city = self.controller.city
            self.terrain = TerrainField(city)
            self.city_scene = CityScene(self.world, city, self.terrain, wet=self.wet)
            self.lakes = LakeSurface(self.world, city, self.terrain)
            self.flood = FloodSurface(self.world, self.terrain)
            self.selection = SelectionMarker(self.world, self.terrain)
            self.final_depth = self.controller.depth_grid()
            self.reveal = 0.0
            self.apply_water(force=True)

        # ------------------------------------------------------------------ #
        def bind_events(self) -> None:
            self.accept("mouse1", self.on_mouse1)
            self.accept("mouse1-up", self.on_mouse1_up)
            self.accept("mouse3", self.on_mouse3)
            self.accept("mouse3-up", self.on_mouse3_up)
            self.accept("mouse2", self.on_mouse2)
            self.accept("mouse2-up", self.on_mouse2_up)
            self.accept("wheel_up", self.on_wheel, [1])
            self.accept("wheel_down", self.on_wheel, [-1])
            for i, iv in enumerate(settings.INTERVENTION_NAMES):
                self.accept(str(i + 1), self.on_tool, [list(settings.INTERVENTION_NAMES)[i]])
            self.accept("escape", self.on_escape)
            self.accept("f", self.on_toggle_layer)
            self.accept("space", self.on_replay)
            self.accept("r", self.on_reset)
            self.accept("a", self.on_advise)
            self.accept("c", self.on_compare)
            self.accept("h", self.on_home)
            self.accept("arrow_left", self.on_arrow, [-1, 0])
            self.accept("arrow_right", self.on_arrow, [1, 0])
            self.accept("arrow_up", self.on_arrow, [0, 1])
            self.accept("arrow_down", self.on_arrow, [0, -1])
            self.accept("bracketright", self.on_rain_step, [50])
            self.accept("bracketleft", self.on_rain_step, [-50])

        @property
        def tool_name(self) -> str:
            return TOOL_NAMES.get(self.tool, "inspect")

        def on_rain_step(self, delta: float) -> None:
            self.set_rainfall(self.controller.rainfall + delta)

        # ------------------------------------------------------------------ #
        def toast_show(self, text: str, seconds: float = 3.0) -> None:
            self.toast_timer = seconds
            self.toast.set(text)

        # ------------------------------------------------------------------ #
        # callbacks used by the HUD
        def on_rain_slider(self, value: float) -> None:
            self.set_rainfall(value)

        def set_rainfall(self, value: float, source: str | None = None) -> None:
            old = self.controller.rainfall
            self.controller.set_rainfall(value, source)
            self.stats = self.controller.stats()
            self.final_depth = self.controller.depth_grid()
            self.reveal = 0.0
            self.replay_frames = None
            self.replay_pending = False
            self.storm.set_level(min(1.0, self.controller.rainfall / 900.0))
            self.rain.set_intensity(self.controller.rainfall / 700.0)
            self.hud.sync_slider(self.controller.rainfall)
            wet = self.controller.rainfall > 20
            if wet != self.wet:
                self.wet = wet
                self.build_world()
            if abs(old - self.controller.rainfall) > 1:
                self.toast_show(f"Rainfall {self.controller.rainfall:.0f} mm / 3 h")

        def on_preset(self, value: float) -> None:
            self.set_rainfall(value, "Synthetic 3-hour storm")

        def on_historical(self) -> None:
            source = self.controller.cycle_historical()
            self.stats = self.controller.stats()
            self.final_depth = self.controller.depth_grid()
            self.reveal = 0.0
            self.storm.set_level(min(1.0, self.controller.rainfall / 900.0))
            self.rain.set_intensity(self.controller.rainfall / 700.0)
            self.hud.sync_slider(self.controller.rainfall)
            self.toast_show(source[:70], 5.0)

        def on_tool(self, iv_id: str) -> None:
            self.tool = None if self.tool == iv_id else iv_id
            self.toast_show(f"Tool: {TOOL_NAMES[self.tool]}")

        def on_advise(self) -> None:
            self.controller.advisor()
            self.toast_show("AI advisor is scoring interventions on OpenVINO...", 4.0)

        def on_compare(self) -> None:
            self.controller.view_baseline = not self.controller.view_baseline
            self.final_depth = self.controller.depth_grid()
            self.reveal = 0.0
            self.toast_show("Viewing original city" if self.controller.view_baseline
                            else "Viewing modified city")

        def on_replay(self) -> None:
            self.replay_pending = True
            self.replay_frames = None
            self.replay_t = 0.0
            self.replay_deadline = time.time() + 20.0
            self.controller.simulator_frames()
            self.toast_show("Computing numerical simulator frames...", 3.0)

        def on_toggle_layer(self) -> None:
            self.controller.show_flood = not self.controller.show_flood
            self.apply_water(force=True)
            self.toast_show("Flood layer on" if self.controller.show_flood
                            else "Flood layer off")

        def on_reset(self) -> None:
            self.controller.reset()
            self.tool = None
            self.selected = None
            self.replay_frames = None
            self.replay_pending = False
            self.stats = self.controller.stats()
            self.wet = self.controller.rainfall > 20
            self.build_world()
            self.camera.reset()
            self.hud.sync_slider(self.controller.rainfall)
            self.storm.set_level(min(1.0, self.controller.rainfall / 900.0))
            self.rain.set_intensity(self.controller.rainfall / 700.0)
            self.toast_show("Scenario reset: original city, Rs 50,000, 600 mm", 4.0)

        def on_home(self) -> None:
            self.camera.reset()

        def on_arrow(self, dx: int, dy: int) -> None:
            self.camera.rotate_keys(dx * 8.0, dy * 6.0)

        def on_escape(self) -> None:
            if self.tool is not None:
                self.tool = None
                self.toast_show("Tool cleared")
            else:
                self.userExit()

        # ------------------------------------------------------------------ #
        # mouse
        def mouse_aspect(self):
            if self.mouseWatcherNode is None or not self.mouseWatcherNode.hasMouse():
                return None
            return self.mouseWatcherNode.getMouseX(), self.mouseWatcherNode.getMouseY()

        def on_mouse1(self) -> None:
            pos = self.mouse_aspect()
            if pos is None:
                return
            x, z = pos
            if self.hud.over_panel(x, z) or self.hud.handle_down(x, z):
                self.pressed_ui = True
                return
            self.pressed_ui = False
            self.left_down = True
            self.left_moved = False
            self.left_origin = pos
            self.last_mouse = pos

        def on_mouse1_up(self) -> None:
            self.hud.handle_up()
            if self.pressed_ui:
                self.pressed_ui = False
                return
            was_click = self.left_down and not self.left_moved
            self.left_down = False
            if was_click:
                tile = self.pick_tile()
                if tile is not None:
                    self.click_tile(*tile)

        def on_mouse3(self) -> None:
            pos = self.mouse_aspect()
            if pos is None or self.hud.over_panel(*pos):
                return
            self.dragging = "orbit"
            self.last_mouse = pos

        def on_mouse3_up(self) -> None:
            self.dragging = None

        def on_mouse2(self) -> None:
            pos = self.mouse_aspect()
            if pos is None or self.hud.over_panel(*pos):
                return
            self.dragging = "pan"
            self.last_mouse = pos

        def on_mouse2_up(self) -> None:
            self.dragging = None

        def on_wheel(self, direction: int) -> None:
            pos = self.mouse_aspect()
            if pos is not None and self.hud.over_panel(*pos):
                return
            self.camera.zoom(direction)

        def handle_pointer(self) -> None:
            pos = self.mouse_aspect()
            if pos is None:
                return
            x, z = pos
            self.hud.handle_motion(x, z)
            if self.hud.handle_drag(x, z):
                return
            if self.dragging == "orbit":
                dx = x - self.last_mouse[0]
                dy = z - self.last_mouse[1]
                self.camera.orbit(dx, dy)
                self.last_mouse = pos
            elif self.dragging == "pan":
                dx = x - self.last_mouse[0]
                dy = z - self.last_mouse[1]
                self.camera.pan(dx, dy)
                self.last_mouse = pos
            elif self.left_down and not self.pressed_ui:
                dx = x - self.last_mouse[0]
                dy = z - self.last_mouse[1]
                if abs(x - self.left_origin[0]) + abs(z - self.left_origin[1]) > 0.012:
                    self.left_moved = True
                if self.left_moved:
                    self.camera.orbit(dx, dy)
                self.last_mouse = pos
            else:
                self.last_mouse = pos
                self.hover = self.pick_tile()

        # ------------------------------------------------------------------ #
        def pick_tile(self):
            if self.mouseWatcherNode is None or not self.mouseWatcherNode.hasMouse():
                return None
            mouse = self.mouseWatcherNode.getMouse()
            near = Point3()
            far = Point3()
            self.camLens.extrude(mouse, near, far)
            near_w = self.render.getRelativePoint(self.cam, near)
            far_w = self.render.getRelativePoint(self.cam, far)
            direction = far_w - near_w
            if abs(direction.z) < 1e-6:
                return None
            plane_z = 0.9
            t = (plane_z - near_w.z) / direction.z
            if t <= 0:
                return None
            hit = near_w + direction * t
            gx, gy = world_to_grid(hit.x, hit.y)
            if 0 <= gx < 15 and 0 <= gy < 15:
                return int(gx), int(gy)
            return None

        def click_tile(self, x: int, y: int) -> None:
            if self.tool is not None:
                ok, message = self.controller.apply_intervention(x, y, self.tool)
                self.toast_show(message, 3.5)
                if ok:
                    self.stats = self.controller.stats()
                    self.selected = (x, y)
                    self.build_world()
                    self.selection.move(x, y, (1.0, 0.85, 0.35))
                return
            self.selected = (x, y)
            info = self.controller.tile_info(x, y)
            if info:
                self.toast_show(
                    f"({x},{y}) {info['type']}  elev {info['elevation']:.2f} m  "
                    f"depth {info['water']:.3f} m", 3.5)
            self.selection.move(x, y, (0.30, 0.90, 1.0))

        # ------------------------------------------------------------------ #
        def apply_water(self, force: bool = False) -> None:
            if not self.controller.show_flood:
                self.flood.set_depth([[0.0] * 15 for _ in range(15)])
                return
            grid = self.final_depth
            if self.replay_frames:
                index = min(len(self.replay_frames) - 1,
                            int(self.replay_t * len(self.replay_frames)))
                grid = self.replay_frames[index]
                self.replay_label = (
                    f"SIMULATOR FRAME {index + 1:02d}/{len(self.replay_frames)}"
                    " · 3 h event")
            else:
                grid = grid * theme_smooth(self.reveal)
                self.replay_label = ("AI PREDICTION REVEAL" if self.reveal < 1.0
                                     else "AI PREDICTION")
            self.flood.set_depth(grid)
            if force:
                self.flood.write()

        # ------------------------------------------------------------------ #
        def update(self, task):
            dt = min(0.1, ClockObject.getGlobalClock().getDt())
            self.clock_time += dt
            self.frame_count += 1
            self.camera.update(dt)
            self.handle_pointer()

            self.rain.update(dt)
            self.storm.update(dt)
            self.flood.set_time(self.clock_time)
            self.lakes.set_time(self.clock_time)

            if self.replay_pending:
                result = self.controller.simulator_frames()
                if result is not None:
                    self.replay_frames = result["frames"]
                    self.replay_pending = False
                    self.replay_t = 0.0
                    self.toast_show(f"Simulator replay: {len(self.replay_frames)} frames", 3.0)
                elif time.time() > self.replay_deadline:
                    self.replay_pending = False
                    self.toast_show("Simulator replay timed out", 3.0)
                self.replay_label = "PREPARING SIMULATOR REPLAY…"
            elif self.replay_frames:
                self.replay_t += dt / 5.0
                if self.replay_t >= 1.0:
                    self.replay_frames = None
                    self.replay_t = 0.0
                    self.toast_show("Simulator replay finished", 3.0)
            else:
                if self.reveal < 1.0:
                    self.reveal = min(1.0, self.reveal + dt / 1.8)
                self.replay_label = ("AI PREDICTION REVEAL" if self.reveal < 1.0
                                     else "AI PREDICTION")

            self.water_timer += dt
            if self.water_timer >= 0.075:
                self.water_timer = 0.0
                self.apply_water()

            if self.selected is not None:
                self.selection.move(*self.selected)
            elif self.hover is not None:
                self.selection.move(*self.hover, color=(0.35, 0.62, 0.75))
            else:
                self.selection.move(None, None)

            if self.frame_count > 8:
                self.frame_times.append(dt)
                if len(self.frame_times) > 900:
                    self.frame_times.pop(0)
                recent = self.frame_times[-60:]
                if recent:
                    self.fps = 1.0 / max(1e-4, sum(recent) / len(recent))

            self.ui_timer += dt
            if self.ui_timer >= 0.12:
                self.ui_timer = 0.0
                self.hud.state()

            if self.toast_timer > 0:
                self.toast_timer -= dt
                if self.toast_timer <= 0:
                    self.toast.set("")

            if self.opts.screenshot and self.frame_count >= self.opts.frames:
                self.capture()
                return task.done
            return task.cont

        # ------------------------------------------------------------------ #
        def capture(self) -> None:
            self.toast.set("")
            self.toast_timer = 0.0
            path = Path(self.opts.screenshot)
            if not path.is_absolute():
                path = ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            self.graphicsEngine.renderFrame()
            shot = PNMImage()
            saved = False
            if self.win.getScreenshot(shot):
                saved = shot.write(Filename.fromOsSpecific(str(path)))
            if not saved:
                self.win.saveScreenshot(Filename(str(path)))
            times = sorted(self.frame_times[20:]) or [1 / 60]
            mean_fps = 1.0 / (sum(times) / len(times))
            p95_ms = times[int(len(times) * 0.95) - 1] * 1000.0 if times else 0.0
            summary = {
                "app": "FLOODLINE AI 3D (Panda3D)",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "panda3d": __import__("panda3d").__version__,
                "resolution": self.resolution,
                "gpu_renderer": self.gpu_name,
                "gpu_vendor": self.win.getGsg().getDriverVendor(),
                "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
                "model_backend": self.controller.backend,
                "model_latency_ms": self.stats["latency_ms"],
                "rainfall_mm": self.controller.rainfall,
                "frames_measured": len(times),
                "mean_fps": round(mean_fps, 2),
                "p95_frame_ms": round(p95_ms, 2),
                "screenshot": str(path),
                "offline": not self.opts.show,
                "flooded_cells": self.stats["summary"]["flooded_cells"],
                "max_depth_m": self.stats["summary"]["max_depth_m"],
            }
            RESULTS.mkdir(parents=True, exist_ok=True)
            log_path = RESULTS / f"run_{self.opts.tag}.json"
            try:
                log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except OSError as exc:
                print("FLOODLINE AI 3D: cannot write performance log:", exc)
            print("FLOODLINE AI 3D SUMMARY:", json.dumps(summary))
            self.userExit()

    return App()


def theme_smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def main(argv=None) -> None:
    opts = parse_args(argv)
    loadPrcFileData("", "win-size 1600 900")
    loadPrcFileData("", "window-title FLOODLINE AI 3D Command Centre")
    loadPrcFileData("", "framebuffer-multisample 1")
    loadPrcFileData("", "multisamples 4")
    loadPrcFileData("", "textures-power-2 none")
    loadPrcFileData("", "sync-video 1")
    loadPrcFileData("", "show-frame-rate-meter 0")
    if opts.screenshot and not opts.show:
        loadPrcFileData("", "window-type offscreen")
    try:
        app = build_app(opts)
        app.run()
    except Exception as exc:  # pragma: no cover - surface start-up failures
        import traceback
        traceback.print_exc()
        print(f"FLOODLINE AI 3D: start-up failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
