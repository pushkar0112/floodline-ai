"""Dark command-centre interface drawn in Panda3D's 2D layer.

Every text column has a fixed width.  Dynamic strings are measured and fitted
to that width, so no label can collide with the column beside it or run off the
edge of its panel.
"""

from __future__ import annotations

from panda3d.core import NodePath

from . import theme
from .theme import Label, card

LEFT_TEXT = 0.54         # usable width inside the left panel
RIGHT_VALUE = 0.40       # widest value in the right panel
RIGHT_TEXT = 0.66        # widest wrapped line in the right panel


class Button:
    def __init__(self, hud, x0, x1, z0, z1, label: str, callback,
                 cost: str | None = None, key: str | None = None,
                 accent=theme.ACCENT, label_scale: float = 0.021,
                 label_align: str = "left", label_fit: float | None = None) -> None:
        self.hud = hud
        self.rect = (x0, x1, z0, z1)
        self.callback = callback
        self.accent = accent
        self.active = False
        self.hover = False
        self.bg = card(hud.root, x0, x1, z0, z1, (*theme.PANEL_ALT, 0.96))
        self.strip = card(hud.root, x0, x0 + 0.012, z0, z1, (*accent, 0.9))
        zc = (z0 + z1) * 0.5
        if key:
            self.key_label = Label(hud.root, x0 + 0.026, zc - 0.008, key, 0.022,
                                   theme.TEXT_MUTED, bold=True)
            tx = x0 + 0.070
        else:
            self.key_label = None
            tx = x0 + 0.024
        if label_align == "center":
            tx = (x0 + x1) * 0.5
        self.label = Label(hud.root, tx, zc - 0.008, label, label_scale, theme.TEXT,
                           align=label_align, fit_width=label_fit)
        self.cost = None
        if cost:
            self.cost = Label(hud.root, x1 - 0.018, zc - 0.008, cost, 0.019,
                              theme.TEXT_DIM, align="right")
        self._refresh()

    def _refresh(self) -> None:
        if self.active:
            colour = (0.15, 0.36, 0.48, 0.97)
            self.strip.show(True)
            self.label.color(theme.WHITE)
        elif self.hover:
            colour = (0.10, 0.20, 0.27, 0.97)
            self.strip.show(False)
            self.label.color(theme.CYAN)
        else:
            colour = (*theme.PANEL_ALT, 0.96)
            self.strip.show(False)
            self.label.color(theme.TEXT)
        self.bg.setColor(*colour)

    def set_active(self, active: bool) -> None:
        self.active = active
        self._refresh()

    def set_hover(self, hover: bool) -> None:
        if hover != self.hover:
            self.hover = hover
            self._refresh()

    def contains(self, x: float, z: float) -> bool:
        x0, x1, z0, z1 = self.rect
        return x0 <= x <= x1 and z0 <= z <= z1


class Slider:
    def __init__(self, hud, x0, x1, z: float, callback) -> None:
        self.hud = hud
        self.x0, self.x1, self.z = x0, x1, z
        self.callback = callback
        self.track = card(hud.root, x0, x1, z - 0.008, z + 0.008,
                          (0.09, 0.14, 0.19, 0.95))
        self.fill = card(hud.root, x0, x0, z - 0.008, z + 0.008,
                         (*theme.ACCENT, 0.95))
        self.knob = card(hud.root, x0 - 0.006, x0 + 0.006, z - 0.024, z + 0.024,
                         (*theme.WHITE, 1.0))
        self.value = 600.0
        self.dragging = False
        self.set_value(600, notify=False)

    def set_value(self, value: float, notify: bool = False) -> None:
        value = max(0.0, min(1000.0, value))
        self.value = value
        t = value / 1000.0
        x = self.x0 + (self.x1 - self.x0) * t
        self.fill.removeNode()
        self.fill = card(self.hud.root, self.x0, max(self.x0 + 0.001, x),
                         self.z - 0.008, self.z + 0.008, (*theme.ACCENT, 0.95))
        self.knob.removeNode()
        self.knob = card(self.hud.root, x - 0.005, x + 0.005, self.z - 0.022,
                         self.z + 0.022, (*theme.WHITE, 1.0))
        if notify:
            self.callback(value)

    def hit(self, x: float, z: float) -> bool:
        return (self.x0 - 0.01 <= x <= self.x1 + 0.01
                and self.z - 0.03 <= z <= self.z + 0.03)

    def drag_to(self, x: float) -> None:
        t = (x - self.x0) / max(1e-6, self.x1 - self.x0)
        self.set_value(round(t * 1000.0 / 25.0) * 25.0, notify=True)


class Hud:
    def __init__(self, base, app) -> None:
        self.base = base
        self.app = app
        theme.set_pixel_scale(base.win.getYSize() * 0.5)
        self.aspect = base.getAspectRatio()
        self.root = base.aspect2d.attachNewNode("hud")
        self.buttons: list[Button] = []
        self.labels: dict[str, Label] = {}
        self.sliders: list[Slider] = []
        self.inter_buttons: dict[str, Button] = {}
        self.layer_button: Button | None = None
        self.severity_card: NodePath | None = None
        self.resize()
        self._build()

    # ------------------------------------------------------------------ #
    def resize(self) -> None:
        a = self.base.getAspectRatio()
        self.aspect = a
        self.L0 = -a + 0.03
        self.L1 = self.L0 + 0.62
        self.R1 = a - 0.03
        self.R0 = self.R1 - 0.75
        self.TOP = 0.975
        self.BOTTOM = -0.975

    def text(self, key: str, x: float, z: float, text: str, scale: float,
             colour=theme.TEXT, align: str = "left", bold: bool = False,
             fit_width: float | None = None) -> Label:
        label = Label(self.root, x, z, text, scale, colour, align=align, bold=bold,
                      fit_width=fit_width)
        self.labels[key] = label
        return label

    def set(self, key: str, text: str) -> None:
        label = self.labels.get(key)
        if label is not None:
            label.set(text)

    def set_fit(self, key: str, text: str, max_width: float) -> None:
        label = self.labels.get(key)
        if label is not None:
            label.set_fit(text, max_width)

    def button(self, key, x0, x1, z0, z1, label, callback, cost=None, hotkey=None,
               accent=theme.ACCENT, label_scale=0.021, label_align="left",
               label_fit=None) -> Button:
        b = Button(self, x0, x1, z0, z1, label, callback, cost=cost, key=hotkey,
                   accent=accent, label_scale=label_scale, label_align=label_align,
                   label_fit=label_fit)
        self.buttons.append(b)
        self.labels[key] = b.label
        return b

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        L0, L1, R0, R1 = self.L0, self.L1, self.R0, self.R1
        card(self.root, L0, L1, self.BOTTOM, self.TOP, (*theme.PANEL, 0.94))
        card(self.root, L1, L1 + 0.004, self.BOTTOM, self.TOP, (*theme.PANEL_EDGE, 0.9))
        card(self.root, R0, R1, self.BOTTOM, self.TOP, (*theme.PANEL, 0.94))
        card(self.root, R0 - 0.004, R0, self.BOTTOM, self.TOP, (*theme.PANEL_EDGE, 0.9))
        # top status bar over the viewport
        card(self.root, L1 + 0.02, R0 - 0.02, 0.912, 0.972, (*theme.PANEL, 0.78))

        # ---------------- header ---------------- #
        self.text("title", L0 + 0.03, 0.934, "FLOODLINE AI", 0.056, theme.TEXT,
                  bold=True, fit_width=LEFT_TEXT)
        self.text("subtitle", L0 + 0.03, 0.888, "3D COMMAND CENTRE - SAFE BENGALURU",
                  0.018, theme.TEXT_DIM, fit_width=LEFT_TEXT)
        card(self.root, L0 + 0.03, L1 - 0.03, 0.874, 0.876, (*theme.PANEL_EDGE, 0.8))

        # ---------------- rainfall ---------------- #
        self.text("rain_head", L0 + 0.03, 0.848, "RAINFALL / 3 HOUR EVENT", 0.018,
                  theme.TEXT_DIM, bold=True, fit_width=LEFT_TEXT)
        self.text("rain_value", L0 + 0.03, 0.784, "600 mm", 0.052, theme.ACCENT,
                  bold=True, fit_width=0.34)
        self.text("rain_note", L0 + 0.03, 0.750, "synthetic storm", 0.017,
                  theme.TEXT_MUTED, fit_width=LEFT_TEXT)
        self.sliders.append(Slider(self, L0 + 0.05, L1 - 0.05, 0.712,
                                   self.app.on_rain_slider))
        self.text("rain_min", L0 + 0.05, 0.680, "0", 0.017, theme.TEXT_MUTED)
        self.text("rain_max", L1 - 0.05, 0.680, "1000", 0.017, theme.TEXT_MUTED,
                  align="right")

        presets = [("0", 0.0, "Dry"), ("300", 300.0, "Light"),
                   ("600", 600.0, "Severe"), ("900", 900.0, "Extreme")]
        gap = 0.008
        width = (L1 - 0.04 - (L0 + 0.04) - 3 * gap) / 4
        for i, (_, mm, name) in enumerate(presets):
            x0 = L0 + 0.04 + i * (width + gap)
            self.button(f"preset_{name}", x0, x0 + width, 0.612, 0.664, name,
                        lambda _=None, v=mm: self.app.on_preset(v),
                        accent=theme.CYAN, label_scale=0.019, label_align="center",
                        label_fit=width - 0.03)
        self.button("historical", L0 + 0.04, L1 - 0.04, 0.540, 0.592,
                    "LOAD HISTORICAL - ERA5", self.app.on_historical,
                    accent=theme.VIOLET, label_scale=0.018, label_fit=0.46)

        card(self.root, L0 + 0.03, L1 - 0.03, 0.522, 0.524, (*theme.PANEL_EDGE, 0.8))
        self.text("inter_head", L0 + 0.03, 0.498, "INTERVENTIONS", 0.018,
                  theme.TEXT_DIM, bold=True)
        from game.interventions import INTERVENTIONS
        top = 0.466
        for i, iv in enumerate(INTERVENTIONS):
            z1 = top - i * 0.074
            b = self.button(f"iv_{iv.id}", L0 + 0.04, L1 - 0.04, z1 - 0.062, z1,
                            iv.name, lambda _=None, ident=iv.id: self.app.on_tool(ident),
                            cost=f"Rs {iv.cost:,}", hotkey=str(i + 1),
                            accent=theme.GREEN, label_scale=0.020, label_fit=0.30)
            self.inter_buttons[iv.id] = b

        card(self.root, L0 + 0.03, L1 - 0.03, 0.160, 0.162, (*theme.PANEL_EDGE, 0.8))
        self.text("action_head", L0 + 0.03, 0.136, "ACTIONS", 0.018, theme.TEXT_DIM,
                  bold=True)
        actions = [
            ("advise", "AI ADVISE - OPENVINO", self.app.on_advise, theme.GREEN),
            ("compare", "COMPARE ORIGINAL CITY", self.app.on_compare, theme.CYAN),
            ("replay", "REPLAY STORM FRAMES", self.app.on_replay, theme.VIOLET),
            ("layer", "FLOOD LAYER - ON", self.app.on_toggle_layer, theme.ACCENT),
            ("reset", "RESET SCENARIO", self.app.on_reset, theme.AMBER),
        ]
        for i, (key, label, cb, accent) in enumerate(actions):
            z1 = 0.104 - i * 0.058
            b = self.button(f"act_{key}", L0 + 0.04, L1 - 0.04, z1 - 0.048, z1,
                            label, cb, accent=accent, label_scale=0.018,
                            label_fit=0.50)
            if key == "layer":
                self.layer_button = b

        self.text("legend_head", L0 + 0.03, -0.212, "FLOOD DEPTH (m)", 0.018,
                  theme.TEXT_DIM, bold=True)
        legend = [
            ("0.00 - 0.15   shallow", (0.22, 0.62, 0.80)),
            ("0.15 - 0.45   road flooding", (0.16, 0.44, 0.74)),
            ("0.45 - 0.90   property flooding", (0.30, 0.34, 0.86)),
            ("0.90 +   severe", (0.62, 0.30, 0.86)),
        ]
        for i, (label, colour) in enumerate(legend):
            z = -0.252 - i * 0.034
            card(self.root, L0 + 0.04, L0 + 0.075, z - 0.010, z + 0.010, (*colour, 0.95))
            self.text(f"legend_{i}", L0 + 0.09, z - 0.007, label, 0.018,
                      theme.TEXT_DIM, fit_width=0.44)
        self.text("note", L0 + 0.03, -0.402,
                  "Depths are simulator-trained estimates,\nnot real-world forecasts.",
                  0.017, theme.TEXT_MUTED)

        # ---------------- model / quality / camera / demo controls ---------------- #
        z = -0.460
        self.text("model_head", L0 + 0.03, z, "MODEL", 0.018, theme.TEXT_DIM, bold=True)
        z -= 0.030
        btn_w = (L1 - L0 - 0.08) / 2 - 0.004
        self.button("model_expanded", L0 + 0.04, L0 + 0.04 + btn_w, z - 0.040, z + 0.002,
                    "Expanded", lambda _=None: self.app.on_model_switch("expanded"),
                    accent=theme.ACCENT, label_scale=0.017, label_align="center",
                    label_fit=btn_w - 0.02)
        self.button("model_v1", L0 + 0.04 + btn_w + 0.008, L1 - 0.04, z - 0.040, z + 0.002,
                    "V1 Classic", lambda _=None: self.app.on_model_switch("v1"),
                    accent=theme.CYAN, label_scale=0.017, label_align="center",
                    label_fit=btn_w - 0.02)
        z -= 0.052

        self.text("quality_head", L0 + 0.03, z, "QUALITY", 0.018, theme.TEXT_DIM, bold=True)
        z -= 0.030
        qnames = ("low", "medium", "high")
        qw = (L1 - L0 - 0.08 - 2 * 0.006) / 3
        for i, qn in enumerate(qnames):
            x0 = L0 + 0.04 + i * (qw + 0.006)
            self.button(f"quality_{qn}", x0, x0 + qw, z - 0.040, z + 0.002, qn.capitalize(),
                        lambda _=None, q=qn: self.app.on_quality(q),
                        accent=theme.VIOLET, label_scale=0.017, label_align="center",
                        label_fit=qw - 0.02)
        z -= 0.052

        self.text("camera_head", L0 + 0.03, z, "CAMERA", 0.018, theme.TEXT_DIM, bold=True)
        z -= 0.030
        self.button("cam_overview", L0 + 0.04, L0 + 0.04 + btn_w, z - 0.040, z + 0.002,
                    "Overview", lambda _=None: self.app.on_camera_preset("overview"),
                    accent=theme.AMBER, label_scale=0.017, label_align="center",
                    label_fit=btn_w - 0.02)
        self.button("cam_street", L0 + 0.04 + btn_w + 0.008, L1 - 0.04, z - 0.040, z + 0.002,
                    "Street", lambda _=None: self.app.on_camera_preset("street"),
                    accent=theme.AMBER, label_scale=0.017, label_align="center",
                    label_fit=btn_w - 0.02)
        z -= 0.052

        self.text("demo_head", L0 + 0.03, z, "DEMO", 0.018, theme.TEXT_DIM, bold=True)
        z -= 0.030
        dw = (L1 - L0 - 0.08 - 2 * 0.006) / 3
        self.button("demo_start", L0 + 0.04, L0 + 0.04 + dw, z - 0.040, z + 0.002,
                    "Start", lambda _=None: self.app.on_demo_start(),
                    accent=theme.GREEN, label_scale=0.017, label_align="center",
                    label_fit=dw - 0.02)
        self.button("demo_pause", L0 + 0.04 + dw + 0.006, L0 + 0.04 + 2 * dw + 0.006,
                    z - 0.040, z + 0.002, "Pause",
                    lambda _=None: self.app.on_demo_pause(),
                    accent=theme.GREEN, label_scale=0.017, label_align="center",
                    label_fit=dw - 0.02)
        self.button("demo_restart", L0 + 0.04 + 2 * dw + 0.012, L1 - 0.04,
                    z - 0.040, z + 0.002, "Restart",
                    lambda _=None: self.app.on_demo_restart(),
                    accent=theme.GREEN, label_scale=0.017, label_align="center",
                    label_fit=dw - 0.02)

        # ---------------- right panel ---------------- #
        self.text("sit_head", R0 + 0.03, 0.912, "SITUATION", 0.023, theme.TEXT_DIM,
                  bold=True)
        self.severity_card = card(self.root, R1 - 0.23, R1 - 0.03, 0.888, 0.928,
                                  (*theme.GREEN, 0.9))
        self.text("severity", R1 - 0.04, 0.898, "LOW", 0.026, (0.03, 0.06, 0.08),
                  align="right", bold=True, fit_width=0.17)

        rows = [
            ("budget", "Budget", "Rs 50,000"),
            ("spent", "Spent", "Rs 0"),
            ("count", "Interventions", "0"),
            ("pop", "Residents exposed", "0"),
            ("pop_share", "Resident share", "0.0%"),
            ("land", "Flooded land", "0 / 214 cells"),
            ("roads", "Flooded roads", "0"),
            ("buildings", "Flooded buildings", "0"),
            ("maxdepth", "Max depth", "0.00 m"),
            ("meandepth", "Mean depth", "0.000 m"),
            ("latency", "AI inference", "- ms"),
            ("fps", "Render FPS", "-"),
            ("frametime", "Frame time", "- ms"),
            ("model", "Model", "-"),
            ("device", "Device", "-"),
            ("backend", "Backend", "-"),
            ("gpu", "GPU", "-"),
            ("hardware", "Threads / res", "-"),
        ]
        z = 0.850
        for i, (key, label, value) in enumerate(rows):
            if i in (3, 10, 13):
                card(self.root, R0 + 0.03, R1 - 0.03, z + 0.014, z + 0.015,
                     (*theme.PANEL_EDGE, 0.7))
                z -= 0.010
            self.text(f"l_{key}", R0 + 0.03, z - 0.018, label, 0.019, theme.TEXT_DIM)
            self.text(f"v_{key}", R1 - 0.045, z - 0.020, value, 0.0205, theme.TEXT,
                      align="right", bold=True, fit_width=RIGHT_VALUE)
            z -= 0.043

        z -= 0.012
        card(self.root, R0 + 0.03, R1 - 0.03, z + 0.008, z + 0.009, (*theme.PANEL_EDGE, 0.8))
        self.text("sel_head", R0 + 0.03, z - 0.020, "SELECTED INFRASTRUCTURE", 0.019,
                  theme.ACCENT, bold=True)
        z -= 0.050
        for key, label in (("tile_type", "Type"), ("tile_elev", "Elevation"),
                           ("tile_drain", "Drain cap."), ("tile_block", "Blockage"),
                           ("tile_depth", "Depth (m)"), ("tile_iv", "Intervention")):
            self.text(f"l_{key}", R0 + 0.03, z - 0.018, label, 0.019, theme.TEXT_DIM)
            self.text(f"v_{key}", R1 - 0.045, z - 0.019, "-", 0.0205, theme.TEXT,
                      align="right", bold=True, fit_width=RIGHT_VALUE)
            z -= 0.038
        self.text("tile_hint", R0 + 0.03, z - 0.020,
                  "Click a tile to inspect it.", 0.018, theme.TEXT_MUTED)
        z -= 0.052

        card(self.root, R0 + 0.03, R1 - 0.03, z + 0.006, z + 0.007, (*theme.PANEL_EDGE, 0.8))
        self.text("rec_head", R0 + 0.03, z - 0.020, "AI RECOMMENDATION", 0.019,
                  theme.GREEN, bold=True)
        z -= 0.046
        for i in range(3):
            self.text(f"rec_{i}", R0 + 0.03, z - 0.018, "-", 0.019, theme.TEXT,
                      fit_width=RIGHT_TEXT)
            z -= 0.034
        self.text("rec_note", R0 + 0.03, z - 0.014, "Press AI advise.", 0.018,
                  theme.TEXT_MUTED, fit_width=RIGHT_TEXT)

        # before / after comparison of the same storm
        cmp_z = -0.470
        card(self.root, R0 + 0.03, R1 - 0.03, cmp_z + 0.030, cmp_z + 0.031,
             (*theme.PANEL_EDGE, 0.8))
        self.text("cmp_head", R0 + 0.03, cmp_z + 0.002,
                  "BEFORE / AFTER - SAME STORM", 0.019, theme.CYAN, bold=True)
        self.text("cmp_hint", R0 + 0.03, cmp_z - 0.030,
                  "original city  ->  modified city", 0.017, theme.TEXT_MUTED)
        for i, (key, label) in enumerate((("cells", "Flooded cells"),
                                          ("people", "Residents exposed"),
                                          ("depth", "Mean depth"))):
            row_z = cmp_z - 0.068 - i * 0.040
            self.text(f"l_cmp_{key}", R0 + 0.03, row_z, label, 0.019, theme.TEXT_DIM)
            self.text(f"v_cmp_{key}", R1 - 0.045, row_z, "-", 0.0205, theme.TEXT,
                      align="right", bold=True, fit_width=RIGHT_VALUE)
        self.text("cmp_delta", R0 + 0.03, cmp_z - 0.208, "", 0.018, theme.GREEN,
                  fit_width=RIGHT_TEXT)

        # ---------------- top / bottom bars ---------------- #
        self.text("topbar", L1 + 0.05, 0.932, "", 0.020, theme.TEXT_DIM,
                  fit_width=R0 - L1 - 0.12)
        hint_x = (L1 + R0) * 0.5
        card(self.root, hint_x - 0.46, hint_x + 0.46, -0.972, -0.944,
             (*theme.PANEL, 0.75))
        self.text("hint", hint_x, -0.958,
                  "Right-drag orbit  |  Wheel zoom  |  Middle-drag pan  |  "
                  "Click a tile  |  Space replay",
                  0.017, theme.TEXT_DIM, align="center", fit_width=0.88)

    # ------------------------------------------------------------------ #
    def state(self) -> None:
        """Refresh every dynamic label from the scenario controller."""
        app = self.app
        ctl = app.controller
        s = app.stats
        summary = s["summary"]
        self.set("rain_value", f"{s['rainfall']:.0f} mm")
        self.set_fit("rain_note", s["source"], LEFT_TEXT)
        self.set_fit("severity", s["severity"], 0.17)
        self.severity_card.setColor(*s["severity_colour"], 0.92)

        self.set_fit("v_budget", f"Rs {s['budget']:,}", RIGHT_VALUE)
        self.set_fit("v_spent", f"Rs {s['spent']:,}", RIGHT_VALUE)
        self.set("v_count", str(s["interventions"]))
        self.set_fit("v_pop", f"{summary['affected_population']:,}", RIGHT_VALUE)
        share = (summary["affected_population"] / max(1, s["population"])) * 100
        self.set("v_pop_share", f"{share:.1f}%")
        self.set_fit("v_land", f"{summary['flooded_cells']} / {summary['land_cells']} cells",
                     RIGHT_VALUE)
        self.set("v_roads", str(summary["flooded_roads"]))
        self.set("v_buildings", str(summary["flooded_buildings"]))
        self.set_fit("v_maxdepth", f"{summary['max_depth_m']:.2f} m", RIGHT_VALUE)
        self.set_fit("v_meandepth", f"{summary['mean_depth_m']:.3f} m", RIGHT_VALUE)
        self.set_fit("v_latency", f"{s['latency_ms']:.2f} ms", RIGHT_VALUE)
        self.set("v_fps", f"{app.fps:.0f}")
        self.set_fit("v_frametime", f"{1000.0 / max(1e-3, app.fps):.1f} ms", RIGHT_VALUE)
        self.set_fit("v_model", s["model"], RIGHT_VALUE)
        self.set_fit("v_device", s["device"], RIGHT_VALUE)
        self.set_fit("v_backend", s["backend"], RIGHT_VALUE)
        self.set_fit("v_gpu", app.gpu_short, RIGHT_VALUE)
        self.set_fit("v_hardware", f"{app.threads}T / {app.resolution}", RIGHT_VALUE)

        info = ctl.tile_info(*app.selected) if app.selected else None
        if info:
            self.set_fit("v_tile_type", info["type"].capitalize(), RIGHT_VALUE)
            self.set("v_tile_elev", f"{info['elevation']:.2f}")
            self.set("v_tile_drain", f"{info['drainage']:.0f}")
            self.set("v_tile_block", f"{info['blockage'] * 100:.0f}%")
            self.set("v_tile_depth", f"{info['water']:.3f}")
            self.set_fit("v_tile_iv", info["intervention"] if info["intervention"] != "none"
                         else "-", RIGHT_VALUE)
        else:
            for key in ("tile_type", "tile_elev", "tile_drain", "tile_block",
                        "tile_depth", "tile_iv"):
                self.set(f"v_{key}", "-")

        plan = ctl.advisor_plan
        for i in range(3):
            if i < len(plan):
                action = plan[i]
                name = {
                    "clean_drain": "Clean drains",
                    "retention_pond": "Retention pond",
                    "raise_road": "Raise road",
                    "relocate_residents": "Relocate",
                }.get(action["action"], action["action"])
                self.set_fit(f"rec_{i}",
                             f"{i + 1}. {name} ({action['x']},{action['y']}) saves "
                             f"{action['avoided_exposure']} exposed", RIGHT_TEXT)
            else:
                self.set(f"rec_{i}", "-" if i else "")
        self.set_fit("rec_note", ctl.advisor_message, RIGHT_TEXT)
        before = s["before"]
        self.set_fit("v_cmp_cells", f"{before['flooded_cells']} -> {summary['flooded_cells']}",
                     RIGHT_VALUE)
        self.set_fit("v_cmp_people",
                     f"{before['affected_population']:,} -> "
                     f"{summary['affected_population']:,}", RIGHT_VALUE)
        self.set_fit("v_cmp_depth",
                     f"{before['mean_depth_m']:.2f} -> {summary['mean_depth_m']:.2f} m",
                     RIGHT_VALUE)
        delta = summary["affected_population"] - before["affected_population"]
        if abs(delta) < 1:
            self.set("cmp_delta", "Same exposure as the original city.")
        elif delta < 0:
            self.set_fit("cmp_delta", f"Interventions protect {-delta:,} residents.",
                         RIGHT_TEXT)
        else:
            self.set_fit("cmp_delta", f"Exposure is {delta:,} residents higher.",
                         RIGHT_TEXT)

        mode = "ORIGINAL CITY" if ctl.view_baseline else "MODIFIED CITY"
        self.set("topbar",
                 f"VIEW  {mode}   |   TOOL  {app.tool_name}   |   "
                 f"RAIN  {s['rainfall']:.0f} mm   |   {app.replay_label}")
        self.set("act_compare", "SHOW MODIFIED CITY" if ctl.view_baseline
                 else "COMPARE ORIGINAL CITY")
        self.set("act_layer", f"FLOOD LAYER - {'ON' if ctl.show_flood else 'OFF'}")
        if self.layer_button is not None:
            self.layer_button.set_active(not ctl.show_flood)
        for iv_id, button in self.inter_buttons.items():
            button.set_active(app.tool == iv_id)
        self.set_fit("historical", "LOAD HISTORICAL - " + ctl.historical_label, 0.46)

    # ------------------------------------------------------------------ #
    def over_panel(self, x: float, z: float) -> bool:
        return x <= self.L1 + 0.01 or x >= self.R0 - 0.01 or z >= 0.905 or z <= -0.925

    def handle_motion(self, x: float, z: float) -> None:
        for b in self.buttons:
            b.set_hover(b.contains(x, z))

    def handle_down(self, x: float, z: float) -> bool:
        for slider in self.sliders:
            if slider.hit(x, z):
                slider.dragging = True
                slider.drag_to(x)
                return True
        for b in self.buttons:
            if b.contains(x, z):
                b.callback()
                return True
        return False

    def handle_drag(self, x: float, z: float) -> bool:
        for slider in self.sliders:
            if slider.dragging:
                slider.drag_to(x)
                return True
        return False

    def handle_up(self) -> None:
        for slider in self.sliders:
            slider.dragging = False

    def sync_slider(self, value: float) -> None:
        for slider in self.sliders:
            if abs(slider.value - value) > 1:
                slider.set_value(value, notify=False)
