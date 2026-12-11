"""Screen 4: AI Intelligence Centre (Sample/Demo Preview ready for ONNX/OpenVINO)."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
import numpy as np
import pygame

from ai.inference import predict_flood_depth
from ai.predictor_router import (
    MODEL_MODE_LABELS,
    MODEL_MODE_SIMULATOR,
    MODEL_MODE_V2_1,
    MODEL_MODE_V2_2,
    compare_model_with_simulator,
    get_configured_model_mode,
    validate_model_mode,
)

_LEGACY_PREDICT_REF = predict_flood_depth
from game.city_map import DISTRICT_ACCENTS
from game.game_state import (
    MAX_RAINFALL_MM,
    CityState,
    classify_rainfall_forecast,
)
from game.guidance import explain_model_mode
from game.map_renderer import create_map_view
from game.settings import COLORS, SCREEN_INTELLIGENCE, SCREEN_PREPARATION, WINDOW_WIDTH, get_font
from game.ui_components import (
    Button,
    TopNavBar,
    ToastManager,
    draw_badge,
    draw_panel,
    draw_progress_bar,
    draw_text_wrapped,
)


RISK_BADGE_COLORS = {
    "LOW": ((18, 62, 48), COLORS.ACCENT_GREEN_BRIGHT),
    "MODERATE": ((68, 52, 18), COLORS.WARNING),
    "HIGH": ((78, 36, 20), (251, 146, 60)),
    "CRITICAL": ((80, 22, 28), COLORS.DANGER),
}


def build_commissioner_advisor_notes(
    city_state: CityState,
    prediction: Optional[dict[str, Any]],
) -> list[str]:
    """Generate plain-language rule-based explanations from model outputs & tile properties.

    Strictly rule-based (no LLM) and clearly separated from model `recommendations`.
    Handles missing or partial `prediction` data safely.
    """
    notes: list[str] = []
    pred = prediction if isinstance(prediction, dict) else {}
    d_risks = pred.get("district_risks") if isinstance(pred.get("district_risks"), dict) else {}
    depth_raw = pred.get("depth_grid_m")
    depth_grid: Optional[np.ndarray] = None
    if depth_raw is not None:
        try:
            arr = np.asarray(depth_raw, dtype=np.float32)
            if arr.shape == (city_state.grid_size, city_state.grid_size):
                depth_grid = arr
        except (TypeError, ValueError):
            depth_grid = None

    # 1. District risk ranking explanation from available model output
    highest_did = None
    if d_risks:
        ranked = sorted(
            (
                (float((info or {}).get("risk_score", 0.0)), did, info or {})
                for did, info in d_risks.items()
                if isinstance(info, dict)
            ),
            reverse=True,
        )
        if ranked:
            top_score, highest_did, top_info = ranked[0]
            d_name = city_state.get_district_info(highest_did).name.title()
            level = str(top_info.get("level", "UNKNOWN"))
            mean_d = float(top_info.get("mean_depth_m", 0.0))
            severity, _, _ = classify_rainfall_forecast(city_state.rainfall_mm)
            notes.append(
                f"At {city_state.rainfall_mm:.0f} mm ({severity}), {d_name} has the highest predicted flood risk ({level}, {int(round(top_score * 100))}% risk, {mean_d:.2f}m mean depth)."
            )
    if not notes:
        notes.append(
            "Model district risk output is unavailable; inspect low-elevation South District tiles first."
        )

    # 2. Selected tile physical + predicted risk explanation
    tile = city_state.get_selected_tile()
    if tile is not None:
        nearby_clogged = sum(
            1
            for r in range(max(0, tile.row - 2), min(city_state.grid_size, tile.row + 3))
            for c in range(max(0, tile.col - 2), min(city_state.grid_size, tile.col + 3))
            if city_state.grid[r][c].tile_type == "drainage"
            and city_state.grid[r][c].drain_clogged
        )
        tile_depth = float(depth_grid[tile.row, tile.col]) if depth_grid is not None else None
        low_elev = tile.elevation_m < 3.5

        if tile.tile_type == "drainage" and tile.drain_clogged:
            notes.append(
                f"Drain ({tile.row},{tile.col}) in {tile.district_id.title()} is clogged ({int(tile.drainage_capacity * 100)}% cap): Clean Drains (₹8L) restores 92% cap and may ease runoff."
            )
        elif low_elev and nearby_clogged > 0:
            notes.append(
                f"{tile.district_id.title()} ({tile.row},{tile.col}) has low elevation ({tile.elevation_m:.2f}m) & {nearby_clogged} clogged drain(s): Clean Drains (₹8L) may help local flow."
            )
        elif tile.tile_type == "residential" and not tile.residents_relocated and tile_depth is not None and tile_depth >= 0.45:
            notes.append(
                f"Home ({tile.row},{tile.col}) in {tile.district_id.title()} faces {tile_depth:.2f}m depth ({tile.households} homes): Relocate Residents (₹15L) cuts exposure without lowering water depth."
            )
        elif tile.tile_type == "road" and not tile.road_raised and tile_depth is not None and tile_depth >= 0.45:
            notes.append(
                f"Road ({tile.row},{tile.col}) in {tile.district_id.title()} faces {tile_depth:.2f}m depth: Raise Road (₹12L) adds +0.90m elevation to help transit."
            )
        else:
            depth_phrase = f", predicted depth {tile_depth:.2f}m" if tile_depth is not None else ""
            notes.append(
                f"Selected {tile.display_type.lower()} ({tile.row},{tile.col}) [{tile.district_id}] at {tile.elevation_m:.2f}m{depth_phrase}."
            )

    # 3. Rule-based mitigation explanation from actual city infrastructure state (with location, reason, action & cost)
    target_did = highest_did or "SOUTH"
    target_name = city_state.get_district_info(target_did).name.title()
    target_stats = city_state.get_district_stats(target_did)
    if target_stats["clogged_drains"] > 0:
        notes.append(
            f"{target_name} has {target_stats['clogged_drains']} clogged drain(s) at avg {target_stats['avg_elevation_m']:.1f}m: Clean Drains (₹8L) may improve local runoff."
        )
    elif target_stats["retention_ponds"] == 0:
        notes.append(
            f"{target_name} has 0 retention ponds: Build Retention Pond (₹18L) on an Empty/Park plot adds local storage capacity."
        )
    else:
        notes.append(
            f"{target_name} drains are clear: consider Raise Road (₹12L) for corridors or Relocate Residents (₹15L) for exposed homes."
        )

    return notes[:3]


class IntelligenceCentreScreen:
    """Displays district risk levels, flood heatmap, predicted depths, hotspots, AI tips, and Advisor."""

    def __init__(
        self,
        city_state: CityState,
        toast: ToastManager,
        on_navigate: Callable[[str], None],
        on_save: Optional[Callable[[], None]] = None,
        get_model_mode: Optional[Callable[[], str]] = None,
        set_model_mode: Optional[Callable[[str], None]] = None,
        map_renderer_mode: Optional[str] = None,
        on_play_sfx: Optional[Callable[[str], None]] = None,
        on_expand_map: Optional[Callable[[], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.toast = toast
        self.on_navigate = on_navigate
        self.on_play_sfx = on_play_sfx
        self.on_expand_map = on_expand_map
        self._win_w = WINDOW_WIDTH
        self._win_h = 760
        self.nav_bar = TopNavBar(on_navigate=on_navigate, on_save=on_save)
        self.map_view = create_map_view(
            origin_x=24,
            origin_y=114,
            tile_size=34,
            width=540,
            height=508,
            mode=map_renderer_mode,
            show_grid=True,
            on_expand=on_expand_map,
        )

        self._local_model_mode = get_configured_model_mode()
        self._get_model_mode_cb = get_model_mode
        self._set_model_mode_cb = set_model_mode

        self.prediction: Optional[dict[str, Any]] = None
        self.simulator_prediction: Optional[dict[str, Any]] = None
        self.model_comparison: Optional[dict[str, Any]] = None
        self._last_revision = -1
        self._last_rainfall = -1.0
        self._last_model_mode = ""

        # Minimal 3-way model selector on right side of top status bar
        self.btn_mode_simulator = Button(
            pygame.Rect(736, 74, 168, 28),
            MODEL_MODE_LABELS[MODEL_MODE_SIMULATOR],
            on_click=lambda: self.select_model_mode(MODEL_MODE_SIMULATOR),
            font_size=12,
            radius=6,
        )
        self.btn_mode_v2_1 = Button(
            pygame.Rect(910, 74, 168, 28),
            MODEL_MODE_LABELS[MODEL_MODE_V2_1],
            on_click=lambda: self.select_model_mode(MODEL_MODE_V2_1),
            font_size=12,
            radius=6,
        )
        self.btn_mode_v2_2 = Button(
            pygame.Rect(1084, 74, 172, 28),
            MODEL_MODE_LABELS[MODEL_MODE_V2_2],
            on_click=lambda: self.select_model_mode(MODEL_MODE_V2_2),
            font_size=12,
            radius=6,
        )
        self.model_buttons = [self.btn_mode_simulator, self.btn_mode_v2_1, self.btn_mode_v2_2]

        # Row 1 (y=630): Light / Forecast / Severe presets + Custom rainfall input & Set
        self.btn_light = Button(
            pygame.Rect(24, 630, 126, 30),
            "100 mm • Light",
            on_click=lambda: self._set_rainfall(100.0),
            font_size=12,
            radius=7,
        )
        self.btn_forecast = Button(
            pygame.Rect(156, 630, 126, 30),
            "145 mm • Forecast",
            on_click=lambda: self._set_rainfall(145.0),
            font_size=12,
            radius=7,
        )
        self.btn_extreme = Button(
            pygame.Rect(288, 630, 126, 30),
            "195 mm • Severe",
            on_click=lambda: self._set_rainfall(195.0),
            font_size=12,
            radius=7,
        )
        self.custom_rainfall_rect = pygame.Rect(420, 630, 64, 30)
        self.custom_rainfall_text: str = self._format_rainfall_input(self.city_state.rainfall_mm)
        self.custom_rainfall_focused: bool = False
        self._cursor_timer: float = 0.0
        self.btn_custom_apply = Button(
            rect=pygame.Rect(488, 630, 46, 30),
            text="Set",
            on_click=self.apply_custom_rainfall,
            bg_color=COLORS.PANEL_ALT,
            hover_color=COLORS.PANEL_HOVER,
            font_size=12,
            radius=7,
        )

        # Row 2 (y=666): Heavy / Extreme / Catastrophic presets + Apply Fixes CTA
        self.btn_heavy = Button(
            pygame.Rect(24, 666, 126, 30),
            "300 mm • Heavy",
            on_click=lambda: self._set_rainfall(300.0),
            font_size=12,
            radius=7,
        )
        self.btn_extreme_rain = Button(
            pygame.Rect(156, 666, 126, 30),
            "450 mm • Extreme",
            on_click=lambda: self._set_rainfall(450.0),
            font_size=12,
            radius=7,
        )
        self.btn_catastrophic = Button(
            pygame.Rect(288, 666, 126, 30),
            "600 mm • Catastrophic",
            on_click=lambda: self._set_rainfall(600.0),
            font_size=12,
            radius=7,
        )
        self.btn_jump_prep = Button(
            rect=pygame.Rect(420, 666, 114, 30),
            text="Apply Fixes",
            on_click=lambda: self.on_navigate(SCREEN_PREPARATION),
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            font_size=12,
            radius=7,
        )
        self.preset_buttons: list[tuple[float, Button]] = [
            (100.0, self.btn_light),
            (145.0, self.btn_forecast),
            (195.0, self.btn_extreme),
            (300.0, self.btn_heavy),
            (450.0, self.btn_extreme_rain),
            (600.0, self.btn_catastrophic),
        ]
        self.buttons = [
            self.btn_light,
            self.btn_forecast,
            self.btn_extreme,
            self.btn_heavy,
            self.btn_extreme_rain,
            self.btn_catastrophic,
            self.btn_custom_apply,
            self.btn_jump_prep,
            *self.model_buttons,
        ]
        self._layout(self._win_w, self._win_h)
        self.refresh_prediction()

    def _layout(self, win_w: int, win_h: int) -> None:
        self._win_w = max(1080, int(win_w))
        self._win_h = max(700, int(win_h))
        self.nav_bar.set_width(self._win_w)

        map_w = max(540, int((self._win_w - 64) * 0.445))
        controls_h = 116
        controls_top = self._win_h - controls_h - 14
        map_h = max(484, controls_top - 122)

        self._map_w = map_w
        self._rx = 24 + map_w + 16
        self._rw = max(580, self._win_w - 24 - self._rx)

        if hasattr(self.map_view, "set_bounds"):
            self.map_view.set_bounds(24, 114, map_w, map_h)

        self.btn_mode_v2_2.rect = pygame.Rect(self._win_w - 24 - 172, 72, 172, 30)
        self.btn_mode_v2_1.rect = pygame.Rect(self.btn_mode_v2_2.rect.left - 6 - 168, 72, 168, 30)
        self.btn_mode_simulator.rect = pygame.Rect(self.btn_mode_v2_1.rect.left - 6 - 168, 72, 168, 30)
        self._banner_rect = pygame.Rect(24, 72, self.btn_mode_simulator.rect.left - 34, 30)

        r1_y = controls_top
        r2_y = controls_top + 36
        preset_w = max(126, min(154, (map_w - 134) // 3))
        gap = 6
        self.btn_light.rect = pygame.Rect(24, r1_y, preset_w, 30)
        self.btn_forecast.rect = pygame.Rect(24 + preset_w + gap, r1_y, preset_w, 30)
        self.btn_extreme.rect = pygame.Rect(24 + (preset_w + gap) * 2, r1_y, preset_w, 30)
        cx_custom = 24 + (preset_w + gap) * 3
        rem_right = 24 + map_w - cx_custom
        self.btn_custom_apply.rect = pygame.Rect(cx_custom + rem_right - 48, r1_y, 48, 30)
        self.custom_rainfall_rect = pygame.Rect(cx_custom, r1_y, rem_right - 52, 30)

        self.btn_heavy.rect = pygame.Rect(24, r2_y, preset_w, 30)
        self.btn_extreme_rain.rect = pygame.Rect(24 + preset_w + gap, r2_y, preset_w, 30)
        self.btn_catastrophic.rect = pygame.Rect(24 + (preset_w + gap) * 2, r2_y, preset_w, 30)
        self.btn_jump_prep.rect = pygame.Rect(cx_custom, r2_y, rem_right, 30)
        self._legend_rect = pygame.Rect(24, controls_top + 74, map_w, 36)

    def on_resize(self, win_w: int, win_h: int) -> None:
        self._layout(win_w, win_h)

    def get_heatmap_matrix(self) -> Optional[np.ndarray]:
        return self._safe_grid("risk_grid")

    @property
    def model_mode(self) -> str:
        """Return currently selected optional AI/simulator mode."""
        if self._get_model_mode_cb is not None:
            return self._get_model_mode_cb()
        return self._local_model_mode

    def select_model_mode(self, mode: str) -> None:
        """Switch prediction mode without modifying CityState, budget, or saved data."""
        validated = validate_model_mode(mode)
        if self._set_model_mode_cb is not None:
            self._set_model_mode_cb(validated)
        else:
            self._local_model_mode = validated
        self.refresh_prediction()
        if self.on_play_sfx is not None:
            self.on_play_sfx("click")
        pred = self.prediction if isinstance(self.prediction, dict) else {}
        if pred.get("fallback_used"):
            self.toast.show(
                f"{MODEL_MODE_LABELS[validated]} unavailable — showing Numerical Simulator.",
                kind="warning",
                duration=2.4,
            )
        else:
            self.toast.show(
                f"Active preview model: {MODEL_MODE_LABELS[validated]}",
                kind="info",
                duration=1.8,
            )

    @property
    def scenario_rainfall(self) -> float:
        """Read-only alias backed by authoritative CityState.rainfall_mm."""
        return self.city_state.rainfall_mm

    @staticmethod
    def _format_rainfall_input(value: float) -> str:
        if abs(value - round(value)) < 1e-3:
            return str(int(round(value)))
        return f"{value:.1f}"

    def set_map_renderer_mode(self, mode: str) -> None:
        show_grid = bool(getattr(self.map_view, "show_grid", True))
        map_w = max(540, int((self._win_w - 64) * 0.445))
        controls_top = self._win_h - 116 - 14
        map_h = max(484, controls_top - 122)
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

    def _set_rainfall(self, rainfall_mm: float) -> None:
        mid = getattr(self.city_state, "active_mission_id", None)
        if mid in ("practice", "mission_1", "mission_2", "mission_3"):
            self.custom_rainfall_text = self._format_rainfall_input(self.city_state.rainfall_mm)
            if self.on_play_sfx is not None:
                self.on_play_sfx("warning")
            self.toast.show(
                f"{self.city_state.active_mission_title} uses fixed {self.city_state.rainfall_mm:.0f} mm storm; use Challenge mode for custom rain.",
                kind="warning",
                duration=2.4,
            )
            return
        self.city_state.set_rainfall(rainfall_mm)
        self.custom_rainfall_text = self._format_rainfall_input(self.city_state.rainfall_mm)
        self.refresh_prediction()
        if self.on_play_sfx is not None:
            self.on_play_sfx("click")
        severity, _, _ = classify_rainfall_forecast(self.city_state.rainfall_mm)
        self.toast.show(
            f"Updated mission rainfall scenario to {self.city_state.rainfall_mm:.0f} mm ({severity}).",
            kind="info",
            duration=1.8,
        )

    def apply_custom_rainfall(self, raw_text: Optional[str] = None) -> bool:
        """Validate and apply a custom rainfall entry in [0, 600] mm."""
        text = (self.custom_rainfall_text if raw_text is None else str(raw_text)).strip()
        if not text:
            self.toast.show(
                f"Enter a rainfall value from 0 to {int(MAX_RAINFALL_MM)} mm.",
                kind="error",
                duration=2.4,
            )
            return False
        try:
            val = float(text)
        except ValueError:
            self.toast.show(
                f"Invalid rainfall '{text}': enter a number from 0 to {int(MAX_RAINFALL_MM)} mm.",
                kind="error",
                duration=2.6,
            )
            return False
        if not math.isfinite(val) or val < 0.0 or val > MAX_RAINFALL_MM:
            self.toast.show(
                f"Rainfall must be between 0 and {int(MAX_RAINFALL_MM)} mm (got {text}).",
                kind="error",
                duration=2.6,
            )
            return False
        self._set_rainfall(val)
        self.custom_rainfall_focused = False
        return True

    def ensure_fresh(self) -> None:
        """Recalculate prediction only when city state, rainfall, or model mode changed."""
        mode = self.model_mode
        if (
            self._last_revision != self.city_state.revision
            or abs(self._last_rainfall - self.city_state.rainfall_mm) > 1e-6
            or self._last_model_mode != mode
        ):
            self.refresh_prediction()

    def refresh_prediction(self) -> None:
        mode = self.model_mode
        try:
            if predict_flood_depth is not _LEGACY_PREDICT_REF:
                self.prediction = predict_flood_depth(self.city_state, self.city_state.rainfall_mm)
                self.simulator_prediction = None
                self.model_comparison = None
            else:
                comp = compare_model_with_simulator(
                    self.city_state,
                    self.city_state.rainfall_mm,
                    mode=mode,
                )
                self.model_comparison = comp
                self.simulator_prediction = comp["simulator"]
                self.prediction = comp["active"]
        except Exception:
            self.prediction = None
            self.simulator_prediction = None
            self.model_comparison = None
        self._last_revision = self.city_state.revision
        self._last_rainfall = self.city_state.rainfall_mm
        self._last_model_mode = mode
        if not self.custom_rainfall_focused:
            self.custom_rainfall_text = self._format_rainfall_input(self.city_state.rainfall_mm)

    def _safe_grid(self, key: str) -> Optional[np.ndarray]:
        if not isinstance(self.prediction, dict):
            return None
        val = self.prediction.get(key)
        if val is None:
            return None
        try:
            arr = np.asarray(val, dtype=np.float32)
            if arr.shape == (self.city_state.grid_size, self.city_state.grid_size):
                return arr
        except (TypeError, ValueError):
            return None
        return None

    def handle_event(self, event: pygame.event.Event) -> None:
        self.nav_bar.handle_event(event)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.custom_rainfall_rect.collidepoint(event.pos):
                self.custom_rainfall_focused = True
            elif not self.btn_custom_apply.rect.collidepoint(event.pos):
                self.custom_rainfall_focused = False
                self.custom_rainfall_text = self._format_rainfall_input(self.city_state.rainfall_mm)
        elif event.type == pygame.KEYDOWN and self.custom_rainfall_focused:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.apply_custom_rainfall()
                return
            if event.key == pygame.K_ESCAPE:
                self.custom_rainfall_focused = False
                self.custom_rainfall_text = self._format_rainfall_input(self.city_state.rainfall_mm)
                return
            if event.key == pygame.K_BACKSPACE:
                self.custom_rainfall_text = self.custom_rainfall_text[:-1]
                return
            ch = getattr(event, "unicode", "")
            if ch and ch.isprintable() and len(self.custom_rainfall_text) < 10:
                self.custom_rainfall_text += ch
                return

        for btn in self.buttons:
            btn.handle_event(event)
        clicked = self.map_view.handle_event(event, self.city_state)
        if clicked is not None:
            r, c = clicked
            depth_grid = self._safe_grid("depth_grid_m")
            if depth_grid is not None:
                depth = float(depth_grid[r, c])
                pred = self.prediction if isinstance(self.prediction, dict) else {}
                lbl = "Demo predicted depth" if pred.get("is_demo") else MODEL_MODE_LABELS.get(self.model_mode, "Predicted depth")
                self.toast.show(f"{lbl} at ({r}, {c}): {depth:.2f} m", kind="info", duration=1.8)
            else:
                self.toast.show(f"Selected ({r}, {c}) — AI depth output unavailable.", kind="warning", duration=1.8)

    def update(self, dt: float) -> None:
        self.nav_bar.update(dt, SCREEN_INTELLIGENCE)
        self.map_view.update(dt)
        self._cursor_timer += dt
        self.ensure_fresh()

        mouse_pos = pygame.mouse.get_pos()
        rain = self.city_state.rainfall_mm
        for target_mm, btn in self.preset_buttons:
            btn.active = abs(rain - target_mm) < 0.5
        mode = self.model_mode
        self.btn_mode_simulator.active = mode == MODEL_MODE_SIMULATOR
        self.btn_mode_v2_1.active = mode == MODEL_MODE_V2_1
        self.btn_mode_v2_2.active = mode == MODEL_MODE_V2_2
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

        pred = self.prediction if isinstance(self.prediction, dict) else {}
        is_demo = bool(pred.get("is_demo", True))
        fb_used = bool(pred.get("fallback_used", False))
        fb_reason = pred.get("fallback_reason")
        model_label = pred.get("model_name", "Output unavailable — awaiting model data")
        source_tag = str(pred.get("source", "UNAVAILABLE"))

        # Top source status bar (left of model selector pills)
        banner = self._banner_rect
        if fb_used or is_demo:
            bg_c, bd_c, fg_c = (46, 38, 18), COLORS.WARNING, COLORS.WARNING
        elif self.model_mode == MODEL_MODE_SIMULATOR:
            bg_c, bd_c, fg_c = (18, 48, 42), COLORS.ACCENT_GREEN, COLORS.ACCENT_GREEN_BRIGHT
        else:
            bg_c, bd_c, fg_c = (18, 38, 64), COLORS.ACCENT_BLUE, COLORS.ACCENT_BLUE

        pygame.draw.rect(surface, bg_c, banner, border_radius=8)
        pygame.draw.rect(surface, bd_c, banner, width=1, border_radius=8)

        severity, _, _ = classify_rainfall_forecast(self.city_state.rainfall_mm)
        rain_tag = f" • {self.city_state.rainfall_mm:.0f}mm {severity}"
        mode_short, mode_note = explain_model_mode(self.model_mode)
        if is_demo:
            banner_msg = f"SAMPLE / DEMO MODE • {model_label}{rain_tag}"
        elif fb_used and fb_reason:
            banner_msg = f"FALLBACK -> SIMULATOR • {fb_reason}{rain_tag}"
        elif self.model_mode == MODEL_MODE_SIMULATOR:
            banner_msg = f"{mode_short} ({source_tag}){rain_tag}"
        else:
            comp = self.model_comparison or {}
            mae_mm = comp.get("mae_vs_sim_mm")
            mae_note = f" • vs Official Sim MAE {mae_mm:.1f}mm" if isinstance(mae_mm, (int, float)) else ""
            banner_msg = f"{mode_short}{mae_note}{rain_tag}"

        old_clip = surface.get_clip()
        surface.set_clip(banner.inflate(-8, -4))
        b_txt = get_font(12, bold=True).render(banner_msg, True, fg_c)
        surface.blit(b_txt, (banner.x + 12, banner.y + 8))
        surface.set_clip(old_clip)

        # Heatmap over city grid
        self.map_view.draw(
            surface,
            self.city_state,
            heatmap_matrix=self._safe_grid("risk_grid"),
        )

        # Rainfall scenario controls & heatmap scale below grid
        for btn in self.buttons:
            btn.draw(surface)
        self._draw_custom_rainfall_input(surface)
        self._draw_heatmap_legend(surface)

        # Right column panels
        self._draw_district_risks(surface, pred)
        self._draw_predicted_depths(surface)
        self._draw_hotspots_and_recommendations(surface, pred)
        self._draw_commissioner_advisor(surface)

    def _draw_custom_rainfall_input(self, surface: pygame.Surface) -> None:
        is_custom = not any(abs(self.city_state.rainfall_mm - target_mm) < 0.5 for target_mm, _ in self.preset_buttons)
        box = self.custom_rainfall_rect
        bg = (22, 34, 58) if self.custom_rainfall_focused else COLORS.PANEL_ALT
        bd = COLORS.ACCENT_BLUE if (self.custom_rainfall_focused or is_custom) else COLORS.BORDER_BRIGHT
        pygame.draw.rect(surface, bg, box, border_radius=7)
        pygame.draw.rect(surface, bd, box, width=2 if self.custom_rainfall_focused else 1, border_radius=7)

        unit_surf = get_font(12).render("mm", True, COLORS.TEXT_MUTED)
        surface.blit(unit_surf, (box.right - unit_surf.get_width() - 5, box.y + 7))

        display_str = self.custom_rainfall_text or ""
        text_area = pygame.Rect(box.x + 6, box.y + 4, box.width - unit_surf.get_width() - 14, box.height - 8)
        old_clip = surface.get_clip()
        surface.set_clip(text_area)
        if display_str:
            txt_surf = get_font(12, bold=True).render(display_str, True, COLORS.TEXT_PRIMARY)
            surface.blit(txt_surf, (text_area.x, box.y + 7))
            cursor_x = text_area.x + txt_surf.get_width() + 1
        else:
            ph_surf = get_font(12).render("0-600", True, COLORS.TEXT_MUTED)
            surface.blit(ph_surf, (text_area.x, box.y + 7))
            cursor_x = text_area.x + 1
        if self.custom_rainfall_focused and int(self._cursor_timer * 2.0) % 2 == 0:
            pygame.draw.line(surface, COLORS.ACCENT_BLUE, (cursor_x, box.y + 7), (cursor_x, box.bottom - 7), 1)
        surface.set_clip(old_clip)

    def _draw_heatmap_legend(self, surface: pygame.Surface) -> None:
        bar = self._legend_rect
        draw_panel(surface, bar, radius=8)
        pred = self.prediction if isinstance(self.prediction, dict) else {}
        scale_lbl = "Risk Scale (Demo):" if pred.get("is_demo") else "Risk Scale:"
        lbl = get_font(12, bold=True).render(scale_lbl, True, COLORS.TEXT_SECONDARY)
        surface.blit(lbl, (bar.x + 12, bar.y + 10))
        items = [
            ("Low (<0.45m)", COLORS.ACCENT_GREEN),
            ("Mod (0.45–0.85m)", COLORS.WARNING),
            ("High (>0.85m)", COLORS.DANGER),
        ]
        x = bar.x + 148
        for text, col in items:
            pygame.draw.rect(surface, col, pygame.Rect(x, bar.y + 12, 12, 12), border_radius=3)
            s = get_font(12).render(text, True, COLORS.TEXT_PRIMARY)
            surface.blit(s, (x + 16, bar.y + 10))
            x += s.get_width() + 20

    def _draw_district_risks(self, surface: pygame.Surface, pred: dict[str, Any]) -> None:
        panel = pygame.Rect(self._rx, 112, self._rw, 160)
        src = str(pred.get("source", "Unavailable"))
        header_tag = "Sample AI Output" if pred.get("is_demo") else src
        draw_panel(
            surface,
            panel,
            header_title=f"District Risk Levels ({header_tag})",
            accent_color=COLORS.ACCENT_BLUE,
        )
        d_risks = pred.get("district_risks") if isinstance(pred.get("district_risks"), dict) else {}
        gap = 12
        card_w = (panel.width - 32 - gap * 2) // 3
        for idx, d in enumerate(self.city_state.districts):
            card = pygame.Rect(panel.x + 16 + idx * (card_w + gap), panel.y + 44, card_w, 102)
            accent = DISTRICT_ACCENTS.get(d.id, COLORS.ACCENT_BLUE)
            draw_panel(surface, card, bg_color=COLORS.PANEL_ALT, radius=10, accent_color=accent)

            info = d_risks.get(d.id) if isinstance(d_risks.get(d.id), dict) else None
            surface.blit(get_font(14, bold=True).render(d.name, True, accent), (card.x + 12, card.y + 10))
            if info is None:
                surface.blit(get_font(12).render("Unavailable", True, COLORS.TEXT_MUTED), (card.x + 12, card.y + 44))
                continue

            level = str(info.get("level", "LOW"))
            risk_score = float(info.get("risk_score", 0.0))
            mean_d = float(info.get("mean_depth_m", 0.0))
            max_d = float(info.get("max_depth_m", 0.0))

            bg_c, fg_c = RISK_BADGE_COLORS.get(level, ((30, 40, 60), COLORS.TEXT_PRIMARY))
            draw_badge(surface, (card.x + 12, card.y + 34), level, bg_c, fg_c, font_size=12, padding_x=8, padding_y=2)

            draw_progress_bar(
                surface,
                pygame.Rect(card.x + 12, card.y + 64, card.width - 24, 7),
                risk_score,
                fill_color=fg_c,
            )
            depth_txt = get_font(12).render(
                f"Mean {mean_d:.2f}m • Peak {max_d:.2f}m",
                True,
                COLORS.TEXT_SECONDARY,
            )
            surface.blit(depth_txt, (card.x + 12, card.y + 77))

    def _draw_predicted_depths(self, surface: pygame.Surface) -> None:
        panel = pygame.Rect(self._rx, 280, self._rw, 102)
        title, desc = explain_model_mode(self.model_mode)
        summary_hdr = "Predicted Depth (Official Physics)" if self.model_mode == MODEL_MODE_SIMULATOR else "Predicted Depth (Advisory AI Forecast)"
        draw_panel(
            surface,
            panel,
            header_title=summary_hdr,
            accent_color=COLORS.ACCENT_GREEN if self.model_mode == MODEL_MODE_SIMULATOR else COLORS.ACCENT_BLUE,
        )
        surface.blit(get_font(12).render(desc, True, COLORS.TEXT_MUTED), (panel.x + 18, panel.y + 82))
        comp = self.model_comparison
        if isinstance(comp, dict) and self.model_mode != MODEL_MODE_SIMULATOR and isinstance(self.prediction, dict):
            sim_cnt = int(comp.get("sim_flooded_tiles", 0))
            ai_cnt = int(comp.get("active_flooded_tiles", 0))
            mae_mm = float(comp.get("mae_vs_sim_mm", 0.0))
            ref_txt = f"Sim Ref: {sim_cnt} flooded (AI {ai_cnt}) • MAE {mae_mm:.1f}mm"
            ref_surf = get_font(12, bold=True).render(ref_txt, True, COLORS.ACCENT_BLUE)
            surface.blit(ref_surf, (panel.right - ref_surf.get_width() - 16, panel.y + 10))
        depth_grid = self._safe_grid("depth_grid_m")
        if depth_grid is None:
            surface.blit(
                get_font(13).render("Predicted depth grid unavailable.", True, COLORS.TEXT_MUTED),
                (panel.x + 18, panel.y + 52),
            )
            return

        max_d = float(depth_grid.max())
        mean_d = float(depth_grid.mean())
        flooded_cnt = int((depth_grid >= 0.45).sum())

        sel = self.city_state.selected_tile
        sel_depth = float(depth_grid[sel[0], sel[1]]) if sel else 0.0
        sel_label = f"({sel[0]},{sel[1]}): {sel_depth:.2f} m" if sel else "Select tile"

        stats = [
            ("Peak Depth", f"{max_d:.2f} m", COLORS.DANGER if max_d > 1.0 else COLORS.WARNING),
            ("City Average", f"{mean_d:.2f} m", COLORS.ACCENT_BLUE),
            ("Tiles >= 0.45m", f"{flooded_cnt} / 225", COLORS.WARNING),
            ("Selected Tile", sel_label, COLORS.ACCENT_GREEN_BRIGHT),
        ]
        col_step = (panel.width - 36) // 4
        x = panel.x + 18
        for title, val, col in stats:
            surface.blit(get_font(12).render(title, True, COLORS.TEXT_SECONDARY), (x, panel.y + 40))
            surface.blit(get_font(16, bold=True).render(val, True, col), (x, panel.y + 58))
            x += col_step

    def _draw_hotspots_and_recommendations(self, surface: pygame.Surface, pred: dict[str, Any]) -> None:
        half_w = (self._rw - 12) // 2
        vuln_panel = pygame.Rect(self._rx, 390, half_w, 184)
        draw_panel(
            surface,
            vuln_panel,
            header_title="Vulnerable Hotspots",
            accent_color=COLORS.DANGER,
        )
        hotspots = pred.get("vulnerable_locations") if isinstance(pred.get("vulnerable_locations"), list) else []
        y = vuln_panel.y + 44
        if not hotspots:
            surface.blit(
                get_font(12).render("No severe hotspots reported.", True, COLORS.TEXT_SECONDARY),
                (vuln_panel.x + 14, y + 8),
            )
        else:
            for item in hotspots[:2]:
                row_rect = pygame.Rect(vuln_panel.x + 12, y, vuln_panel.width - 24, 58)
                pygame.draw.rect(surface, COLORS.PANEL_ALT, row_rect, border_radius=8)
                pygame.draw.rect(surface, COLORS.BORDER, row_rect, width=1, border_radius=8)
                t1 = f"({item.get('row', '?')}, {item.get('col', '?')}) {item.get('district_id', '')} • {str(item.get('tile_type', '')).title()}"
                t2 = f"Est. depth {float(item.get('predicted_depth_m', 0.0)):.2f}m • Risk: {int(item.get('population_at_risk', 0))} ppl"
                surface.blit(get_font(12, bold=True).render(t1, True, COLORS.TEXT_PRIMARY), (row_rect.x + 10, row_rect.y + 8))
                surface.blit(get_font(12).render(t2, True, COLORS.WARNING), (row_rect.x + 10, row_rect.y + 30))
                y += 66

        rec_panel = pygame.Rect(vuln_panel.right + 12, 390, self._rw - half_w - 12, 184)
        is_demo = bool(pred.get("is_demo", True))
        rec_title = "AI Model Recommendations (Demo)" if is_demo else "AI Model Recommendations"
        draw_panel(
            surface,
            rec_panel,
            header_title=rec_title,
            accent_color=COLORS.ACCENT_BLUE,
        )
        recs = pred.get("recommendations") if isinstance(pred.get("recommendations"), list) else []
        y = rec_panel.y + 44
        if not recs:
            surface.blit(
                get_font(12).render("No model recommendations available.", True, COLORS.TEXT_MUTED),
                (rec_panel.x + 14, y + 8),
            )
        else:
            for idx, rec in enumerate(recs[:2], start=1):
                box = pygame.Rect(rec_panel.x + 12, y, rec_panel.width - 24, 58)
                pygame.draw.rect(surface, COLORS.PANEL_ALT, box, border_radius=8)
                pygame.draw.rect(surface, COLORS.BORDER, box, width=1, border_radius=8)
                draw_text_wrapped(
                    surface,
                    f"{idx}. {rec}",
                    get_font(12),
                    COLORS.TEXT_PRIMARY,
                    pygame.Rect(box.x + 10, box.y + 6, box.width - 20, box.height - 10),
                    line_spacing=2,
                )
                y += 66

    def _draw_commissioner_advisor(self, surface: pygame.Surface) -> None:
        panel = pygame.Rect(self._rx, 582, self._rw, max(164, self._win_h - 596))
        draw_panel(
            surface,
            panel,
            header_title="Commissioner Advisor • Simulator vs Heuristic Analysis",
            accent_color=COLORS.ACCENT_GREEN,
        )
        draw_badge(
            surface,
            (panel.right - 166, panel.y + 8),
            "SIMULATOR + HEURISTIC",
            (18, 56, 44),
            COLORS.ACCENT_GREEN_BRIGHT,
            font_size=12,
            padding_x=8,
            padding_y=2,
        )

        from game.protection_planner import build_structured_advisor_report

        report = build_structured_advisor_report(
            self.city_state,
            self.prediction,
            model_mode=self.model_mode,
        )
        entries = report["entries"]
        y = panel.y + 42
        max_rows = 4 if panel.height >= 210 else 3
        for item in entries[:max_rows]:
            cat = item["category"]
            if cat == "SIMULATOR":
                tag_bg, tag_fg, tag_txt = (18, 56, 44), COLORS.ACCENT_GREEN_BRIGHT, "SIM"
            elif cat == "CNN":
                tag_bg, tag_fg, tag_txt = (58, 42, 18), COLORS.WARNING, "CNN"
            else:
                tag_bg, tag_fg, tag_txt = (20, 44, 76), COLORS.ACCENT_BLUE, "TIP"
            badge_r = draw_badge(surface, (panel.x + 14, y + 1), tag_txt, tag_bg, tag_fg, font_size=12, padding_x=6, padding_y=1)
            end_y = draw_text_wrapped(
                surface,
                item["text"],
                get_font(12),
                COLORS.TEXT_PRIMARY,
                pygame.Rect(badge_r.right + 10, y, panel.right - badge_r.right - 26, 38),
                line_spacing=2,
            )
            y = max(y + 34, end_y + 5)
            if y > panel.bottom - 20:
                break
