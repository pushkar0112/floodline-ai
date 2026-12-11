"""Screen 5: What-If Comparison (Original City vs City After Interventions)."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pygame

from ai.inference import predict_flood_depth
from ai.predictor_router import (
    MODEL_MODE_LABELS,
    MODEL_MODE_SIMULATOR,
    get_configured_model_mode,
    predict_with_model_mode,
)

_LEGACY_PREDICT_REF = predict_flood_depth
from game.city_map import DISTRICT_ACCENTS
from game.game_state import CityState, TileState
from game.guidance import explain_what_if_outcomes
from game.map_renderer import create_map_view
from game.settings import (
    COLORS,
    SCREEN_PREPARATION,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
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
    draw_text_wrapped,
)

HIGH_RISK_THRESHOLD = 0.60
FLOOD_THRESHOLD_M = 0.45


def _extract_valid_grid(pred: Optional[dict[str, Any]], key: str, grid_size: int) -> Optional[np.ndarray]:
    """Safely extract a 2D numpy array from AI prediction output."""
    if not isinstance(pred, dict):
        return None
    arr = pred.get(key)
    if arr is None:
        return None
    try:
        np_arr = np.asarray(arr, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if np_arr.shape != (grid_size, grid_size):
        return None
    return np_arr


def _count_land_high_risk_tiles(
    grid: list[list[dict[str, Any]]],
    risk_grid: np.ndarray,
) -> int:
    count = 0
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            if grid[r][c].get("tile_type") == "water":
                continue
            if float(risk_grid[r, c]) >= HIGH_RISK_THRESHOLD:
                count += 1
    return count


def _estimate_households_affected(
    grid: list[list[dict[str, Any]]],
    depth_grid: np.ndarray,
) -> int:
    affected = 0
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            t = grid[r][c]
            if t.get("tile_type") == "residential" and not t.get("residents_relocated"):
                if float(depth_grid[r, c]) >= FLOOD_THRESHOLD_M:
                    affected += int(t.get("households", 0))
    return affected


def _mean_land_depth(grid: list[list[dict[str, Any]]], depth_grid: np.ndarray) -> float:
    vals = [
        float(depth_grid[r, c])
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("tile_type") != "water"
    ]
    return float(sum(vals) / max(1, len(vals)))


def _max_land_depth(grid: list[list[dict[str, Any]]], depth_grid: np.ndarray) -> float:
    vals = [
        float(depth_grid[r, c])
        for r in range(len(grid))
        for c in range(len(grid[r]))
        if grid[r][c].get("tile_type") != "water"
    ]
    return float(max(vals)) if vals else 0.0


def compute_what_if_comparison(
    city_state: CityState,
    baseline_pred: Optional[dict[str, Any]],
    current_pred: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Compute before-and-after metrics from actual prediction outputs.

    Handles missing or partial AI outputs gracefully and never invents
    positive improvement when metrics did not measurably improve.
    """
    n = city_state.grid_size
    baseline_grid = city_state.to_baseline_city_state_dict()["grid"]
    prepared_grid = [[t.to_dict() for t in row] for row in city_state.grid]

    intervention_summary = city_state.get_intervention_summary()
    budget_spent = intervention_summary["budget_spent_lakhs"]
    interventions_done = intervention_summary["total"]

    b_depth = _extract_valid_grid(baseline_pred, "depth_grid_m", n)
    c_depth = _extract_valid_grid(current_pred, "depth_grid_m", n)
    b_risk = _extract_valid_grid(baseline_pred, "risk_grid", n)
    c_risk = _extract_valid_grid(current_pred, "risk_grid", n)

    if b_depth is None or c_depth is None or b_risk is None or c_risk is None:
        return {
            "available": False,
            "is_demo": True,
            "source": (current_pred or {}).get("source", "UNAVAILABLE") if isinstance(current_pred, dict) else "UNAVAILABLE",
            "fallback_reason": (current_pred or {}).get("fallback_reason") if isinstance(current_pred, dict) else None,
            "baseline_mean_depth_m": 0.0,
            "prepared_mean_depth_m": 0.0,
            "mean_depth_delta_m": 0.0,
            "baseline_peak_depth_m": 0.0,
            "prepared_peak_depth_m": 0.0,
            "peak_depth_delta_m": 0.0,
            "baseline_high_risk_tiles": 0,
            "prepared_high_risk_tiles": 0,
            "high_risk_delta": 0,
            "baseline_households_affected": 0,
            "prepared_households_affected": 0,
            "households_delta": 0,
            "budget_spent_lakhs": budget_spent,
            "interventions_performed": interventions_done,
            "intervention_summary": intervention_summary,
            "district_deltas": {},
            "has_measurable_improvement": False,
            "status_message": "AI prediction data unavailable",
        }

    b_mean = round(_mean_land_depth(baseline_grid, b_depth), 4)
    c_mean = round(_mean_land_depth(prepared_grid, c_depth), 4)
    mean_delta = round(b_mean - c_mean, 4)

    b_peak = round(_max_land_depth(baseline_grid, b_depth), 3)
    c_peak = round(_max_land_depth(prepared_grid, c_depth), 3)
    peak_delta = round(b_peak - c_peak, 3)

    b_high = _count_land_high_risk_tiles(baseline_grid, b_risk)
    c_high = _count_land_high_risk_tiles(prepared_grid, c_risk)
    high_delta = b_high - c_high

    b_hh = _estimate_households_affected(baseline_grid, b_depth)
    c_hh = _estimate_households_affected(prepared_grid, c_depth)
    hh_delta = b_hh - c_hh

    b_dist = (baseline_pred or {}).get("district_risks", {}) if isinstance(baseline_pred, dict) else {}
    c_dist = (current_pred or {}).get("district_risks", {}) if isinstance(current_pred, dict) else {}

    district_deltas: dict[str, dict[str, float]] = {}
    max_dist_improvement = 0.0
    for d in city_state.districts:
        br = float((b_dist.get(d.id) or {}).get("risk_score", 0.0))
        cr = float((c_dist.get(d.id) or {}).get("risk_score", 0.0))
        delta_pct = round((br - cr) * 100.0, 1)
        max_dist_improvement = max(max_dist_improvement, br - cr)
        district_deltas[d.id] = {
            "before_risk": br,
            "after_risk": cr,
            "delta_pct": delta_pct,
        }

    has_improvement = (
        mean_delta > 0.001
        or peak_delta > 0.005
        or high_delta > 0
        or hh_delta > 0
        or max_dist_improvement > 0.001
    )

    if not has_improvement:
        status_message = "No measurable improvement yet"
    else:
        parts: list[str] = []
        if mean_delta > 0.001:
            parts.append(f"Mean depth -{mean_delta:.2f}m")
        if high_delta > 0:
            parts.append(f"High-risk tiles -{high_delta}")
        if hh_delta > 0:
            parts.append(f"Households protected +{hh_delta}")
        status_message = " • ".join(parts) if parts else "Measurable flood risk reduction"

    return {
        "available": True,
        "is_demo": bool(current_pred.get("is_demo", True)) if isinstance(current_pred, dict) else True,
        "source": current_pred.get("source", "DEMO_PLACEHOLDER") if isinstance(current_pred, dict) else "DEMO_PLACEHOLDER",
        "fallback_reason": current_pred.get("fallback_reason") if isinstance(current_pred, dict) else None,
        "baseline_mean_depth_m": b_mean,
        "prepared_mean_depth_m": c_mean,
        "mean_depth_delta_m": mean_delta,
        "baseline_peak_depth_m": b_peak,
        "prepared_peak_depth_m": c_peak,
        "peak_depth_delta_m": peak_delta,
        "baseline_high_risk_tiles": b_high,
        "prepared_high_risk_tiles": c_high,
        "high_risk_delta": high_delta,
        "baseline_households_affected": b_hh,
        "prepared_households_affected": c_hh,
        "households_delta": hh_delta,
        "budget_spent_lakhs": budget_spent,
        "interventions_performed": interventions_done,
        "intervention_summary": intervention_summary,
        "district_deltas": district_deltas,
        "has_measurable_improvement": has_improvement,
        "status_message": status_message,
    }


class WhatIfComparisonScreen:
    """Compares baseline city conditions against post-intervention state using modular AI."""

    HISTORY_VISIBLE_ROWS = 4

    def __init__(
        self,
        city_state: CityState,
        toast: ToastManager,
        on_navigate: Callable[[str], None],
        on_save: Optional[Callable[[], None]] = None,
        get_model_mode: Optional[Callable[[], str]] = None,
        map_renderer_mode: Optional[str] = None,
        on_expand_map: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.toast = toast
        self.on_navigate = on_navigate
        self.on_expand_map = on_expand_map
        self._win_w = WINDOW_WIDTH
        self._win_h = 760
        self.nav_bar = TopNavBar(on_navigate=on_navigate, on_save=on_save)

        self._local_model_mode = get_configured_model_mode()
        self._get_model_mode_cb = get_model_mode

        self.before_map = create_map_view(
            origin_x=40,
            origin_y=152,
            tile_size=17,
            width=284,
            height=252,
            mode=map_renderer_mode,
            show_grid=False,
            on_expand=lambda: self._expand_variant("original"),
        )
        self.after_map = create_map_view(
            origin_x=348,
            origin_y=152,
            tile_size=17,
            width=284,
            height=252,
            mode=map_renderer_mode,
            show_grid=False,
            on_expand=lambda: self._expand_variant("prepared"),
        )
        self._baseline_display_cache_id: Optional[int] = None
        self._baseline_display_city: Optional[CityState] = None

        self.baseline_pred: Optional[dict[str, Any]] = None
        self.current_pred: Optional[dict[str, Any]] = None
        self.comparison: dict[str, Any] = {}
        self.sim_baseline_pred: Optional[dict[str, Any]] = None
        self.sim_current_pred: Optional[dict[str, Any]] = None
        self.sim_comparison: Optional[dict[str, Any]] = None
        self.history_scroll = 0
        self._last_revision = -1
        self._last_rainfall = -1.0
        self._last_model_mode = ""
        self._baseline_cache_key: Optional[tuple[int, float, str]] = None

        self.history_panel_rect = pygame.Rect(662, 444, 594, 228)
        self.btn_hist_up = Button(
            rect=pygame.Rect(1148, 452, 46, 24),
            text="Prev",
            on_click=self._scroll_up,
            font_size=11,
            radius=6,
        )
        self.btn_hist_down = Button(
            rect=pygame.Rect(1200, 452, 46, 24),
            text="Next",
            on_click=self._scroll_down,
            font_size=11,
            radius=6,
        )

        self.btn_back_prep = Button(
            rect=pygame.Rect(662, 684, 288, 50),
            text="Back to City Preparation",
            on_click=lambda: self.on_navigate(SCREEN_PREPARATION),
            font_size=14,
        )
        self.btn_launch_storm = Button(
            rect=pygame.Rect(964, 684, 292, 50),
            text="Proceed to Storm Simulation",
            on_click=lambda: self.on_navigate(SCREEN_STORM),
            bg_color=(18, 86, 66),
            hover_color=(24, 114, 88),
            border_color=COLORS.ACCENT_GREEN,
            font_size=14,
        )
        self._layout(self._win_w, self._win_h)
        self.refresh_comparison()

    def _expand_variant(self, variant: str) -> None:
        if self.on_expand_map is not None:
            self.on_expand_map(variant)

    def _layout(self, win_w: int, win_h: int) -> None:
        self._win_w = max(1080, int(win_w))
        self._win_h = max(700, int(win_h))
        self.nav_bar.set_width(self._win_w)

        left_w = max(624, int((self._win_w - 64) * 0.50))
        rx = 24 + left_w + 16
        rw = max(480, self._win_w - 24 - rx)
        top_h = max(326, int((self._win_h - 140) * 0.52))
        bot_y = 108 + top_h + 12
        bot_h = max(220, self._win_h - bot_y - 16)

        self._maps_panel_rect = pygame.Rect(24, 108, left_w, top_h)
        self._dist_panel_rect = pygame.Rect(24, bot_y, left_w, bot_h)
        self._metrics_panel_rect = pygame.Rect(rx, 108, rw, top_h)
        self.history_panel_rect = pygame.Rect(rx, bot_y, rw, max(164, bot_h - 62))

        mw = (left_w - 48) // 2
        mh = top_h - 76
        self.before_map.set_bounds(40, 152, mw, mh)
        self.after_map.set_bounds(40 + mw + 16, 152, mw, mh)
        if hasattr(self.before_map, "set_controls_visible"):
            self.before_map.set_controls_visible(living=False)
        if hasattr(self.after_map, "set_controls_visible"):
            self.after_map.set_controls_visible(living=False)

        self.btn_hist_up.rect = pygame.Rect(self.history_panel_rect.right - 108, self.history_panel_rect.y + 8, 48, 24)
        self.btn_hist_down.rect = pygame.Rect(self.history_panel_rect.right - 56, self.history_panel_rect.y + 8, 48, 24)
        btn_y = self._win_h - 66
        bw = (rw - 14) // 2
        self.btn_back_prep.rect = pygame.Rect(rx, btn_y, bw, 50)
        self.btn_launch_storm.rect = pygame.Rect(rx + bw + 14, btn_y, rw - bw - 14, 50)

    def on_resize(self, win_w: int, win_h: int) -> None:
        self._layout(win_w, win_h)

    def get_baseline_city_state(self) -> CityState:
        return self._get_baseline_display_city()

    def get_before_heatmap(self) -> Optional[np.ndarray]:
        return self.baseline_pred.get("risk_grid") if isinstance(self.baseline_pred, dict) else None

    def get_after_heatmap(self) -> Optional[np.ndarray]:
        return self.current_pred.get("risk_grid") if isinstance(self.current_pred, dict) else None

    def set_map_renderer_mode(self, mode: str) -> None:
        left_w = max(624, int((self._win_w - 64) * 0.50))
        mw = (left_w - 48) // 2
        mh = self._maps_panel_rect.height - 76
        self.before_map = create_map_view(
            origin_x=40,
            origin_y=152,
            tile_size=17,
            width=mw,
            height=mh,
            mode=mode,
            show_grid=False,
            on_expand=lambda: self._expand_variant("original"),
        )
        self.after_map = create_map_view(
            origin_x=40 + mw + 16,
            origin_y=152,
            tile_size=17,
            width=mw,
            height=mh,
            mode=mode,
            show_grid=False,
            on_expand=lambda: self._expand_variant("prepared"),
        )

    def _scroll_up(self) -> None:
        self.history_scroll = max(0, self.history_scroll - 1)

    def _scroll_down(self) -> None:
        max_scroll = max(0, len(self.city_state.intervention_history) - self.HISTORY_VISIBLE_ROWS)
        self.history_scroll = min(max_scroll, self.history_scroll + 1)

    @property
    def model_mode(self) -> str:
        """Return currently selected optional AI/simulator mode."""
        if self._get_model_mode_cb is not None:
            return self._get_model_mode_cb()
        return self._local_model_mode

    def ensure_fresh(self) -> None:
        """Recalculate predictions immediately if city state, rainfall, or model mode changed."""
        mode = self.model_mode
        if (
            self._last_revision != self.city_state.revision
            or abs(self._last_rainfall - self.city_state.rainfall_mm) > 1e-6
            or self._last_model_mode != mode
        ):
            self.refresh_comparison()

    def refresh_comparison(self, force_baseline: bool = False) -> None:
        mode = self.model_mode
        legacy_patched = predict_flood_depth is not _LEGACY_PREDICT_REF
        eff_key_mode = "legacy_patched" if legacy_patched else mode
        baseline_key = (id(self.city_state.baseline_grid_snapshot), self.city_state.rainfall_mm, eff_key_mode)

        if force_baseline or self.baseline_pred is None or self._baseline_cache_key != baseline_key:
            baseline_dict = self.city_state.to_baseline_city_state_dict()
            try:
                if legacy_patched:
                    self.baseline_pred = predict_flood_depth(baseline_dict, self.city_state.rainfall_mm)
                else:
                    self.baseline_pred = predict_with_model_mode(
                        baseline_dict,
                        self.city_state.rainfall_mm,
                        mode=mode,
                    )
            except Exception:
                self.baseline_pred = None
            self._baseline_cache_key = baseline_key

        try:
            if legacy_patched:
                self.current_pred = predict_flood_depth(self.city_state, self.city_state.rainfall_mm)
            else:
                self.current_pred = predict_with_model_mode(
                    self.city_state,
                    self.city_state.rainfall_mm,
                    mode=mode,
                )
        except Exception:
            self.current_pred = None

        self.comparison = compute_what_if_comparison(
            self.city_state,
            self.baseline_pred,
            self.current_pred,
        )

        # Keep authoritative Numerical Simulator comparison alongside selected CNN mode
        if not legacy_patched and mode != MODEL_MODE_SIMULATOR:
            try:
                baseline_dict = self.city_state.to_baseline_city_state_dict()
                self.sim_baseline_pred = predict_with_model_mode(
                    baseline_dict,
                    self.city_state.rainfall_mm,
                    mode=MODEL_MODE_SIMULATOR,
                )
                self.sim_current_pred = predict_with_model_mode(
                    self.city_state,
                    self.city_state.rainfall_mm,
                    mode=MODEL_MODE_SIMULATOR,
                )
                self.sim_comparison = compute_what_if_comparison(
                    self.city_state,
                    self.sim_baseline_pred,
                    self.sim_current_pred,
                )
            except Exception:
                self.sim_baseline_pred = None
                self.sim_current_pred = None
                self.sim_comparison = None
        else:
            self.sim_baseline_pred = None
            self.sim_current_pred = None
            self.sim_comparison = None

        self._last_revision = self.city_state.revision
        self._last_rainfall = self.city_state.rainfall_mm
        self._last_model_mode = mode

        max_scroll = max(0, len(self.city_state.intervention_history) - self.HISTORY_VISIBLE_ROWS)
        self.history_scroll = min(self.history_scroll, max_scroll)

    def handle_event(self, event: pygame.event.Event) -> None:
        self.nav_bar.handle_event(event)
        self.btn_back_prep.handle_event(event)
        self.btn_launch_storm.handle_event(event)
        self.btn_hist_up.handle_event(event)
        self.btn_hist_down.handle_event(event)

        if event.type == pygame.MOUSEWHEEL and self.history_panel_rect.collidepoint(pygame.mouse.get_pos()):
            if event.y > 0:
                self._scroll_up()
            elif event.y < 0:
                self._scroll_down()
            return

        # Route viewport/keyboard zoom & pan independently between before_map and after_map
        cursor = getattr(event, "pos", None) or pygame.mouse.get_pos()
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.MOUSEWHEEL):
            if self.before_map.bounds.collidepoint(cursor) or getattr(self.before_map, "_dragging", False):
                self.before_map.handle_event(event, self._get_baseline_display_city())
            if self.after_map.bounds.collidepoint(cursor) or getattr(self.after_map, "_dragging", False):
                prev_sel = self.city_state.selected_tile
                self.after_map.handle_event(event, self.city_state)
                self.city_state.selected_tile = prev_sel
        elif event.type == pygame.KEYDOWN:
            if self.before_map.bounds.collidepoint(cursor):
                self.before_map.handle_event(event, self._get_baseline_display_city())
            elif self.after_map.bounds.collidepoint(cursor):
                prev_sel = self.city_state.selected_tile
                self.after_map.handle_event(event, self.city_state)
                self.city_state.selected_tile = prev_sel

    def _get_baseline_display_city(self) -> CityState:
        """Build a read-only CityState visual mirror of baseline_grid_snapshot for What-If."""
        snap = self.city_state.baseline_grid_snapshot
        if not snap:
            return self.city_state
        snap_id = id(snap)
        if self._baseline_display_cache_id == snap_id and self._baseline_display_city is not None:
            return self._baseline_display_city
        base_cs = CityState.__new__(CityState)
        base_cs.city_name = self.city_state.city_name
        base_cs.grid_size = self.city_state.grid_size
        base_cs.districts = self.city_state.districts
        base_cs.rainfall_mm = self.city_state.rainfall_mm
        base_cs.budget_lakhs = self.city_state.initial_budget_lakhs
        base_cs.initial_budget_lakhs = self.city_state.initial_budget_lakhs
        base_cs.countdown_seconds = self.city_state.countdown_seconds
        base_cs.active_mission_title = f"{self.city_state.active_mission_title} (Baseline)"
        base_cs.selected_tile = None
        base_cs.grid = [[TileState.from_dict(cell) for cell in row] for row in snap]
        self._baseline_display_cache_id = snap_id
        self._baseline_display_city = base_cs
        return base_cs

    def update(self, dt: float) -> None:
        self.nav_bar.update(dt, SCREEN_WHAT_IF)
        self.before_map.update(dt)
        self.after_map.update(dt)
        self.ensure_fresh()

        total_hist = len(self.city_state.intervention_history)
        max_scroll = max(0, total_hist - self.HISTORY_VISIBLE_ROWS)
        self.btn_hist_up.enabled = self.history_scroll > 0
        self.btn_hist_down.enabled = self.history_scroll < max_scroll

        mouse_pos = pygame.mouse.get_pos()
        self.btn_hist_up.update(dt, mouse_pos)
        self.btn_hist_down.update(dt, mouse_pos)
        self.btn_back_prep.update(dt, mouse_pos)
        self.btn_launch_storm.update(dt, mouse_pos)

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

        comp = self.comparison

        # Modularity & live improvement status banner
        mode_lbl = MODEL_MODE_LABELS.get(self.model_mode, "Active Engine")
        fb_active = isinstance(self.current_pred, dict) and bool(self.current_pred.get("fallback_used"))
        if not comp.get("available", False):
            mode_tag = "UNAVAILABLE"
        elif comp.get("is_demo", False):
            mode_tag = f"DEMO MODE ({comp.get('source', 'DEMO_PLACEHOLDER')})"
        elif fb_active:
            mode_tag = f"FALLBACK SIMULATOR ({comp.get('source', 'NUMERICAL_SIMULATOR_V1')})"
        else:
            mode_tag = f"{mode_lbl} ({comp.get('source', 'UNAVAILABLE')})"
        banner = pygame.Rect(24, 70, self._win_w - 48, 30)
        b_bg = (46, 38, 18) if (fb_active or comp.get("is_demo", False) or not comp.get("available", False)) else (20, 42, 68)
        b_col = COLORS.WARNING if (fb_active or comp.get("is_demo", False) or not comp.get("available", False)) else COLORS.ACCENT_BLUE
        pygame.draw.rect(surface, b_bg, banner, border_radius=8)
        pygame.draw.rect(surface, b_col, banner, width=1, border_radius=8)
        b_msg = f"WHAT-IF ({self.city_state.rainfall_mm:.0f} mm)  •  {mode_tag}"
        surface.blit(get_font(12, bold=True).render(b_msg, True, b_col), (banner.x + 14, banner.y + 7))

        status_col = COLORS.ACCENT_GREEN_BRIGHT if comp["has_measurable_improvement"] else COLORS.WARNING
        status_surf = get_font(12, bold=True).render(comp["status_message"], True, status_col)
        surface.blit(status_surf, (banner.right - status_surf.get_width() - 14, banner.y + 7))

        # Left Top: Side-by-side Risk Maps
        maps_panel = self._maps_panel_rect
        draw_panel(
            surface,
            maps_panel,
            header_title="Flood Risk Map: Original vs Prepared",
            accent_color=COLORS.ACCENT_BLUE,
        )

        baseline_city = self._get_baseline_display_city()
        if comp["available"]:
            self.before_map.draw(
                surface,
                baseline_city,
                heatmap_matrix=self.baseline_pred.get("risk_grid") if self.baseline_pred else None,
                show_selection=False,
            )
            self.after_map.draw(
                surface,
                self.city_state,
                heatmap_matrix=self.current_pred.get("risk_grid") if self.current_pred else None,
                show_selection=False,
            )
        else:
            self.before_map.draw(surface, baseline_city, show_selection=False)
            self.after_map.draw(surface, self.city_state, show_selection=False)
            draw_badge(
                surface,
                (self.before_map.bounds.right - 90, self.before_map.bounds.centery),
                "AI risk prediction data unavailable",
                (70, 30, 34),
                COLORS.DANGER,
                font_size=12,
            )

        surface.blit(
            get_font(12, bold=True).render("ORIGINAL CITY (Baseline)", True, COLORS.WARNING),
            (self.before_map.bounds.x, self.before_map.bounds.bottom + 4),
        )
        surface.blit(
            get_font(12, bold=True).render("PREPARED CITY (Current)", True, COLORS.ACCENT_GREEN_BRIGHT),
            (self.after_map.bounds.x, self.after_map.bounds.bottom + 4),
        )

        # Left Bottom: District Risk Reduction + Intervention Summary Strip
        self._draw_district_panel(surface, comp)

        # Right Top: Before vs After Metrics Comparison
        self._draw_metrics_panel(surface, comp)

        # Right Middle: Intervention History Panel
        self._draw_history_panel(surface, comp)

        self.btn_back_prep.draw(surface)
        self.btn_launch_storm.draw(surface)

    def _draw_district_panel(self, surface: pygame.Surface, comp: dict[str, Any]) -> None:
        dist_panel = self._dist_panel_rect
        draw_panel(
            surface,
            dist_panel,
            header_title="District Risk Change & Intervention Totals",
            accent_color=COLORS.ACCENT_GREEN,
        )

        d_deltas = comp.get("district_deltas", {})
        bar_w = (dist_panel.width - 48) // 2
        y = dist_panel.y + 44
        for d in self.city_state.districts:
            accent = DISTRICT_ACCENTS.get(d.id, COLORS.ACCENT_BLUE)
            dd = d_deltas.get(d.id, {"before_risk": 0.0, "after_risk": 0.0, "delta_pct": 0.0})
            before_r = dd["before_risk"]
            after_r = dd["after_risk"]
            delta_pct = dd["delta_pct"]

            surface.blit(get_font(14, bold=True).render(d.name, True, accent), (dist_panel.x + 16, y))
            if not comp["available"]:
                delta_lbl = "Unavailable"
                delta_col = COLORS.TEXT_MUTED
            elif delta_pct > 0.05:
                delta_lbl = f"-{delta_pct:.1f}% risk"
                delta_col = COLORS.ACCENT_GREEN_BRIGHT
            else:
                delta_lbl = "No measurable improvement yet"
                delta_col = COLORS.TEXT_MUTED
            lbl_surf = get_font(12, bold=True).render(delta_lbl, True, delta_col)
            surface.blit(lbl_surf, (dist_panel.right - lbl_surf.get_width() - 16, y + 1))

            draw_progress_bar(
                surface,
                pygame.Rect(dist_panel.x + 16, y + 22, bar_w, 8),
                before_r,
                fill_color=COLORS.WARNING,
            )
            draw_progress_bar(
                surface,
                pygame.Rect(dist_panel.x + 16 + bar_w + 16, y + 22, bar_w, 8),
                after_r,
                fill_color=COLORS.ACCENT_GREEN_BRIGHT,
            )
            surface.blit(
                get_font(12).render(
                    f"Original: {int(round(before_r * 100))}%   •   Prepared: {int(round(after_r * 100))}%",
                    True,
                    COLORS.TEXT_SECONDARY,
                ),
                (dist_panel.x + 16, y + 34),
            )
            y += 62

        # Summary pills at bottom of left panel
        summary = comp["intervention_summary"]
        counts = [
            ("Drains Cleaned", summary["clean_drains"], COLORS.ACCENT_BLUE),
            ("Ponds Built", summary["build_retention_pond"], COLORS.ACCENT_GREEN_BRIGHT),
            ("Roads Raised", summary["raise_road"], COLORS.ACCENT_BLUE),
            ("Relocated", summary["relocate_residents"], COLORS.ACCENT_GREEN),
        ]
        pill_w = (dist_panel.width - 62) // 4
        py = dist_panel.bottom - 58
        for idx, (lbl, cnt, col) in enumerate(counts):
            px = dist_panel.x + 16 + idx * (pill_w + 10)
            box = pygame.Rect(px, py, pill_w, 46)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, box, border_radius=8)
            pygame.draw.rect(surface, COLORS.BORDER, box, width=1, border_radius=8)
            surface.blit(get_font(12).render(lbl, True, COLORS.TEXT_SECONDARY), (box.x + 10, box.y + 5))
            surface.blit(get_font(16, bold=True).render(str(cnt), True, col), (box.x + 10, box.y + 22))

    def _draw_metrics_panel(self, surface: pygame.Surface, comp: dict[str, Any]) -> None:
        metrics_panel = self._metrics_panel_rect
        draw_panel(
            surface,
            metrics_panel,
            header_title="Before vs After Impact Metrics",
            accent_color=COLORS.ACCENT_BLUE,
        )
        sc = self.sim_comparison
        if isinstance(sc, dict) and sc.get("available"):
            sim_ref_txt = (
                f"Sim Ref: Mean {sc['baseline_mean_depth_m']:.2f}->{sc['prepared_mean_depth_m']:.2f}m"
                f" • HH {sc['baseline_households_affected']}->{sc['prepared_households_affected']}"
            )
            sim_surf = get_font(12, bold=True).render(sim_ref_txt, True, COLORS.ACCENT_GREEN_BRIGHT)
            surface.blit(sim_surf, (metrics_panel.right - sim_surf.get_width() - 14, metrics_panel.y + 10))

        c_orig = metrics_panel.x + int(metrics_panel.width * 0.40)
        c_prep = metrics_panel.x + int(metrics_panel.width * 0.61)
        c_chg = metrics_panel.x + int(metrics_panel.width * 0.81)
        hy = metrics_panel.y + 44
        surface.blit(get_font(12, bold=True).render("METRIC", True, COLORS.TEXT_MUTED), (metrics_panel.x + 20, hy))
        surface.blit(get_font(12, bold=True).render("ORIGINAL", True, COLORS.WARNING), (c_orig, hy))
        surface.blit(get_font(12, bold=True).render("PREPARED", True, COLORS.ACCENT_GREEN_BRIGHT), (c_prep, hy))
        surface.blit(get_font(12, bold=True).render("CHANGE", True, COLORS.ACCENT_BLUE), (c_chg, hy))

        if comp["available"]:
            d_delta = comp["mean_depth_delta_m"]
            h_delta = comp["high_risk_delta"]
            hh_delta = comp["households_delta"]
            depth_change = f"-{d_delta:.2f}m" if d_delta > 0.001 else ("0.00m" if abs(d_delta) <= 0.001 else f"+{abs(d_delta):.2f}m")
            risk_change = f"-{h_delta}" if h_delta > 0 else ("0" if h_delta == 0 else f"+{abs(h_delta)}")
            hh_change = f"-{hh_delta}" if hh_delta > 0 else ("0" if hh_delta == 0 else f"+{abs(hh_delta)}")

            rows = [
                (
                    "Mean / Peak Depth (Physical)",
                    f"{comp['baseline_mean_depth_m']:.2f}m / {comp['baseline_peak_depth_m']:.2f}m",
                    f"{comp['prepared_mean_depth_m']:.2f}m / {comp['prepared_peak_depth_m']:.2f}m",
                    depth_change,
                    d_delta > 0.001,
                ),
                (
                    "High-Risk Tiles (Physical)",
                    f"{comp['baseline_high_risk_tiles']}",
                    f"{comp['prepared_high_risk_tiles']}",
                    risk_change,
                    h_delta > 0,
                ),
                (
                    "Households Exposed (incl. Reloc)",
                    f"{comp['baseline_households_affected']:,}",
                    f"{comp['prepared_households_affected']:,}",
                    hh_change,
                    hh_delta > 0,
                ),
                (
                    "Budget Spent",
                    "₹0L",
                    f"₹{comp['budget_spent_lakhs']}L",
                    f"₹{self.city_state.budget_lakhs}L left",
                    False,
                ),
                (
                    "Interventions Done",
                    "0",
                    f"{comp['interventions_performed']}",
                    f"{comp['interventions_performed']} deployed",
                    comp["interventions_performed"] > 0,
                ),
            ]
        else:
            rows = [
                ("AI Model Metrics", "N/A", "Unavailable", "Missing output", False),
                ("Budget Spent", "₹0L", f"₹{comp['budget_spent_lakhs']}L", f"₹{self.city_state.budget_lakhs}L left", False),
                ("Interventions Done", "0", f"{comp['interventions_performed']}", f"{comp['interventions_performed']} deployed", False),
            ]

        ry = hy + 20
        for label, before_val, after_val, change_val, improved in rows:
            box = pygame.Rect(metrics_panel.x + 14, ry, metrics_panel.width - 28, 32)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, box, border_radius=7)
            surface.blit(get_font(12, bold=True).render(label, True, COLORS.TEXT_PRIMARY), (box.x + 10, box.y + 8))
            surface.blit(get_font(12).render(before_val, True, COLORS.TEXT_SECONDARY), (c_orig, box.y + 8))
            surface.blit(get_font(12, bold=True).render(after_val, True, COLORS.TEXT_PRIMARY), (c_prep, box.y + 8))
            chg_col = COLORS.ACCENT_GREEN_BRIGHT if improved else COLORS.TEXT_SECONDARY
            surface.blit(get_font(12, bold=improved).render(change_val, True, chg_col), (c_chg, box.y + 8))
            ry += 36

        # Bottom assessment bar inside metrics panel (explicitly explains relocation vs physical flood)
        assess_rect = pygame.Rect(metrics_panel.x + 14, metrics_panel.bottom - 58, metrics_panel.width - 28, 46)
        is_ok = comp["has_measurable_improvement"]
        bg_c = (18, 56, 44) if is_ok else (52, 42, 22)
        bd_c = COLORS.ACCENT_GREEN if is_ok else COLORS.WARNING
        fg_c = COLORS.ACCENT_GREEN_BRIGHT if is_ok else COLORS.WARNING
        pygame.draw.rect(surface, bg_c, assess_rect, border_radius=8)
        pygame.draw.rect(surface, bd_c, assess_rect, width=1, border_radius=8)
        explanations = explain_what_if_outcomes(comp, self.city_state)
        draw_text_wrapped(
            surface,
            explanations[0],
            get_font(12, bold=True),
            fg_c,
            pygame.Rect(assess_rect.x + 10, assess_rect.y + 6, assess_rect.width - 20, assess_rect.height - 10),
            line_spacing=2,
        )

    def _draw_history_panel(self, surface: pygame.Surface, comp: dict[str, Any]) -> None:
        panel = self.history_panel_rect
        history = self.city_state.intervention_history
        draw_panel(
            surface,
            panel,
            header_title=f"Intervention History ({len(history)})",
            accent_color=COLORS.ACCENT_GREEN,
        )
        self.btn_hist_up.draw(surface)
        self.btn_hist_down.draw(surface)

        if not history:
            empty_txt = get_font(13).render(
                "No interventions performed yet. Deploy flood defences in City Preparation.",
                True,
                COLORS.TEXT_SECONDARY,
            )
            surface.blit(empty_txt, (panel.x + 18, panel.y + 62))
            return

        # Show newest records first, paginated by history_scroll
        ordered = list(reversed(history))
        visible = ordered[self.history_scroll : self.history_scroll + self.HISTORY_VISIBLE_ROWS]
        y = panel.y + 44
        for rec in visible:
            row_box = pygame.Rect(panel.x + 14, y, panel.width - 28, 40)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, row_box, border_radius=7)
            pygame.draw.rect(surface, COLORS.BORDER, row_box, width=1, border_radius=7)

            accent = DISTRICT_ACCENTS.get(rec["district"], COLORS.ACCENT_BLUE)
            head = f"{rec['intervention_type']}  •  {rec['district']} ({rec['row']}, {rec['col']})"
            cost = f"₹{rec['cost_lakhs']}L"
            effect = f"Effect: {rec['effect_applied']}"

            surface.blit(get_font(12, bold=True).render(head, True, accent), (row_box.x + 10, row_box.y + 4))
            cost_surf = get_font(12, bold=True).render(cost, True, COLORS.ACCENT_GREEN_BRIGHT)
            surface.blit(cost_surf, (row_box.right - cost_surf.get_width() - 10, row_box.y + 4))
            surface.blit(get_font(12).render(effect, True, COLORS.TEXT_SECONDARY), (row_box.x + 10, row_box.y + 21))
            y += 44
