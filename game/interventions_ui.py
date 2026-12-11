"""Screen 3: Interactive Protection Planning Panel, Confirmation Dialogs, and Plan Ledger."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Optional
import pygame

from game.game_state import CityState, TileState
from game.guidance import explain_tile_for_intervention
from game.settings import (
    COLORS,
    INTERVENTIONS_CONFIG_FILE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    get_font,
)
from game.ui_components import (
    Button,
    ToastManager,
    draw_badge,
    draw_panel,
    draw_text_wrapped,
    lerp_color,
)
from simulation.flood_engine import run_flood_simulation


GUIDANCE_TOOLTIPS: dict[str, str] = {
    "clean_drains": "Clean blocked drains to improve local drainage.",
    "build_retention_pond": "Build retention ponds to provide stormwater storage.",
    "raise_road": "Raise roads (+0.9 m) to help protect transport links.",
    "relocate_residents": "Relocate residents to reduce household exposure.",
}


@dataclass(frozen=True)
class InterventionSpec:
    """Configuration for one flood-prevention intervention loaded from JSON."""

    id: str
    name: str
    shortcut: str
    cost_lakhs: int
    valid_tile_types: tuple[str, ...]
    target_label: str
    description: str
    effects: dict[str, Any]


def load_interventions_config(
    path: Path = INTERVENTIONS_CONFIG_FILE,
) -> list[InterventionSpec]:
    """Load configurable intervention definitions from data/interventions.json."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    specs: list[InterventionSpec] = []
    for item in raw["interventions"]:
        specs.append(
            InterventionSpec(
                id=item["id"],
                name=item["name"],
                shortcut=str(item.get("shortcut", "")),
                cost_lakhs=int(item["cost_lakhs"]),
                valid_tile_types=tuple(item["valid_tile_types"]),
                target_label=item["target_label"],
                description=item["description"],
                effects=dict(item.get("effects", {})),
            )
        )
    return specs


def describe_tile_condition(tile: TileState) -> str:
    """Return a concise factual condition description for confirmation dialogs."""
    if tile.tile_type == "drainage":
        state = "Clogged drain" if tile.drain_clogged else "Clean drain"
        return f"{state} ({int(round(tile.drainage_capacity * 100))}% cap, elev {tile.elevation_m:.2f} m)"
    if tile.tile_type == "road":
        state = "Raised road" if tile.road_raised else "Standard road"
        return f"{state} (elev {tile.elevation_m:.2f} m)"
    if tile.tile_type == "residential":
        if tile.residents_relocated:
            return f"Residential (Evacuated, {tile.households} homes)"
        return f"Occupied Residential ({tile.households} homes, {tile.population} ppl)"
    if tile.has_retention_pond:
        return f"Retention Pond ({int(round(tile.drainage_capacity * 100))}% cap)"
    return f"{tile.display_type} (elev {tile.elevation_m:.2f} m)"


def describe_expected_effect(tile: TileState, spec: InterventionSpec) -> str:
    """Summarize exact deterministic state change for an eligible tile & spec."""
    if spec.id == "clean_drains":
        new_cap = int(round(float(spec.effects.get("drainage_capacity_set", 0.92)) * 100))
        return f"Unclog drain -> {new_cap}% local drainage capacity"
    if spec.id == "build_retention_pond":
        new_cap = int(round(float(spec.effects.get("drainage_capacity_set", 0.96)) * 100))
        return f"Convert {tile.display_type.lower()} into Retention Pond ({new_cap}% cap)"
    if spec.id == "raise_road":
        boost = float(spec.effects.get("elevation_boost_m", 0.9))
        return f"Elevate roadbed +{boost:.2f} m ({tile.elevation_m:.2f} -> {tile.elevation_m + boost:.2f} m)"
    if spec.id == "relocate_residents":
        return f"Evacuate {tile.households} households ({tile.population} residents) from hazard zone"
    return "Apply local flood protection upgrade"


def validate_intervention(
    city_state: CityState,
    tile: TileState | None,
    spec: InterventionSpec,
) -> tuple[bool, str]:
    """Check plan lock, tile eligibility, and budget before applying an intervention."""
    if getattr(city_state, "plan_locked", False):
        return False, "Protection plan is locked for storm execution."

    if tile is None:
        return False, "Select a tile on the city grid first."

    if tile.has_retention_pond:
        return False, "Tile already hosts a Retention Pond."

    if tile.tile_type not in spec.valid_tile_types:
        return False, f"'{spec.name}' requires: {spec.target_label}."

    if spec.id == "clean_drains" and not tile.drain_clogged:
        return False, "This drainage tile is already clean."

    if spec.id == "raise_road" and tile.road_raised:
        return False, "This road has already been raised."

    if spec.id == "relocate_residents" and tile.residents_relocated:
        return False, "Residents on this tile have already been relocated."

    if city_state.budget_lakhs < spec.cost_lakhs:
        return (
            False,
            f"Insufficient budget: need ₹{spec.cost_lakhs}L, have ₹{city_state.budget_lakhs}L.",
        )

    return True, "Ready to deploy"


def apply_tile_intervention(
    city_state: CityState,
    row: int,
    col: int,
    spec: InterventionSpec,
) -> tuple[bool, str]:
    """Validate and apply an intervention to a specific tile, updating CityState."""
    tile = city_state.get_tile(row, col)
    ok, reason = validate_intervention(city_state, tile, spec)
    if not ok or tile is None:
        return False, reason

    city_state.budget_lakhs -= spec.cost_lakhs

    if spec.id == "clean_drains":
        old_cap = int(round(tile.drainage_capacity * 100))
        tile.drain_clogged = False
        tile.drainage_capacity = float(spec.effects.get("drainage_capacity_set", 0.92))
        new_cap = int(round(tile.drainage_capacity * 100))
        effect_summary = f"Drain cleared ({old_cap}% -> {new_cap}% cap)"
        benefit = "restores local stormwater runoff"
    elif spec.id == "build_retention_pond":
        tile.has_retention_pond = True
        tile.drainage_capacity = float(spec.effects.get("drainage_capacity_set", 0.96))
        effect_summary = f"Retention pond built ({int(round(tile.drainage_capacity * 100))}% cap)"
        benefit = "absorbs nearby monsoon surge"
    elif spec.id == "raise_road":
        old_elev = tile.elevation_m
        tile.road_raised = True
        tile.elevation_m = round(tile.elevation_m + float(spec.effects.get("elevation_boost_m", 0.9)), 2)
        tile.drainage_capacity = min(
            1.0,
            round(tile.drainage_capacity + float(spec.effects.get("drainage_capacity_boost", 0.15)), 2),
        )
        effect_summary = f"Road elevated {old_elev:.2f}m -> {tile.elevation_m:.2f}m"
        benefit = "keeps corridor passable during floods"
    elif spec.id == "relocate_residents":
        tile.residents_relocated = True
        effect_summary = f"Evacuated {tile.households} homes ({tile.population} ppl)"
        benefit = f"protects {tile.population} residents from floodwater"
    else:
        effect_summary = "Applied infrastructure upgrade"
        benefit = "improves local flood resilience"

    if spec.name not in tile.interventions_applied:
        tile.interventions_applied.append(spec.name)

    city_state.intervention_history.append(
        {
            "intervention_id": spec.id,
            "intervention_type": spec.name,
            "district": tile.district_id,
            "row": row,
            "col": col,
            "cost_lakhs": spec.cost_lakhs,
            "effect_applied": effect_summary,
        }
    )

    msg = (
        f"{spec.name} [{tile.district_id}] at ({row},{col}): "
        f"spent ₹{spec.cost_lakhs}L (₹{city_state.budget_lakhs}L left) — {benefit}."
    )
    city_state.action_log.insert(0, msg)
    city_state.action_log = city_state.action_log[:8]
    city_state.touch_revision()
    return True, msg


class InterventionsPanel:
    """Interactive Protection Planning Panel: 4 cards, placement workflow, dialogs & ledger."""

    LEDGER_VISIBLE_ROWS = 3

    def __init__(
        self,
        city_state: CityState,
        toast: ToastManager,
        bounds: pygame.Rect | None = None,
        on_play_sfx: Optional[Callable[[str], None]] = None,
        on_launch_storm: Optional[Callable[[], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.toast = toast
        self.on_play_sfx = on_play_sfx
        self.on_launch_storm = on_launch_storm
        self.bounds = bounds or pygame.Rect(588, 382, 668, 358)
        self.specs = load_interventions_config()
        self._win_w = WINDOW_WIDTH
        self._win_h = WINDOW_HEIGHT

        self.cards_panel_rect = pygame.Rect(self.bounds.x, self.bounds.y, self.bounds.width, 194)
        self.ledger_panel_rect = pygame.Rect(
            self.bounds.x,
            self.cards_panel_rect.bottom + 8,
            self.bounds.width,
            self.bounds.bottom - (self.cards_panel_rect.bottom + 8),
        )

        # Header controls for placement, comparison & selection
        self.btn_compare_top3 = Button(
            rect=pygame.Rect(0, 0, 72, 24),
            text="Top 3",
            on_click=self.compare_top_candidates,
            bg_color=(22, 46, 76),
            hover_color=(32, 64, 108),
            border_color=COLORS.ACCENT_BLUE,
            font_size=12,
            radius=6,
        )
        self.btn_compare_mode = Button(
            rect=pygame.Rect(0, 0, 108, 24),
            text="Compare 0/3",
            on_click=self._handle_compare_button,
            font_size=12,
            radius=6,
        )
        self.btn_cancel_placement = Button(
            rect=pygame.Rect(0, 0, 96, 24),
            text="Cancel Place",
            on_click=self.cancel_placement_mode,
            font_size=12,
            radius=6,
        )
        self.btn_clear_selection = Button(
            rect=pygame.Rect(0, 0, 86, 24),
            text="Clear Tile",
            on_click=self.clear_selection,
            font_size=12,
            radius=6,
        )

        self.card_rects: list[pygame.Rect] = [pygame.Rect(0, 0, 300, 68) for _ in self.specs]

        # Ledger scroll + plan commitment controls
        self.ledger_scroll = 0
        self.btn_ledger_up = Button(
            rect=pygame.Rect(0, 0, 50, 22),
            text="Prev",
            on_click=self._scroll_ledger_up,
            font_size=12,
            radius=5,
        )
        self.btn_ledger_down = Button(
            rect=pygame.Rect(0, 0, 50, 22),
            text="Next",
            on_click=self._scroll_ledger_down,
            font_size=12,
            radius=5,
        )
        self.btn_lock_plan = Button(
            rect=pygame.Rect(0, 0, 236, 40),
            text="LOCK PROTECTION PLAN & RUN STORM",
            on_click=self.open_lock_plan_dialog,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=12,
            radius=8,
        )

        # Placement, Comparison & Modal states
        self.active_intervention_index: Optional[int] = None
        self.pending_confirmation: Optional[dict[str, Any]] = None
        self.pending_lock_confirmation: bool = False
        self.compare_mode: bool = False
        self.comparison_candidates: list[tuple[int, int]] = []
        self.comparison_report: Optional[dict[str, Any]] = None
        self.show_comparison_modal: bool = False
        self.last_deployment_feedback: Optional[dict[str, Any]] = None
        self._deploy_flash_row: Optional[int] = None
        self._deploy_flash_col: Optional[int] = None
        self._deploy_flash_timer: float = 0.0
        self._deploy_flash_duration: float = 1.1

        # Modal buttons
        self.confirm_modal_rect = pygame.Rect(WINDOW_WIDTH // 2 - 336, WINDOW_HEIGHT // 2 - 266, 672, 532)
        self.btn_confirm_deploy = Button(
            rect=pygame.Rect(0, 0, 192, 40),
            text="Confirm & Deploy",
            on_click=self.confirm_pending_deployment,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=14,
        )
        self.btn_add_to_compare = Button(
            rect=pygame.Rect(0, 0, 184, 40),
            text="Add to Compare",
            on_click=self._move_pending_to_compare,
            bg_color=(22, 46, 76),
            hover_color=(32, 64, 108),
            border_color=COLORS.ACCENT_BLUE,
            font_size=13,
        )
        self.btn_cancel_deploy = Button(
            rect=pygame.Rect(0, 0, 148, 40),
            text="Cancel",
            on_click=self.cancel_pending_deployment,
            font_size=14,
        )

        self.compare_modal_rect = pygame.Rect(WINDOW_WIDTH // 2 - 430, WINDOW_HEIGHT // 2 - 226, 860, 452)
        self.btn_compare_clear = Button(
            rect=pygame.Rect(0, 0, 140, 38),
            text="Clear Picks",
            on_click=self.clear_comparison_candidates,
            font_size=13,
        )
        self.btn_compare_close = Button(
            rect=pygame.Rect(0, 0, 156, 38),
            text="Close [Esc]",
            on_click=self.close_comparison_modal,
            bg_color=(26, 48, 84),
            hover_color=(36, 68, 118),
            border_color=COLORS.ACCENT_BLUE,
            font_size=13,
        )
        self.compare_row_buttons: list[Button] = [
            Button(
                rect=pygame.Rect(0, 0, 110, 32),
                text=f"Select #{i + 1}",
                on_click=lambda idx=i: self._select_compared_candidate(idx),
                bg_color=(18, 86, 66),
                hover_color=(24, 116, 88),
                border_color=COLORS.ACCENT_GREEN_BRIGHT,
                font_size=12,
                radius=6,
            )
            for i in range(3)
        ]

        self.lock_modal_rect = pygame.Rect(WINDOW_WIDTH // 2 - 290, WINDOW_HEIGHT // 2 - 195, 580, 390)
        self.btn_confirm_lock = Button(
            rect=pygame.Rect(0, 0, 212, 40),
            text="Lock Plan & Launch Storm",
            on_click=self.confirm_lock_plan_and_run_storm,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=13,
        )
        self.btn_cancel_lock = Button(
            rect=pygame.Rect(0, 0, 168, 40),
            text="Keep Preparing",
            on_click=self.cancel_lock_plan_dialog,
            font_size=14,
        )

        self._hover_idx: int | None = None
        self._hover_anim = [0.0] * len(self.specs)
        self.recompute_layout(self.bounds, self._win_w, self._win_h)

    def recompute_layout(
        self,
        bounds: pygame.Rect,
        win_w: int = WINDOW_WIDTH,
        win_h: int = WINDOW_HEIGHT,
    ) -> None:
        """Reflow intervention cards, ledger, and modal dialogs cleanly for `bounds`."""
        self.bounds = bounds
        self._win_w = int(win_w)
        self._win_h = int(win_h)

        cards_h = max(194, min(236, int(bounds.height * 0.54)))
        self.cards_panel_rect = pygame.Rect(bounds.x, bounds.y, bounds.width, cards_h)
        self.ledger_panel_rect = pygame.Rect(
            bounds.x,
            self.cards_panel_rect.bottom + 8,
            bounds.width,
            max(140, bounds.bottom - (self.cards_panel_rect.bottom + 8)),
        )

        self.btn_clear_selection.rect = pygame.Rect(
            self.cards_panel_rect.right - 96, self.cards_panel_rect.y + 6, 86, 24
        )
        self.btn_cancel_placement.rect = pygame.Rect(
            self.btn_clear_selection.rect.left - 102, self.cards_panel_rect.y + 6, 96, 24
        )
        self.btn_compare_mode.rect = pygame.Rect(
            self.btn_cancel_placement.rect.left - 114, self.cards_panel_rect.y + 6, 108, 24
        )
        self.btn_compare_top3.rect = pygame.Rect(
            self.btn_compare_mode.rect.left - 78, self.cards_panel_rect.y + 6, 72, 24
        )

        inner_w = self.cards_panel_rect.width - 28
        col_gap = 12
        row_gap = 10
        card_w = (inner_w - col_gap) // 2
        card_h = max(68, (self.cards_panel_rect.height - 50 - row_gap) // 2)
        start_x = self.cards_panel_rect.x + 14
        start_y = self.cards_panel_rect.y + 40
        for idx in range(len(self.specs)):
            col_i = idx % 2
            row_i = idx // 2
            self.card_rects[idx] = pygame.Rect(
                start_x + col_i * (card_w + col_gap),
                start_y + row_i * (card_h + row_gap),
                card_w,
                card_h,
            )

        list_w = max(320, int(self.ledger_panel_rect.width * 0.58))
        self.btn_ledger_up.rect = pygame.Rect(
            self.ledger_panel_rect.x + list_w - 104, self.ledger_panel_rect.y + 6, 50, 22
        )
        self.btn_ledger_down.rect = pygame.Rect(
            self.ledger_panel_rect.x + list_w - 50, self.ledger_panel_rect.y + 6, 50, 22
        )
        lock_w = max(218, self.ledger_panel_rect.width - list_w - 36)
        self.btn_lock_plan.rect = pygame.Rect(
            self.ledger_panel_rect.right - lock_w - 14,
            self.ledger_panel_rect.bottom - 50,
            lock_w,
            40,
        )

        self.confirm_modal_rect = pygame.Rect(win_w // 2 - 336, win_h // 2 - 266, 672, 532)
        self.btn_confirm_deploy.rect = pygame.Rect(
            self.confirm_modal_rect.right - 216, self.confirm_modal_rect.bottom - 54, 192, 40
        )
        self.btn_add_to_compare.rect = pygame.Rect(
            self.btn_confirm_deploy.rect.left - 196, self.confirm_modal_rect.bottom - 54, 184, 40
        )
        self.btn_cancel_deploy.rect = pygame.Rect(
            self.confirm_modal_rect.x + 24, self.confirm_modal_rect.bottom - 54, 148, 40
        )

        self.compare_modal_rect = pygame.Rect(win_w // 2 - 430, win_h // 2 - 226, 860, 452)
        self.btn_compare_clear.rect = pygame.Rect(
            self.compare_modal_rect.x + 24, self.compare_modal_rect.bottom - 52, 140, 38
        )
        self.btn_compare_close.rect = pygame.Rect(
            self.compare_modal_rect.right - 180, self.compare_modal_rect.bottom - 52, 156, 38
        )
        for idx_r, btn_r in enumerate(self.compare_row_buttons):
            btn_r.rect = pygame.Rect(
                self.compare_modal_rect.right - 134,
                self.compare_modal_rect.y + 118 + idx_r * 66,
                110,
                32,
            )
        self.lock_modal_rect = pygame.Rect(win_w // 2 - 295, win_h // 2 - 198, 590, 396)
        self.btn_confirm_lock.rect = pygame.Rect(
            self.lock_modal_rect.right - 236, self.lock_modal_rect.bottom - 54, 212, 40
        )
        self.btn_cancel_lock.rect = pygame.Rect(
            self.lock_modal_rect.x + 24, self.lock_modal_rect.bottom - 54, 168, 40
        )

    def on_resize(self, win_w: int, win_h: int) -> None:
        self.recompute_layout(self.bounds, win_w, win_h)

    def reset_ui_state(self) -> None:
        self.active_intervention_index = None
        self.pending_confirmation = None
        self.pending_lock_confirmation = False
        self.compare_mode = False
        self.comparison_candidates = []
        self.comparison_report = None
        self.show_comparison_modal = False
        self.last_deployment_feedback = None
        self._deploy_flash_row = None
        self._deploy_flash_col = None
        self._deploy_flash_timer = 0.0
        self.ledger_scroll = 0

    def attach_launch_storm_callback(self, callback: Callable[[], None]) -> None:
        self.on_launch_storm = callback

    def has_open_modal(self) -> bool:
        return (
            self.pending_confirmation is not None
            or self.pending_lock_confirmation
            or self.show_comparison_modal
        )

    def get_comparison_markers(self) -> tuple[list[tuple[int, int]], Optional[tuple[int, int]]]:
        """Return candidate coordinates and current simulator-verified best coordinate for map drawing."""
        if not self.comparison_candidates and not self.show_comparison_modal:
            return [], None
        best = (
            tuple(self.comparison_report["best_location"])
            if isinstance(self.comparison_report, dict) and self.comparison_report.get("best_location")
            else None
        )
        return list(self.comparison_candidates), best

    def _handle_compare_button(self) -> None:
        spec = self.get_active_spec()
        if spec is None:
            self._emit_sfx("warning")
            self.toast.show(
                "Select an intervention card [1]–[4] first, then compare up to 3 eligible tiles.",
                kind="info",
                duration=2.4,
            )
            return
        if self.comparison_candidates and self.compare_mode:
            self.compare_locations(self.comparison_candidates, open_modal=True)
            return
        self.toggle_compare_mode()

    def toggle_compare_mode(self) -> bool:
        spec = self.get_active_spec()
        if spec is None:
            self.compare_mode = False
            return False
        self.compare_mode = not self.compare_mode
        self._emit_sfx("click")
        if self.compare_mode:
            self.toast.show(
                f"Compare mode active: click up to 3 highlighted tiles for {spec.name}.",
                kind="info",
                duration=2.4,
            )
        else:
            self.toast.show("Compare mode closed — click any highlighted tile to preview deployment.", kind="info", duration=1.8)
        return self.compare_mode

    def clear_comparison_candidates(self) -> None:
        self.comparison_candidates = []
        self.comparison_report = None
        self.show_comparison_modal = False
        self._emit_sfx("click")

    def close_comparison_modal(self) -> None:
        self.show_comparison_modal = False
        self._emit_sfx("click")

    def preview_tile_impact(self, row: int, col: int) -> Optional[dict[str, Any]]:
        """Evaluate an isolated 12-step simulator counterfactual for current intervention at (row, col)."""
        spec = self.get_active_spec()
        if spec is None:
            return None
        from game.protection_planner import evaluate_intervention_counterfactual

        return evaluate_intervention_counterfactual(self.city_state, row, col, spec)

    def compare_locations(
        self,
        locations: list[tuple[int, int]],
        *,
        open_modal: bool = True,
    ) -> dict[str, Any]:
        """Compare up to 3 candidate coordinates using the authoritative 12-step simulator."""
        spec = self.get_active_spec()
        if spec is None:
            return {"evaluations": [], "best_location": None, "headline": "Select an intervention first."}
        from game.protection_planner import compare_candidate_locations

        valid_picks: list[tuple[int, int]] = []
        for coord in locations:
            pair = (int(coord[0]), int(coord[1]))
            if pair not in valid_picks:
                valid_picks.append(pair)
            if len(valid_picks) >= 3:
                break
        self.comparison_candidates = valid_picks
        report = compare_candidate_locations(self.city_state, valid_picks, spec, max_locations=3)
        self.comparison_report = report
        if open_modal and valid_picks:
            self.show_comparison_modal = True
        return report

    def compare_top_candidates(self, *, limit: int = 3, open_modal: bool = True) -> dict[str, Any]:
        """Auto-pick up to 3 top priority eligible tiles for the active intervention and compare them."""
        spec = self.get_active_spec()
        if spec is None:
            # Default to first affordable intervention with eligible tiles if none active yet
            for idx, sp in enumerate(self.specs):
                if self.city_state.budget_lakhs >= sp.cost_lakhs and self.get_eligible_tile_count(sp) > 0:
                    self.active_intervention_index = idx
                    spec = sp
                    break
        if spec is None:
            self._emit_sfx("warning")
            self.toast.show("No affordable eligible interventions left to compare.", kind="warning")
            return {"evaluations": [], "best_location": None, "headline": "No eligible interventions."}

        from game.protection_planner import suggest_top_eligible_candidates

        top_coords = suggest_top_eligible_candidates(self.city_state, spec, limit=limit)
        if not top_coords:
            self._emit_sfx("warning")
            self.toast.show(f"No eligible locations for {spec.name}.", kind="warning")
            return {"evaluations": [], "best_location": None, "headline": "No eligible locations."}
        self.compare_mode = True
        self._emit_sfx("click")
        return self.compare_locations(top_coords, open_modal=open_modal)

    def add_candidate_location(self, row: int, col: int, *, open_when_full: bool = True) -> tuple[bool, str]:
        spec = self.get_active_spec()
        if spec is None:
            return False, "Select an intervention first."
        tile = self.city_state.get_tile(row, col)
        ok, reason = validate_intervention(self.city_state, tile, spec)
        if not ok:
            self._emit_sfx("warning")
            self.toast.show(reason, kind="error", duration=2.0)
            return False, reason

        coord = (int(row), int(col))
        if coord in self.comparison_candidates:
            self.comparison_candidates.remove(coord)
            self.compare_locations(self.comparison_candidates, open_modal=False)
            self._emit_sfx("click")
            return True, f"Removed ({row},{col}) from comparison ({len(self.comparison_candidates)}/3)."

        if len(self.comparison_candidates) >= 3:
            self.comparison_candidates.pop(0)
        self.comparison_candidates.append(coord)
        should_open = open_when_full and len(self.comparison_candidates) == 3
        self.compare_locations(self.comparison_candidates, open_modal=should_open)
        self._emit_sfx("tile_select")
        msg = f"Added ({row},{col}) to comparison ({len(self.comparison_candidates)}/3)."
        if not should_open:
            self.toast.show(msg + " Click Compare to view table.", kind="info", duration=1.8)
        return True, msg

    def _move_pending_to_compare(self) -> None:
        pending = self.pending_confirmation
        if pending is None:
            return
        r, c = int(pending["row"]), int(pending["col"])
        self.pending_confirmation = None
        self.compare_mode = True
        coord = (r, c)
        if coord not in self.comparison_candidates:
            if len(self.comparison_candidates) >= 3:
                self.comparison_candidates.pop(0)
            self.comparison_candidates.append(coord)
        self.compare_locations(self.comparison_candidates, open_modal=False)
        self.toast.show(
            f"Saved ({r},{c}) to Compare ({len(self.comparison_candidates)}/3) — ₹0L charged.",
            kind="info",
            duration=2.0,
        )

    def _select_compared_candidate(self, eval_idx: int) -> None:
        if not isinstance(self.comparison_report, dict):
            return
        evals = self.comparison_report.get("evaluations", [])
        if 0 <= eval_idx < len(evals) and evals[eval_idx].get("valid"):
            r = int(evals[eval_idx]["row"])
            c = int(evals[eval_idx]["col"])
            self.show_comparison_modal = False
            self.compare_mode = False
            self.request_tile_deployment(r, c)

    def is_placement_mode(self) -> bool:
        return self.active_intervention_index is not None and not getattr(self.city_state, "plan_locked", False)

    def get_active_spec(self) -> Optional[InterventionSpec]:
        if self.active_intervention_index is None:
            return None
        if 0 <= self.active_intervention_index < len(self.specs):
            return self.specs[self.active_intervention_index]
        return None

    def get_eligible_tile_count(self, spec: InterventionSpec) -> int:
        if getattr(self.city_state, "plan_locked", False):
            return 0
        count = 0
        for row in self.city_state.grid:
            for tile in row:
                ok, _ = validate_intervention(self.city_state, tile, spec)
                if ok:
                    count += 1
        return count

    def get_placement_eligibility_map(self) -> Optional[dict[tuple[int, int], bool]]:
        spec = self.get_active_spec()
        if spec is None or getattr(self.city_state, "plan_locked", False):
            return None
        result: dict[tuple[int, int], bool] = {}
        for r in range(self.city_state.grid_size):
            for c in range(self.city_state.grid_size):
                tile = self.city_state.grid[r][c]
                ok, _ = validate_intervention(self.city_state, tile, spec)
                result[(r, c)] = ok
        return result

    def get_deployment_flash(self) -> Optional[tuple[int, int, float]]:
        if (
            self._deploy_flash_row is None
            or self._deploy_flash_col is None
            or self._deploy_flash_timer <= 0.0
        ):
            return None
        alpha = max(0.0, min(1.0, self._deploy_flash_timer / self._deploy_flash_duration))
        return (self._deploy_flash_row, self._deploy_flash_col, alpha)

    def _emit_sfx(self, name: str) -> None:
        if self.on_play_sfx is not None:
            self.on_play_sfx(name)

    def _trigger_flash(self, row: int, col: int) -> None:
        self._deploy_flash_row = row
        self._deploy_flash_col = col
        self._deploy_flash_timer = self._deploy_flash_duration

    def select_intervention_mode(self, index: int) -> tuple[bool, str]:
        """Select a protection card and enter highlighted map placement mode."""
        if index < 0 or index >= len(self.specs):
            return False, "Invalid intervention."
        if getattr(self.city_state, "plan_locked", False):
            msg = "Protection plan is locked for storm execution."
            self._emit_sfx("warning")
            self.toast.show(msg, kind="warning")
            return False, msg

        if self.active_intervention_index == index:
            self.cancel_placement_mode()
            return True, "Cancelled placement mode."

        spec = self.specs[index]
        if self.city_state.budget_lakhs < spec.cost_lakhs:
            msg = f"Insufficient budget: need ₹{spec.cost_lakhs}L, have ₹{self.city_state.budget_lakhs}L."
            self._emit_sfx("warning")
            self.toast.show(msg, kind="warning")
            return False, msg

        eligible_count = self.get_eligible_tile_count(spec)
        if eligible_count == 0:
            msg = f"No eligible tiles left for '{spec.name}'."
            self._emit_sfx("warning")
            self.toast.show(msg, kind="warning")
            return False, msg

        self.active_intervention_index = index
        self.pending_confirmation = None
        self.compare_mode = False
        self.comparison_candidates = []
        self.comparison_report = None
        self.show_comparison_modal = False
        self._emit_sfx("click")
        msg = (
            f"Placement active: {spec.name} (₹{spec.cost_lakhs}L) — "
            f"{eligible_count} highlighted tile(s) eligible."
        )
        self.toast.show(msg, kind="info", duration=2.4)
        return True, msg

    def cancel_placement_mode(self) -> None:
        if self.active_intervention_index is not None:
            self.active_intervention_index = None
            self.pending_confirmation = None
            self.compare_mode = False
            self.comparison_candidates = []
            self.comparison_report = None
            self.show_comparison_modal = False
            self._emit_sfx("click")
            self.toast.show("Placement mode cancelled.", kind="info", duration=1.4)

    def clear_selection(self) -> None:
        self.city_state.selected_tile = None
        self.active_intervention_index = None
        self.pending_confirmation = None
        self.compare_mode = False
        self.comparison_candidates = []
        self.comparison_report = None
        self.show_comparison_modal = False
        self._emit_sfx("click")

    def request_tile_deployment(self, row: int, col: int) -> tuple[bool, str]:
        """Step 4-5 of placement workflow: validate tile, run isolated counterfactual, and open dialog."""
        spec = self.get_active_spec()
        if spec is None or self.active_intervention_index is None:
            return False, "No active intervention selected."
        if self.pending_confirmation is not None:
            return False, "Confirm or cancel the current deployment first."

        if self.compare_mode:
            return self.add_candidate_location(row, col)

        tile = self.city_state.get_tile(row, col)
        ok, reason = validate_intervention(self.city_state, tile, spec)
        if not ok or tile is None:
            self._emit_sfx("warning")
            self.toast.show(reason, kind="error", duration=2.2)
            return False, reason

        from game.protection_planner import evaluate_intervention_counterfactual

        counterfactual = evaluate_intervention_counterfactual(self.city_state, row, col, spec)

        self.city_state.selected_tile = (row, col)
        self.pending_confirmation = {
            "index": self.active_intervention_index,
            "spec_id": spec.id,
            "spec_name": spec.name,
            "row": row,
            "col": col,
            "district": tile.district_id,
            "tile_condition": describe_tile_condition(tile),
            "effect_preview": describe_expected_effect(tile, spec),
            "cost_lakhs": spec.cost_lakhs,
            "budget_before_lakhs": int(self.city_state.budget_lakhs),
            "budget_after_lakhs": int(self.city_state.budget_lakhs - spec.cost_lakhs),
            "tooltip": GUIDANCE_TOOLTIPS.get(spec.id, spec.description),
            "context_lines": explain_tile_for_intervention(
                tile, spec.id, spec.cost_lakhs, int(self.city_state.budget_lakhs)
            ),
            "counterfactual": counterfactual,
        }
        self._emit_sfx("tile_select")
        return True, "Confirmation ready"

    def _record_post_deployment_feedback(self, spec: InterventionSpec, row: int, col: int) -> None:
        latest = self.city_state.intervention_history[-1] if self.city_state.intervention_history else {}
        try:
            base_s = run_flood_simulation(
                self.city_state.to_baseline_city_state_dict(),
                rainfall_mm=self.city_state.rainfall_mm,
                steps=12,
            )["summary"]
            cur_s = run_flood_simulation(
                self.city_state,
                rainfall_mm=self.city_state.rainfall_mm,
                steps=12,
            )["summary"]
            hh_saved = int(base_s["households_affected"]) - int(cur_s["households_affected"])
            tiles_reduced = int(base_s["flooded_tiles"]) - int(cur_s["flooded_tiles"])
            depth_reduced = float(base_s.get("mean_depth_m", 0.0)) - float(cur_s.get("mean_depth_m", 0.0))
            if spec.id == "relocate_residents" and hh_saved > 0 and tiles_reduced == 0:
                sim_note = f"Evacuation protected {hh_saved} home(s); physical flood depth unchanged."
            elif hh_saved > 0 or tiles_reduced > 0 or depth_reduced > 0.005:
                parts = []
                if hh_saved > 0:
                    parts.append(f"-{hh_saved} exposed homes")
                if tiles_reduced > 0:
                    parts.append(f"-{tiles_reduced} flooded tiles")
                elif depth_reduced > 0.005:
                    parts.append(f"-{depth_reduced:.2f}m mean depth")
                sim_note = f"Measurable simulator improvement: {', '.join(parts)}."
            else:
                sim_note = f"No measurable simulator reduction yet at {self.city_state.rainfall_mm:.0f} mm."
        except Exception:
            sim_note = "Check What-If to compare baseline vs prepared simulator output."

        self.last_deployment_feedback = {
            "name": spec.name,
            "row": row,
            "col": col,
            "district": str(latest.get("district", "")),
            "effect": str(latest.get("effect_applied", "")),
            "cost_lakhs": int(spec.cost_lakhs),
            "remaining_budget_lakhs": int(self.city_state.budget_lakhs),
            "sim_note": sim_note,
        }

    def confirm_pending_deployment(self) -> tuple[bool, str]:
        """Step 6-10: execute pending intervention once, deduct cost, and refresh UI/history."""
        pending = self.pending_confirmation
        self.pending_confirmation = None
        if pending is None:
            return False, "No pending deployment to confirm."

        idx = int(pending["index"])
        spec = self.specs[idx]
        row = int(pending["row"])
        col = int(pending["col"])
        ok, message = apply_tile_intervention(self.city_state, row, col, spec)
        self.active_intervention_index = None
        if ok:
            self.compare_mode = False
            self.comparison_candidates = []
            self.comparison_report = None
            self.show_comparison_modal = False
            self._trigger_flash(row, col)
            self._record_post_deployment_feedback(spec, row, col)
            self._emit_sfx("intervention")
            self.toast.show(message, kind="success", duration=2.5)
        else:
            self._emit_sfx("warning")
            self.toast.show(message, kind="error", duration=2.4)
        return ok, message

    def cancel_pending_deployment(self) -> None:
        if self.pending_confirmation is not None:
            self.pending_confirmation = None
            self._emit_sfx("click")
            self.toast.show("Deployment cancelled — ₹0L charged.", kind="info", duration=1.6)

    def open_lock_plan_dialog(self) -> tuple[bool, str]:
        ledger = self.city_state.get_protection_ledger()
        if not ledger["is_consistent"]:
            msg = "Protection plan ledger check failed: invalid remaining balance."
            self._emit_sfx("warning")
            self.toast.show(msg, kind="error")
            return False, msg
        if self.city_state.plan_locked:
            self.pending_lock_confirmation = False
            if self.on_launch_storm is not None:
                self.on_launch_storm()
            return True, "Plan already locked — launching storm."
        self.active_intervention_index = None
        self.pending_confirmation = None
        self.pending_lock_confirmation = True
        self._emit_sfx("click")
        return True, "Review plan summary before locking."

    def cancel_lock_plan_dialog(self) -> None:
        self.pending_lock_confirmation = False
        self._emit_sfx("click")

    def confirm_lock_plan_and_run_storm(self) -> bool:
        if not self.pending_lock_confirmation and not self.city_state.plan_locked:
            return False
        ledger = self.city_state.get_protection_ledger()
        if not ledger["is_consistent"]:
            self.pending_lock_confirmation = False
            self._emit_sfx("warning")
            self.toast.show("Cannot lock plan with inconsistent budget ledger.", kind="error")
            return False
        self.city_state.plan_locked = True
        self.active_intervention_index = None
        self.pending_confirmation = None
        self.pending_lock_confirmation = False
        self.city_state.action_log.insert(
            0,
            f"Protection plan LOCKED: {ledger['total_interventions']} deployments, ₹{ledger['total_spent_lakhs']}L spent.",
        )
        self.city_state.action_log = self.city_state.action_log[:8]
        self._emit_sfx("click")
        self.toast.show("Protection plan locked! Launching Storm Simulation.", kind="success")
        if self.on_launch_storm is not None:
            self.on_launch_storm()
        return True

    def _scroll_ledger_up(self) -> None:
        self.ledger_scroll = max(0, self.ledger_scroll - 1)

    def _scroll_ledger_down(self) -> None:
        max_scroll = max(0, len(self.city_state.intervention_history) - self.LEDGER_VISIBLE_ROWS)
        self.ledger_scroll = min(max_scroll, self.ledger_scroll + 1)

    def trigger_intervention(self, index: int) -> tuple[bool, str]:
        """Direct deployment helper preserving existing API & enforcing lock/validation."""
        if index < 0 or index >= len(self.specs):
            return False, "Invalid intervention."
        if getattr(self.city_state, "plan_locked", False):
            msg = "Protection plan is locked for storm execution."
            self._emit_sfx("warning")
            self.toast.show(msg, kind="warning")
            return False, msg
        if self.city_state.selected_tile is None:
            msg = "Select a tile on the city grid first."
            self.toast.show(msg, kind="warning")
            return False, msg

        r, c = self.city_state.selected_tile
        spec = self.specs[index]
        ok, message = apply_tile_intervention(self.city_state, r, c, spec)
        self.active_intervention_index = None
        self.pending_confirmation = None
        if ok:
            self._trigger_flash(r, c)
            self._record_post_deployment_feedback(spec, r, c)
        self._emit_sfx("intervention" if ok else "warning")
        self.toast.show(message, kind="success" if ok else "error")
        return ok, message

    def handle_modal_event(self, event: pygame.event.Event) -> bool:
        """Consume events exclusively when confirmation or plan-lock modal is visible."""
        if self.pending_confirmation is not None:
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.confirm_pending_deployment()
                    return True
                if event.key == pygame.K_ESCAPE:
                    self.cancel_pending_deployment()
                    return True
            if self.btn_confirm_deploy.handle_event(event):
                return True
            if self.btn_add_to_compare.handle_event(event):
                return True
            if self.btn_cancel_deploy.handle_event(event):
                return True
            if event.type == pygame.MOUSEBUTTONDOWN and not self.confirm_modal_rect.collidepoint(event.pos):
                self.cancel_pending_deployment()
                return True
            return True

        if self.show_comparison_modal:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.close_comparison_modal()
                return True
            if self.btn_compare_clear.handle_event(event):
                return True
            if self.btn_compare_close.handle_event(event):
                return True
            evals = self.comparison_report.get("evaluations", []) if isinstance(self.comparison_report, dict) else []
            for idx_r, btn_r in enumerate(self.compare_row_buttons[: len(evals)]):
                if btn_r.handle_event(event):
                    return True
            if event.type == pygame.MOUSEBUTTONDOWN and not self.compare_modal_rect.collidepoint(event.pos):
                self.close_comparison_modal()
                return True
            return True

        if self.pending_lock_confirmation:
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.confirm_lock_plan_and_run_storm()
                    return True
                if event.key == pygame.K_ESCAPE:
                    self.cancel_lock_plan_dialog()
                    return True
            if self.btn_confirm_lock.handle_event(event):
                return True
            if self.btn_cancel_lock.handle_event(event):
                return True
            if event.type == pygame.MOUSEBUTTONDOWN and not self.lock_modal_rect.collidepoint(event.pos):
                self.cancel_lock_plan_dialog()
                return True
            return True

        return False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.has_open_modal():
            return self.handle_modal_event(event)

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE and self.active_intervention_index is not None:
                self.cancel_placement_mode()
                return True
            key_map = {
                pygame.K_1: 0,
                pygame.K_2: 1,
                pygame.K_3: 2,
                pygame.K_4: 3,
            }
            if event.key in key_map:
                self.select_intervention_mode(key_map[event.key])
                return True

        for btn in (
            self.btn_compare_top3,
            self.btn_compare_mode,
            self.btn_cancel_placement,
            self.btn_clear_selection,
            self.btn_ledger_up,
            self.btn_ledger_down,
            self.btn_lock_plan,
        ):
            if btn.handle_event(event):
                return True

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            for idx, rect in enumerate(self.card_rects):
                if rect.collidepoint(event.pos):
                    self.select_intervention_mode(idx)
                    return True
        return False

    def update(self, dt: float) -> None:
        if self._deploy_flash_timer > 0.0:
            self._deploy_flash_timer = max(0.0, self._deploy_flash_timer - dt)

        mouse_pos = pygame.mouse.get_pos()
        if self.pending_confirmation is not None:
            self.btn_confirm_deploy.update(dt, mouse_pos)
            self.btn_add_to_compare.update(dt, mouse_pos)
            self.btn_cancel_deploy.update(dt, mouse_pos)
            return
        if self.show_comparison_modal:
            self.btn_compare_clear.update(dt, mouse_pos)
            self.btn_compare_close.update(dt, mouse_pos)
            evals = self.comparison_report.get("evaluations", []) if isinstance(self.comparison_report, dict) else []
            for idx_r, btn_r in enumerate(self.compare_row_buttons):
                btn_r.enabled = idx_r < len(evals) and bool(evals[idx_r].get("valid"))
                btn_r.update(dt, mouse_pos)
            return
        if self.pending_lock_confirmation:
            self.btn_confirm_lock.update(dt, mouse_pos)
            self.btn_cancel_lock.update(dt, mouse_pos)
            return

        locked = bool(getattr(self.city_state, "plan_locked", False))
        if locked:
            self.active_intervention_index = None
            self.compare_mode = False

        n_cand = len(self.comparison_candidates)
        self.btn_compare_mode.text = f"View {n_cand}/3" if (self.compare_mode and n_cand > 0) else f"Compare {n_cand}/3"
        self.btn_compare_mode.active = self.compare_mode
        self.btn_compare_mode.enabled = not locked
        self.btn_compare_top3.enabled = not locked
        self.btn_cancel_placement.enabled = self.active_intervention_index is not None
        self.btn_clear_selection.enabled = (
            self.city_state.selected_tile is not None
            or self.active_intervention_index is not None
            or n_cand > 0
        )

        total_entries = len(self.city_state.intervention_history)
        self.ledger_scroll = min(self.ledger_scroll, max(0, total_entries - self.LEDGER_VISIBLE_ROWS))
        self.btn_ledger_up.enabled = self.ledger_scroll > 0
        self.btn_ledger_down.enabled = (self.ledger_scroll + self.LEDGER_VISIBLE_ROWS) < total_entries

        if locked:
            self.btn_lock_plan.text = "PLAN LOCKED • OPEN STORM SIM"
            self.btn_lock_plan.bg_color = (26, 62, 110)
            self.btn_lock_plan.border_color = COLORS.ACCENT_BLUE
        else:
            self.btn_lock_plan.text = "LOCK PROTECTION PLAN & RUN STORM"
            self.btn_lock_plan.bg_color = (18, 92, 68)
            self.btn_lock_plan.border_color = COLORS.ACCENT_GREEN_BRIGHT

        for btn in (
            self.btn_compare_top3,
            self.btn_compare_mode,
            self.btn_cancel_placement,
            self.btn_clear_selection,
            self.btn_ledger_up,
            self.btn_ledger_down,
            self.btn_lock_plan,
        ):
            btn.update(dt, mouse_pos)

        self._hover_idx = None
        for idx, rect in enumerate(self.card_rects):
            hovered = rect.collidepoint(mouse_pos)
            if hovered:
                self._hover_idx = idx
            target = 1.0 if hovered else 0.0
            self._hover_anim[idx] += (target - self._hover_anim[idx]) * min(1.0, dt * 10.0)

    def draw(self, surface: pygame.Surface) -> None:
        locked = bool(getattr(self.city_state, "plan_locked", False))
        draw_panel(
            surface,
            self.cards_panel_rect,
            header_title="Protection Planning (1–4)",
            accent_color=COLORS.ACCENT_BLUE if locked else COLORS.ACCENT_GREEN,
        )
        self.btn_compare_top3.draw(surface)
        self.btn_compare_mode.draw(surface)
        self.btn_cancel_placement.draw(surface)
        self.btn_clear_selection.draw(surface)

        for idx, (spec, rect) in enumerate(zip(self.specs, self.card_rects)):
            active_place = self.active_intervention_index == idx and not locked
            affordable = self.city_state.budget_lakhs >= spec.cost_lakhs
            elig_count = self.get_eligible_tile_count(spec)
            selectable = (not locked) and affordable and elig_count > 0

            base_bg = (
                (22, 62, 92)
                if active_place
                else COLORS.PANEL_ALT
                if selectable
                else COLORS.BG_NAVY
            )
            hover_bg = (28, 76, 112) if active_place else COLORS.PANEL_HOVER if selectable else COLORS.PANEL
            bg = lerp_color(base_bg, hover_bg, self._hover_anim[idx])
            border = (
                COLORS.ACCENT_BLUE
                if active_place
                else COLORS.ACCENT_GREEN
                if selectable
                else COLORS.DANGER
                if (not locked and not affordable)
                else COLORS.BORDER
            )

            pygame.draw.rect(surface, bg, rect, border_radius=10)
            pygame.draw.rect(surface, border, rect, width=2 if (active_place or selectable) else 1, border_radius=10)

            name_color = COLORS.TEXT_PRIMARY if (selectable or active_place) else COLORS.TEXT_SECONDARY
            surface.blit(
                get_font(14, bold=True).render(f"[{spec.shortcut}] {spec.name}", True, name_color),
                (rect.x + 10, rect.y + 6),
            )

            cost_bg = (18, 60, 48) if affordable else (68, 26, 30)
            cost_fg = COLORS.ACCENT_GREEN_BRIGHT if affordable else COLORS.DANGER
            draw_badge(
                surface,
                (rect.right - 58, rect.y + 5),
                f"₹{spec.cost_lakhs}L",
                cost_bg,
                cost_fg,
                font_size=12,
                padding_x=7,
                padding_y=1,
            )

            tip_text = GUIDANCE_TOOLTIPS.get(spec.id, spec.description)
            tip_font = get_font(12)
            while tip_font.size(tip_text)[0] > rect.width - 20 and len(tip_text) > 12:
                tip_text = tip_text[:-4] + "..."
            surface.blit(
                tip_font.render(tip_text, True, COLORS.TEXT_SECONDARY),
                (rect.x + 10, rect.y + 27),
            )

            if locked:
                status_txt = "PLAN LOCKED FOR STORM"
                status_col = COLORS.WARNING
            elif active_place:
                status_txt = f"PLACING: Click any of {elig_count} highlighted tiles"
                status_col = COLORS.ACCENT_BLUE
            elif not affordable:
                status_txt = f"Exceeds remaining ₹{self.city_state.budget_lakhs}L budget"
                status_col = COLORS.DANGER
            elif elig_count == 0:
                status_txt = "No eligible targets remaining"
                status_col = COLORS.TEXT_MUTED
            else:
                status_txt = f"Select to place • {elig_count} eligible tiles"
                status_col = COLORS.ACCENT_GREEN_BRIGHT

            surface.blit(
                get_font(12, bold=active_place or not affordable).render(status_txt, True, status_col),
                (rect.x + 10, rect.bottom - 20),
            )

        self._draw_ledger_panel(surface)

    def _draw_ledger_panel(self, surface: pygame.Surface) -> None:
        ledger = self.city_state.get_protection_ledger()
        locked = ledger["plan_locked"]
        draw_panel(
            surface,
            self.ledger_panel_rect,
            header_title="Protection Plan Ledger",
            accent_color=COLORS.WARNING if locked else COLORS.ACCENT_BLUE,
        )
        self.btn_ledger_up.draw(surface)
        self.btn_ledger_down.draw(surface)

        list_w = max(320, int(self.ledger_panel_rect.width * 0.58))
        list_box = pygame.Rect(
            self.ledger_panel_rect.x + 14,
            self.ledger_panel_rect.y + 36,
            list_w,
            self.ledger_panel_rect.height - 46,
        )
        pygame.draw.rect(surface, COLORS.BG_DEEP, list_box, border_radius=8)
        pygame.draw.rect(surface, COLORS.BORDER, list_box, width=1, border_radius=8)

        entries = ledger["entries"]
        f_row = get_font(12)
        f_hdr = get_font(12, bold=True)
        if not entries:
            surface.blit(
                f_row.render("No interventions deployed yet. Select a card above to plan.", True, COLORS.TEXT_MUTED),
                (list_box.x + 10, list_box.y + 34),
            )
        else:
            visible = entries[self.ledger_scroll : self.ledger_scroll + self.LEDGER_VISIBLE_ROWS]
            ry = list_box.y + 8
            for idx_vis, item in enumerate(visible):
                row_num = self.ledger_scroll + idx_vis + 1
                line = (
                    f"{row_num}. {item['name']} • ({item['row']},{item['col']}) "
                    f"{item['district'][:5]} • ₹{item['cost_lakhs']}L • {item['status']}"
                )
                surface.blit(f_row.render(line, True, COLORS.TEXT_PRIMARY), (list_box.x + 10, ry))
                ry += 22

        # Ledger totals line inside bottom of list_box
        pygame.draw.line(
            surface,
            COLORS.BORDER,
            (list_box.x + 8, list_box.bottom - 26),
            (list_box.right - 8, list_box.bottom - 26),
            1,
        )
        totals_txt = (
            f"Deployed: {ledger['total_interventions']}   |   "
            f"Spent: ₹{ledger['total_spent_lakhs']}L   |   "
            f"Remaining: ₹{ledger['remaining_budget_lakhs']}L"
        )
        surface.blit(
            f_hdr.render(totals_txt, True, COLORS.ACCENT_GREEN_BRIGHT if ledger["remaining_budget_lakhs"] > 0 else COLORS.WARNING),
            (list_box.x + 10, list_box.bottom - 21),
        )

        # Right column inside ledger panel: Status + Lock button
        right_x = list_box.right + 14
        right_w = max(200, self.ledger_panel_rect.right - right_x - 14)
        status_label = "STATUS: LOCKED FOR STORM" if locked else (
            "MODE: PLACEMENT ACTIVE" if self.is_placement_mode() else "STATUS: OPEN FOR PLANNING"
        )
        status_col = COLORS.WARNING if locked else (
            COLORS.ACCENT_BLUE if self.is_placement_mode() else COLORS.ACCENT_GREEN_BRIGHT
        )
        surface.blit(get_font(12, bold=True).render(status_label, True, status_col), (right_x, self.ledger_panel_rect.y + 36))
        fb = self.last_deployment_feedback
        if fb is not None:
            fb_line = f"Last: {fb['name']} ({fb['row']},{fb['col']}) • -₹{fb['cost_lakhs']}L"
            draw_text_wrapped(
                surface,
                f"{fb_line} — {fb['sim_note']}",
                get_font(12),
                COLORS.TEXT_PRIMARY,
                pygame.Rect(right_x, self.ledger_panel_rect.y + 56, right_w, 46),
                line_spacing=2,
            )
        else:
            surface.blit(
                get_font(12).render(
                    f"Start ₹{ledger['starting_budget_lakhs']}L -> Left ₹{ledger['remaining_budget_lakhs']}L",
                    True,
                    COLORS.TEXT_SECONDARY,
                ),
                (right_x, self.ledger_panel_rect.y + 58),
            )
        self.btn_lock_plan.draw(surface)

    def draw_modals(self, surface: pygame.Surface) -> None:
        """Render top-level confirmation, counterfactual compare, or plan-lock modal above all screen panels."""
        if self.pending_confirmation is not None:
            self._draw_confirmation_modal(surface, self.pending_confirmation)
        elif self.show_comparison_modal:
            self._draw_comparison_modal(surface)
        elif self.pending_lock_confirmation:
            self._draw_lock_modal(surface)

    def _draw_confirmation_modal(self, surface: pygame.Surface, info: dict[str, Any]) -> None:
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 208))
        surface.blit(overlay, (0, 0))

        draw_panel(
            surface,
            self.confirm_modal_rect,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            radius=14,
            header_title="Pre-Deployment Simulator Impact Preview & Confirm",
            accent_color=COLORS.ACCENT_GREEN,
        )

        m = self.confirm_modal_rect
        f_title = get_font(18, bold=True)
        f_key = get_font(12, bold=True)
        f_val = get_font(13)

        surface.blit(f_title.render(f"{info['spec_name']}  •  ({info['row']}, {info['col']}) {info['district']}", True, COLORS.ACCENT_GREEN_BRIGHT), (m.x + 24, m.y + 44))
        draw_badge(
            surface,
            (m.right - 252, m.y + 42),
            f"COST: ₹{info['cost_lakhs']}L -> ₹{info['budget_after_lakhs']}L LEFT",
            (18, 66, 54),
            COLORS.ACCENT_GREEN_BRIGHT,
            font_size=12,
        )

        cf = info.get("counterfactual") if isinstance(info.get("counterfactual"), dict) else None
        y = m.y + 76
        rows_top = [
            ("Tile Condition", str(info["tile_condition"])),
            ("Mechanical Effect", str(info["effect_preview"])),
        ]
        for label, val in rows_top:
            box = pygame.Rect(m.x + 24, y, m.width - 48, 28)
            pygame.draw.rect(surface, COLORS.PANEL, box, border_radius=7)
            pygame.draw.rect(surface, COLORS.BORDER, box, width=1, border_radius=7)
            surface.blit(f_key.render(label, True, COLORS.TEXT_SECONDARY), (box.x + 12, box.y + 6))
            surface.blit(f_val.render(val, True, COLORS.TEXT_PRIMARY), (box.x + 168, box.y + 5))
            y += 32

        if cf is not None and cf.get("valid"):
            sim_hdr = pygame.Rect(m.x + 24, y + 2, m.width - 48, 22)
            surface.blit(
                get_font(12, bold=True).render(
                    f"12-STEP NUMERICAL SIMULATOR COUNTERFACTUAL ({cf['rainfall_mm']:.0f} mm)",
                    True,
                    COLORS.ACCENT_BLUE,
                ),
                (sim_hdr.x, sim_hdr.y + 2),
            )
            y += 26

            hh_p = int(cf["projected_households_protected"])
            hh_col = COLORS.ACCENT_GREEN_BRIGHT if hh_p > 0 else COLORS.TEXT_SECONDARY
            d_red = float(cf["mean_depth_reduction_m"])
            p_red = float(cf["peak_depth_reduction_m"])
            phys_col = COLORS.ACCENT_GREEN_BRIGHT if (d_red >= 0.005 or p_red >= 0.01 or cf["roads_reduced"] > 0) else COLORS.TEXT_SECONDARY

            sim_rows = [
                (
                    "Affected Households",
                    f"{cf['current_affected_households']:,} -> {cf['projected_affected_households']:,}",
                    f"+{hh_p} protected" if hh_p > 0 else ("0 change" if hh_p == 0 else f"{hh_p} exposed"),
                    hh_col,
                ),
                (
                    "Flooded Homes / Roads",
                    f"{cf['current_flooded_homes']} / {cf['current_flooded_roads']}  ->  {cf['projected_flooded_homes']} / {cf['projected_flooded_roads']}",
                    f"Roads {-int(cf['roads_reduced']):+d}" if cf["roads_reduced"] != 0 else "No home/road count shift",
                    phys_col,
                ),
                (
                    "Mean / Peak Water Depth",
                    f"{cf['current_mean_depth_m']:.2f}m / {cf['current_peak_depth_m']:.2f}m  ->  {cf['projected_mean_depth_m']:.2f}m / {cf['projected_peak_depth_m']:.2f}m",
                    f"{-d_red:+.3f}m mean" if abs(d_red) >= 0.001 else "0.000m mean delta",
                    phys_col,
                ),
                (
                    "Budget Remaining After",
                    f"₹{cf['budget_before_lakhs']}L  ->  ₹{cf['budget_remaining_lakhs']}L",
                    f"Cost ₹{cf['cost_lakhs']}L",
                    COLORS.ACCENT_GREEN_BRIGHT if cf["budget_remaining_lakhs"] > 0 else COLORS.WARNING,
                ),
            ]
            for lbl, vals_txt, delta_txt, dcol in sim_rows:
                box = pygame.Rect(m.x + 24, y, m.width - 48, 30)
                pygame.draw.rect(surface, COLORS.PANEL_ALT, box, border_radius=7)
                pygame.draw.rect(surface, COLORS.BORDER, box, width=1, border_radius=7)
                surface.blit(f_key.render(lbl, True, COLORS.TEXT_SECONDARY), (box.x + 12, box.y + 7))
                surface.blit(get_font(12, bold=True).render(vals_txt, True, COLORS.TEXT_PRIMARY), (box.x + 186, box.y + 7))
                ds = get_font(12, bold=True).render(delta_txt, True, dcol)
                surface.blit(ds, (box.right - ds.get_width() - 12, box.y + 7))
                y += 34

            if cf["is_relocation"]:
                rel_box = pygame.Rect(m.x + 24, y + 2, m.width - 48, 46)
                pygame.draw.rect(surface, (20, 48, 64), rel_box, border_radius=8)
                pygame.draw.rect(surface, COLORS.ACCENT_BLUE, rel_box, width=1, border_radius=8)
                rel_line1 = (
                    f"RELOCATION ACCOUNTING: {cf['households_relocated']} homes ({cf['people_relocated']} people) evacuated  |  "
                    f"Exposure change: {-hh_p:+d} homes"
                )
                rel_line2 = (
                    f"Physical flood depth delta: {cf['projected_mean_depth_m'] - cf['current_mean_depth_m']:+.3f}m "
                    f"(evacuation moves people out of floodwater without changing water volume)"
                )
                surface.blit(get_font(12, bold=True).render(rel_line1, True, COLORS.ACCENT_BLUE), (rel_box.x + 12, rel_box.y + 6))
                surface.blit(get_font(12).render(rel_line2, True, COLORS.TEXT_PRIMARY), (rel_box.x + 12, rel_box.y + 24))
                y += 52

            eff_box = pygame.Rect(m.x + 24, y + 2, m.width - 48, 56)
            bg_e = (18, 54, 42) if cf["has_measurable_benefit"] else (52, 42, 22)
            bd_e = COLORS.ACCENT_GREEN_BRIGHT if cf["has_measurable_benefit"] else COLORS.WARNING
            pygame.draw.rect(surface, bg_e, eff_box, border_radius=8)
            pygame.draw.rect(surface, bd_e, eff_box, width=1, border_radius=8)
            surface.blit(
                get_font(12, bold=True).render(f"Investment Efficiency: {cf['efficiency_label']}", True, bd_e),
                (eff_box.x + 12, eff_box.y + 7),
            )
            draw_text_wrapped(
                surface,
                str(cf["summary_note"]),
                get_font(12),
                COLORS.TEXT_PRIMARY,
                pygame.Rect(eff_box.x + 12, eff_box.y + 26, eff_box.width - 24, 28),
                line_spacing=2,
            )
        else:
            ctx_lines = info.get("context_lines") or [info["tooltip"]]
            ctx_box = pygame.Rect(m.x + 24, y + 4, m.width - 48, 72)
            pygame.draw.rect(surface, (16, 44, 62), ctx_box, border_radius=8)
            pygame.draw.rect(surface, COLORS.ACCENT_BLUE, ctx_box, width=1, border_radius=8)
            draw_text_wrapped(
                surface,
                " ".join(str(x) for x in ctx_lines[:2]),
                get_font(12),
                COLORS.TEXT_PRIMARY,
                pygame.Rect(ctx_box.x + 10, ctx_box.y + 8, ctx_box.width - 20, ctx_box.height - 14),
                line_spacing=2,
            )

        self.btn_cancel_deploy.draw(surface)
        self.btn_add_to_compare.draw(surface)
        self.btn_confirm_deploy.draw(surface)

    def _draw_comparison_modal(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 212))
        surface.blit(overlay, (0, 0))

        m = self.compare_modal_rect
        rep = self.comparison_report if isinstance(self.comparison_report, dict) else {}
        spec = self.get_active_spec()
        title_str = f"Counterfactual Candidate Comparison • {rep.get('intervention_name', spec.name if spec else 'Intervention')}"
        draw_panel(
            surface,
            m,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.ACCENT_BLUE,
            radius=14,
            header_title=title_str,
            accent_color=COLORS.ACCENT_BLUE,
        )

        surface.blit(
            get_font(13, bold=True).render(
                str(rep.get("headline", "Select up to 3 eligible tiles to compare.")),
                True,
                COLORS.ACCENT_GREEN_BRIGHT if rep.get("best_location") else COLORS.WARNING,
            ),
            (m.x + 24, m.y + 44),
        )
        surface.blit(
            get_font(12).render(
                "Evaluated independently on isolated clones with the 12-step Numerical Simulator (nothing deployed yet).",
                True,
                COLORS.TEXT_SECONDARY,
            ),
            (m.x + 24, m.y + 66),
        )

        # Table header
        hy = m.y + 92
        cols = [
            (m.x + 26, "LOCATION"),
            (m.x + 128, "DISTRICT"),
            (m.x + 236, "COST"),
            (m.x + 306, "HOUSEHOLD IMPACT"),
            (m.x + 500, "PHYSICAL FLOOD"),
            (m.x + 658, "LEFT"),
        ]
        f_hdr = get_font(12, bold=True)
        for cx, ctxt in cols:
            surface.blit(f_hdr.render(ctxt, True, COLORS.TEXT_MUTED), (cx, hy))

        evals = rep.get("evaluations", [])
        if not evals:
            surface.blit(
                get_font(13).render("No locations compared yet. Click tiles or press 'Top 3'.", True, COLORS.TEXT_SECONDARY),
                (m.x + 26, m.y + 148),
            )
        else:
            for idx_e, ev in enumerate(evals[:3]):
                ry = m.y + 114 + idx_e * 66
                is_best = bool(ev.get("is_best"))
                row_rect = pygame.Rect(m.x + 20, ry, m.width - 40, 58)
                pygame.draw.rect(surface, (18, 54, 44) if is_best else COLORS.PANEL_ALT, row_rect, border_radius=9)
                pygame.draw.rect(
                    surface,
                    COLORS.ACCENT_GREEN_BRIGHT if is_best else COLORS.BORDER,
                    row_rect,
                    width=2 if is_best else 1,
                    border_radius=9,
                )
                loc_str = f"#{idx_e + 1} ({ev['row']},{ev['col']})"
                surface.blit(
                    get_font(13, bold=True).render(loc_str, True, COLORS.ACCENT_GREEN_BRIGHT if is_best else COLORS.WHITE),
                    (m.x + 28, ry + 10),
                )
                if is_best:
                    draw_badge(surface, (m.x + 28, ry + 32), "BEST", (14, 72, 54), COLORS.ACCENT_GREEN_BRIGHT, font_size=12, padding_x=6, padding_y=1)

                surface.blit(get_font(12, bold=True).render(str(ev.get("district", "")), True, COLORS.TEXT_PRIMARY), (m.x + 128, ry + 18))
                surface.blit(get_font(12, bold=True).render(f"₹{ev['cost_lakhs']}L", True, COLORS.TEXT_PRIMARY), (m.x + 236, ry + 18))

                if ev.get("valid"):
                    hh_p = int(ev["projected_households_protected"])
                    hh_str = f"+{hh_p} protected" if hh_p > 0 else "0 protected"
                    eff_str = (
                        f"₹{ev['efficiency_lakhs_per_household']:.1f}L/home"
                        if ev.get("efficiency_lakhs_per_household") is not None
                        else "No home delta"
                    )
                    surface.blit(
                        get_font(12, bold=True).render(hh_str, True, COLORS.ACCENT_GREEN_BRIGHT if hh_p > 0 else COLORS.TEXT_SECONDARY),
                        (m.x + 306, ry + 10),
                    )
                    surface.blit(get_font(12).render(eff_str, True, COLORS.TEXT_MUTED), (m.x + 306, ry + 30))

                    d_red = float(ev["mean_depth_reduction_m"])
                    t_red = int(ev["tiles_reduced"])
                    r_red = int(ev["roads_reduced"])
                    phys_l1 = f"{-d_red:+.3f}m mean depth"
                    phys_l2 = f"Tiles {-t_red:+d} • Roads {-r_red:+d}"
                    surface.blit(get_font(12, bold=True).render(phys_l1, True, COLORS.TEXT_PRIMARY), (m.x + 500, ry + 10))
                    surface.blit(get_font(12).render(phys_l2, True, COLORS.TEXT_SECONDARY), (m.x + 500, ry + 30))

                    surface.blit(
                        get_font(12, bold=True).render(f"₹{ev['budget_remaining_lakhs']}L", True, COLORS.ACCENT_GREEN_BRIGHT),
                        (m.x + 658, ry + 18),
                    )
                    if idx_e < len(self.compare_row_buttons):
                        self.compare_row_buttons[idx_e].draw(surface)
                else:
                    surface.blit(get_font(12).render(str(ev.get("reason", "Invalid")), True, COLORS.DANGER), (m.x + 306, ry + 18))

        note_box = pygame.Rect(m.x + 20, m.bottom - 108, m.width - 40, 44)
        pygame.draw.rect(surface, (16, 40, 62), note_box, border_radius=8)
        pygame.draw.rect(surface, COLORS.BORDER_BRIGHT, note_box, width=1, border_radius=8)
        surface.blit(
            get_font(12).render(
                "Note: Efficiency (₹L / home protected) is a comparison metric based on 12-step simulator output, not a guarantee. Click Select # to preview & confirm.",
                True,
                COLORS.TEXT_PRIMARY,
            ),
            (note_box.x + 12, note_box.y + 13),
        )
        self.btn_compare_clear.draw(surface)
        self.btn_compare_close.draw(surface)

    def _draw_lock_modal(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 212))
        surface.blit(overlay, (0, 0))

        draw_panel(
            surface,
            self.lock_modal_rect,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.WARNING,
            radius=14,
            header_title="Lock Protection Plan & Launch Storm",
            accent_color=COLORS.WARNING,
        )

        m = self.lock_modal_rect
        ledger = self.city_state.get_protection_ledger()
        summary = self.city_state.get_intervention_summary()

        draw_text_wrapped(
            surface,
            (
                "Locking your protection plan finalizes all flood preparations for Navapur "
                "and starts the simulated monsoon storm. Once locked, new interventions cannot be deployed."
            ),
            get_font(13),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(m.x + 24, m.y + 46, m.width - 48, 48),
            line_spacing=3,
        )

        rows = [
            ("Initial Budget", f"₹{ledger['starting_budget_lakhs']} Lakhs"),
            ("Total Spent", f"₹{ledger['total_spent_lakhs']} Lakhs"),
            ("Remaining Budget", f"₹{ledger['remaining_budget_lakhs']} Lakhs"),
            (
                "Plan Breakdown",
                f"{ledger['total_interventions']} total  (Drains {summary['clean_drains']} • Ponds {summary['build_retention_pond']} • Roads {summary['raise_road']} • Evac {summary['relocate_residents']})",
            ),
            ("Storm Rainfall", f"{self.city_state.rainfall_mm:.0f} mm ({self.city_state.weather_label})"),
        ]
        y = m.y + 112
        for label, val in rows:
            box = pygame.Rect(m.x + 24, y, m.width - 48, 36)
            pygame.draw.rect(surface, COLORS.PANEL, box, border_radius=8)
            pygame.draw.rect(surface, COLORS.BORDER, box, width=1, border_radius=8)
            surface.blit(get_font(12, bold=True).render(label, True, COLORS.TEXT_SECONDARY), (box.x + 12, box.y + 10))
            surface.blit(get_font(12, bold=True).render(val, True, COLORS.ACCENT_GREEN_BRIGHT if label == "Remaining Budget" else COLORS.TEXT_PRIMARY), (box.x + 172, box.y + 10))
            y += 42

        self.btn_cancel_lock.draw(surface)
        self.btn_confirm_lock.draw(surface)
