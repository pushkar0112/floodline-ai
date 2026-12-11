"""Read-only Commissioner objective guidance, contextual explanations, and first-session tour (Phase 4.8).

All functions inspect CityState / prediction / simulation dicts strictly read-only
and never mutate simulation state, budgets, tiles, or campaign medals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from game.game_state import CityState, TileState
from game.settings import (
    SCREEN_INTELLIGENCE,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
)


GUIDED_MILESTONES: tuple[tuple[str, str], ...] = (
    ("inspect", "1. Click any Navapur tile (or Arrow keys) to inspect its elevation, drain, and households."),
    ("risks", "2. Open AI Intelligence to inspect predicted flood depths across North, Central, and South."),
    ("select_card", "3. Return to City Prep and click an intervention card ([1]-[4]) to highlight legal targets."),
    ("deploy", "4. Click a green highlighted tile and Confirm Deployment to spend from your ₹120L budget."),
    ("what_if", "5. Open What-If to compare Original City vs Prepared City and review household vs depth changes."),
    ("lock", "6. Click LOCK PROTECTION PLAN & RUN STORM once your ₹120L preparations are ready."),
    ("storm", "7. Press Start Storm [Space], monitor flood progression, and inspect View Results."),
)

INTERVENTION_COSTS_LAKHS: dict[str, int] = {
    "clean_drains": 8,
    "build_retention_pond": 18,
    "raise_road": 12,
    "relocate_residents": 15,
}


@dataclass(frozen=True)
class StageGuidance:
    stage_number: int
    stage_title: str
    objective: str
    next_action: str
    shortcut_hint: str
    locked_or_active_storm: bool


def get_commissioner_stage_guidance(
    city_state: CityState,
    current_screen_id: str,
    *,
    storm_is_running: bool = False,
    storm_is_complete: bool = False,
    active_placement_name: Optional[str] = None,
    active_placement_cost: Optional[int] = None,
    inspected_tile_manually: bool = False,
    visited_intelligence: bool = False,
    visited_what_if: bool = False,
) -> StageGuidance:
    """Return authoritative state-driven guidance across all 7 gameplay stages."""
    ledger = city_state.get_protection_ledger()
    spent = int(ledger["total_spent_lakhs"])
    rem = int(ledger["remaining_budget_lakhs"])
    deployed = int(ledger["total_interventions"])
    rain = float(city_state.rainfall_mm)

    if storm_is_complete or current_screen_id == SCREEN_RESULTS:
        return StageGuidance(
            stage_number=7,
            stage_title="Review the Flood Impact",
            objective=f"Evaluate {rain:.0f} mm storm results (₹{spent}L spent, ₹{rem}L unspent).",
            next_action="Inspect households protected vs flooded homes, then Retry Mission or advance to Next Mission.",
            shortcut_hint="Results: Compare protection vs physical flooding",
            locked_or_active_storm=True,
        )

    if storm_is_running:
        return StageGuidance(
            stage_number=6,
            stage_title="Run the Monsoon",
            objective=f"Monitoring live {rain:.0f} mm storm across North, Central, and South districts.",
            next_action="Watch flooded roads/homes telemetry until Step 12/12 finishes, then open View Results.",
            shortcut_hint="[Space] Pause/Resume • Wheel/+/- Zoom",
            locked_or_active_storm=True,
        )

    if ledger["plan_locked"]:
        return StageGuidance(
            stage_number=6,
            stage_title="Run the Monsoon",
            objective=f"Protection plan locked ({deployed} action(s), ₹{spent}L spent). Plan edits are disabled.",
            next_action=(
                "Press Start Storm [Space] to run the 12-step numerical flood simulation."
                if current_screen_id == SCREEN_STORM
                else "Open Storm Sim in the top bar and press Start Storm to simulate the monsoon."
            ),
            shortcut_hint="Storm Sim -> [Space] Start Storm",
            locked_or_active_storm=True,
        )

    if current_screen_id == SCREEN_STORM:
        return StageGuidance(
            stage_number=5,
            stage_title="Ready for Storm Execution",
            objective=f"{rain:.0f} mm forecast • ₹{spent}L spent • ₹{rem}L remaining.",
            next_action="Press Start Storm [Space] (auto-locks campaign plan) or return to City Prep / What-If first.",
            shortcut_hint="[Space] Start Storm • Top Bar switches screens",
            locked_or_active_storm=False,
        )

    if deployed > 0 and (visited_what_if or current_screen_id == SCREEN_WHAT_IF):
        return StageGuidance(
            stage_number=5,
            stage_title="Lock the Protection Plan",
            objective=f"{deployed} intervention(s) ready • ₹{spent}L spent • ₹{rem}L left.",
            next_action="Review metrics in What-If, add any final upgrades in City Prep, then click LOCK PROTECTION PLAN & RUN STORM.",
            shortcut_hint="City Prep -> LOCK PROTECTION PLAN & RUN STORM",
            locked_or_active_storm=False,
        )

    if deployed > 0:
        return StageGuidance(
            stage_number=4,
            stage_title="Compare Original & Prepared City",
            objective=f"{deployed} deployed (₹{spent}L spent, ₹{rem}L remaining). Protect more homes or verify deltas.",
            next_action="Click What-If in the top bar to verify simulator & household differences against baseline.",
            shortcut_hint="Top Bar: What-If • [1]-[4] Place another card",
            locked_or_active_storm=False,
        )

    if active_placement_name is not None:
        cost_txt = f"₹{active_placement_cost}L" if active_placement_cost is not None else ""
        return StageGuidance(
            stage_number=3,
            stage_title="Select a Legal Target Tile",
            objective=f"Placing {active_placement_name} ({cost_txt}) from ₹{rem}L remaining budget.",
            next_action="Click any green highlighted tile on the map, inspect condition, and Confirm Deployment.",
            shortcut_hint="Click Green Tile • [Esc] Cancel Placement",
            locked_or_active_storm=False,
        )

    if visited_intelligence or current_screen_id == SCREEN_INTELLIGENCE:
        return StageGuidance(
            stage_number=3,
            stage_title="Select Protection Interventions",
            objective=f"Allocate ₹{rem}L (of ₹{city_state.initial_budget_lakhs}L) across drains, ponds, roads, and evacuation.",
            next_action=(
                "Return to City Prep and select an intervention card ([1]-[4]) to highlight eligible targets."
                if current_screen_id != SCREEN_PREPARATION
                else "Click an intervention card ([1]-[4]) -> click a highlighted map tile -> Confirm."
            ),
            shortcut_hint="[1] Drain ₹8L • [2] Pond ₹18L • [3] Road ₹12L • [4] Reloc ₹15L",
            locked_or_active_storm=False,
        )

    if inspected_tile_manually:
        return StageGuidance(
            stage_number=2,
            stage_title="Analyse Flood Risks",
            objective=f"Inspect predicted {rain:.0f} mm water depths before spending ₹{rem}L.",
            next_action="Click AI Intelligence in the top bar to see high-risk hotspots and district exposure.",
            shortcut_hint="Top Bar: AI Intelligence • [G] Toggle Grid",
            locked_or_active_storm=False,
        )

    return StageGuidance(
        stage_number=1,
        stage_title="Inspect Navapur",
        objective=f"Prepare Navapur for a {rain:.0f} mm storm with ₹{rem}L budget.",
        next_action="Click any map tile (or press Arrow keys) to inspect elevation, drain clogs, and exposed homes.",
        shortcut_hint="Click Tile / Arrows • Wheel/+/- Zoom • [H] Briefing",
        locked_or_active_storm=False,
    )


def explain_tile_for_intervention(
    tile: Optional[TileState],
    spec_id: str,
    spec_cost_lakhs: int,
    budget_lakhs: int,
) -> list[str]:
    """Return 2-3 concise, strictly factual lines explaining why a tile/intervention behaves as it does."""
    if tile is None:
        return [
            "No tile selected yet. Click any tile on the city map or press Keys 1–4 to highlight legal plots.",
        ]

    lines: list[str] = []
    if spec_id == "clean_drains":
        lines.append("Why drainage matters: clogged drains slow stormwater discharge across nearby blocks.")
        if tile.tile_type == "drainage" and tile.drain_clogged:
            lines.append(
                f"Eligible: Tile ({tile.row},{tile.col}) is a clogged drain ({int(round(tile.drainage_capacity * 100))}% cap) -> clears to 92% for ₹{spec_cost_lakhs}L."
            )
        elif tile.tile_type == "drainage":
            lines.append(f"Not needed: Drainage tile ({tile.row},{tile.col}) is already clean ({int(round(tile.drainage_capacity * 100))}% cap).")
        else:
            lines.append(f"Ineligible: Tile ({tile.row},{tile.col}) is {tile.display_type}; Clean Drains requires a clogged Drainage tile.")
    elif spec_id == "build_retention_pond":
        lines.append("Retention ponds store excess runoff on-site, which may ease spillover nearby.")
        if tile.has_retention_pond:
            lines.append(f"Unavailable: Tile ({tile.row},{tile.col}) already contains a Retention Pond.")
        elif tile.tile_type in ("empty", "park"):
            lines.append(
                f"Eligible: {tile.display_type} ({tile.row},{tile.col}) at {tile.elevation_m:.2f}m can convert to a pond (96% absorption) for ₹{spec_cost_lakhs}L."
            )
        else:
            lines.append(f"Ineligible: Tile ({tile.row},{tile.col}) is {tile.display_type}; Retention Ponds require Empty Plot or Park tiles.")
    elif spec_id == "raise_road":
        lines.append("Raising roadbeds (+0.90 m) helps keep priority transit routes above floodwater.")
        if tile.tile_type == "road" and not tile.road_raised:
            lines.append(
                f"Eligible: Road ({tile.row},{tile.col}) at {tile.elevation_m:.2f}m elevates to {tile.elevation_m + 0.90:.2f}m (+15% drainage cap) for ₹{spec_cost_lakhs}L."
            )
        elif tile.tile_type == "road":
            lines.append(f"Already upgraded: Road ({tile.row},{tile.col}) is already elevated to {tile.elevation_m:.2f}m.")
        else:
            lines.append(f"Ineligible: Tile ({tile.row},{tile.col}) is {tile.display_type}; Raise Road applies only to Road tiles.")
    elif spec_id == "relocate_residents":
        lines.append("Evacuation protects residents immediately, without reducing physical water depth on the plot.")
        if tile.tile_type == "residential" and not tile.residents_relocated:
            lines.append(
                f"Eligible: Residential ({tile.row},{tile.col}) houses {tile.households} homes ({tile.population} ppl); evacuating removes them from hazard exposure for ₹{spec_cost_lakhs}L."
            )
        elif tile.tile_type == "residential":
            lines.append(f"Already evacuated: Residents on ({tile.row},{tile.col}) ({tile.households} homes) were already relocated.")
        else:
            lines.append(f"Ineligible: Tile ({tile.row},{tile.col}) is {tile.display_type}; Relocate Residents requires an occupied Residential tile.")

    if budget_lakhs < spec_cost_lakhs:
        lines.append(f"Budget warning: Remaining ₹{budget_lakhs}L is below the ₹{spec_cost_lakhs}L cost.")
    return lines


def explain_investment_efficiency(
    cost_lakhs: int,
    additional_households_protected: int,
) -> str:
    """Return an honest, simulator-based comparison label without guaranteed-return claims."""
    if additional_households_protected > 0:
        eff = float(cost_lakhs) / float(additional_households_protected)
        return f"₹{eff:.2f}L per additional household protected (simulator comparison metric)"
    return "No measurable household protection found at current rainfall (comparison metric)"


def explain_model_mode(mode_id: str) -> tuple[str, str]:
    """Return plain-language title and non-inflated explanation for each AI/Simulator mode."""
    if mode_id == "v2_1_general":
        return (
            "General CNN V2.1 — Advisory AI",
            "Multi-city ONNX neural forecast (advisory only; storm & medals use Numerical Simulator).",
        )
    if mode_id == "v2_2_navapur":
        return (
            "Navapur CNN V2.2 — Advisory AI",
            "Navapur-tuned ONNX neural forecast (advisory only; storm & medals use Numerical Simulator).",
        )
    return (
        "Numerical Simulator — Authoritative Physics",
        "Official 12-step solver computing water spread, interventions, and campaign results.",
    )


def explain_what_if_outcomes(comp: dict[str, Any], city_state: CityState) -> list[str]:
    """Explain baseline vs prepared What-If differences honestly using real computed numbers."""
    if not isinstance(comp, dict) or not comp.get("available"):
        return ["Prediction comparison unavailable; check model/simulator availability before locking your plan."]

    lines: list[str] = []
    spent = int(comp.get("budget_spent_lakhs", 0))
    rem = int(city_state.budget_lakhs)
    summary = comp.get("intervention_summary", {})
    reloc_count = int(summary.get("relocate_residents", 0))
    d_delta = float(comp.get("mean_depth_delta_m", 0.0))
    hh_delta = int(comp.get("households_delta", 0))

    relocated_homes = sum(
        t.households for row in city_state.grid for t in row
        if t.tile_type == "residential" and t.residents_relocated
    )

    if spent == 0:
        lines.append(f"No interventions deployed yet (₹{rem}L available). Original and Prepared cities are identical.")
        return lines

    if reloc_count > 0 and abs(d_delta) < 0.005:
        lines.append(
            f"Household exposure dropped by {hh_delta} (via {relocated_homes} relocated homes), while physical water depth stayed near {comp.get('prepared_mean_depth_m', 0.0):.2f}m because relocation moves residents, not floodwater."
        )
    elif hh_delta > 0 or d_delta > 0.002:
        lines.append(
            f"Physical depth changed by {-d_delta:+.2f}m mean and affected households changed by {-hh_delta:+d} (including {relocated_homes} relocated home(s)) after spending ₹{spent}L."
        )
    else:
        lines.append(
            f"Spent ₹{spent}L across {comp.get('interventions_performed', 0)} action(s), with no measurable reduction yet at {city_state.rainfall_mm:.0f} mm. Budget spending does not guarantee flood reduction if storm volume exceeds local capacity."
        )
    return lines


def build_storm_instructions(
    city_state: CityState,
    sim_data: Optional[dict[str, Any]],
    is_running: bool,
    is_complete: bool,
    live_summary: dict[str, Any],
) -> tuple[str, str]:
    """Return concise pre-storm, in-storm, or post-storm status title & explanation."""
    ledger = city_state.get_protection_ledger()
    rain = city_state.rainfall_mm
    spent = ledger["total_spent_lakhs"]
    rem = ledger["remaining_budget_lakhs"]

    if is_complete:
        flooded = int(live_summary.get("flooded_tiles", 0))
        roads = int(live_summary.get("flooded_roads", 0))
        hh = int(live_summary.get("households_affected", 0))
        return (
            "Monsoon Complete — Review Impact",
            f"Final outcome: {flooded} flooded land tiles, {roads} flooded roads, {hh:,} households affected. Click View Results.",
        )

    if is_running:
        return (
            "Simulating 3-Hour Monsoon Progression",
            f"Water spreads downhill from headwaters toward Central/South basins ({rain:.0f} mm). Press [Space] to pause/resume.",
        )

    if sim_data is not None:
        return (
            "Storm Paused",
            "Telemetry is frozen at current step. Press [Space] or Resume to continue progression, or Restart Storm.",
        )

    return (
        f"Ready: {rain:.0f} mm Storm • Spent ₹{spent}L • ₹{rem}L Left",
        "Press Start Storm [Space] to run the 12-step physics engine (campaign plans lock automatically once started).",
    )


class GuidedSessionTracker:
    """Optional, skippable, replayable first-session guidance helper (zero CityState mutation)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled: bool = enabled
        self.skipped: bool = False
        self.completed: bool = False
        self.current_index: int = 0
        self.milestones_seen: set[str] = set()

    def skip(self) -> None:
        self.skipped = True
        self.enabled = False

    def replay(self) -> None:
        self.skipped = False
        self.completed = False
        self.enabled = True
        self.current_index = 0
        self.milestones_seen.clear()

    def sync_from_state(
        self,
        *,
        inspected: bool,
        visited_intel: bool,
        in_placement: bool,
        deployed_count: int,
        visited_what_if: bool,
        plan_locked: bool,
        storm_complete: bool,
    ) -> None:
        if inspected:
            self.milestones_seen.add("inspect")
        if visited_intel:
            self.milestones_seen.add("risks")
        if in_placement or deployed_count > 0:
            self.milestones_seen.add("select_card")
        if deployed_count > 0:
            self.milestones_seen.add("deploy")
        if visited_what_if:
            self.milestones_seen.add("what_if")
        if plan_locked:
            self.milestones_seen.add("lock")
        if storm_complete:
            self.milestones_seen.add("storm")

        keys = [k for k, _ in GUIDED_MILESTONES]
        idx = 0
        while idx < len(keys) and keys[idx] in self.milestones_seen:
            idx += 1
        if idx >= len(keys):
            self.completed = True
            self.current_index = len(keys) - 1
        else:
            self.current_index = idx

    def current_tip(self) -> tuple[str, str]:
        if self.completed:
            return ("done", "Guided tour complete! Inspect Results or replay anytime via Replay Guide.")
        return GUIDED_MILESTONES[self.current_index]
