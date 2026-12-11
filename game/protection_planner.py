"""Phase 5.0 Intelligent Protection Planner: Risk Overlays & Isolated Counterfactual Previews.

Provides:
1. Isolated CityState cloning + deterministic 12-step Numerical Simulator caching
   (never mutates live CityState, never deducts budget, never accumulates floodwater,
   and never substitutes CNN forecasts for official counterfactual impact numbers).
2. Selectable City Risk Analysis Overlays grounded in CityState + simulator outputs:
   - Flood depth risk (`flood_depth`)
   - Household exposure (`household_exposure`)
   - Clogged drainage (`clogged_drainage`)
   - Road vulnerability (`road_vulnerability`)
   - Intervention eligibility (`intervention_eligibility`)
3. Pre-deployment counterfactual impact preview with explicit relocation vs physical
   depth accounting and honest Investment Efficiency comparison metrics.
4. Up-to-3 eligible candidate location comparison using real simulator counterfactuals.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from typing import Any, Optional
import numpy as np

from game.game_state import CityState, TileState
from game.interventions_ui import (
    InterventionSpec,
    apply_tile_intervention,
    validate_intervention,
)
from game.settings import COLORS
from simulation.flood_engine import (
    DEEP_FLOOD_THRESHOLD_M,
    DRY_DEPTH_THRESHOLD_M,
    FLOOD_THRESHOLD_M,
    run_flood_simulation,
)

OVERLAY_NONE = "none"
OVERLAY_FLOOD_DEPTH = "flood_depth"
OVERLAY_HOUSEHOLD_EXPOSURE = "household_exposure"
OVERLAY_CLOGGED_DRAINAGE = "clogged_drainage"
OVERLAY_ROAD_VULNERABILITY = "road_vulnerability"
OVERLAY_INTERVENTION_ELIGIBILITY = "intervention_eligibility"

RISK_OVERLAY_MODES: tuple[tuple[str, str, str], ...] = (
    (OVERLAY_NONE, "Off", "Clean City View"),
    (OVERLAY_FLOOD_DEPTH, "Flood Depth", "Flood Depth Risk (12-Step Simulator)"),
    (OVERLAY_HOUSEHOLD_EXPOSURE, "Exposure", "Household Exposure (Simulator + Occupied Homes)"),
    (OVERLAY_CLOGGED_DRAINAGE, "Drainage", "Clogged Drainage & Capacity Deficit"),
    (OVERLAY_ROAD_VULNERABILITY, "Roads", "Road Corridor Flood Vulnerability"),
    (OVERLAY_INTERVENTION_ELIGIBILITY, "Eligibility", "Intervention Placement Eligibility"),
)

VALID_OVERLAY_IDS: frozenset[str] = frozenset(item[0] for item in RISK_OVERLAY_MODES)


def clone_city_state_isolated(city_state: CityState) -> CityState:
    """Create a completely isolated deep copy of `CityState` with cleared transient water depths."""
    cloned = CityState()
    cloned.load_from_dict(deepcopy(city_state.to_dict()))
    cloned.reset_water_depths()
    return cloned


def _state_sim_fingerprint(city_state: CityState) -> tuple[Any, ...]:
    """Deterministic key capturing physical city properties and rainfall relevant to flooding."""
    return (
        int(city_state.grid_size),
        round(float(city_state.rainfall_mm), 4),
        tuple(
            (
                t.tile_type,
                round(float(t.elevation_m), 4),
                round(float(t.drainage_capacity), 4),
                bool(t.drain_clogged),
                bool(t.road_raised),
                bool(t.has_retention_pond),
                bool(t.residents_relocated),
            )
            for row in city_state.grid
            for t in row
        ),
    )


class PlannerSimulatorCache:
    """Bounded LRU cache for deterministic 12-step simulator evaluations on isolated states."""

    def __init__(self, maxsize: int = 96) -> None:
        self.maxsize = max(8, int(maxsize))
        self._store: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def run_isolated(self, city_state: CityState, steps: int = 12) -> dict[str, Any]:
        """Run or retrieve 12-step simulation on an isolated clone without mutating `city_state`."""
        key = (_state_sim_fingerprint(city_state), int(steps))
        cached = self._store.get(key)
        if cached is not None:
            self._store.move_to_end(key)
            self.hits += 1
            return cached

        isolated = clone_city_state_isolated(city_state)
        sim_out = run_flood_simulation(
            isolated,
            rainfall_mm=float(isolated.rainfall_mm),
            steps=steps,
        )
        # Store read-only copy of depth grid and summary so cache hits remain pure
        final_depth = np.asarray(sim_out["final_depth_grid_m"], dtype=np.float32).copy()
        final_depth.setflags(write=False)
        entry = {
            "source": str(sim_out.get("source", "NUMERICAL_SIMULATOR_V1")),
            "is_demo": bool(sim_out.get("is_demo", False)),
            "rainfall_mm": float(isolated.rainfall_mm),
            "steps": int(steps),
            "final_depth_grid_m": final_depth,
            "summary": deepcopy(sim_out["summary"]),
        }
        self._store[key] = entry
        if len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        self.misses += 1
        return entry


_DEFAULT_PLANNER_CACHE = PlannerSimulatorCache(maxsize=96)


def get_planner_cache() -> PlannerSimulatorCache:
    """Return shared bounded LRU cache used by City Risk Overlays and Counterfactual Previews."""
    return _DEFAULT_PLANNER_CACHE


def _mean_and_peak_land_depth(city_state: CityState, depth_grid: np.ndarray) -> tuple[float, float]:
    depths = [
        float(depth_grid[r, c])
        for r in range(city_state.grid_size)
        for c in range(city_state.grid_size)
        if city_state.grid[r][c].tile_type != "water"
    ]
    if not depths:
        return 0.0, 0.0
    return round(float(sum(depths) / len(depths)), 3), round(float(max(depths)), 3)


def compute_risk_overlay_data(
    city_state: CityState,
    overlay_mode: str,
    *,
    active_spec: Optional[InterventionSpec] = None,
    all_specs: Optional[list[InterventionSpec]] = None,
    cache: Optional[PlannerSimulatorCache] = None,
) -> dict[str, Any]:
    """Build `(15, 15)` overlay matrix, legend items, and factual summary for `overlay_mode`.

    Masked non-applicable tiles use `-1.0` so sparse overlays (`household_exposure`,
    `clogged_drainage`, `road_vulnerability`) highlight target infrastructure without
    tinting unrelated tiles.
    """
    mode = overlay_mode if overlay_mode in VALID_OVERLAY_IDS else OVERLAY_NONE
    label = next((item[2] for item in RISK_OVERLAY_MODES if item[0] == mode), "Clean City View")
    n = city_state.grid_size

    if mode == OVERLAY_NONE:
        return {
            "mode": OVERLAY_NONE,
            "label": label,
            "heatmap_matrix": None,
            "placement_eligibility": None,
            "legend": [],
            "stats_line": "Clean city view (select an overlay pill above to inspect risk factors).",
            "source": "NONE",
        }

    if mode == OVERLAY_INTERVENTION_ELIGIBILITY:
        elig_map: dict[tuple[int, int], bool] = {}
        mat = np.full((n, n), -1.0, dtype=np.float32)
        eligible_cnt = 0
        if active_spec is not None:
            for r in range(n):
                for c in range(n):
                    ok, _ = validate_intervention(city_state, city_state.grid[r][c], active_spec)
                    elig_map[(r, c)] = bool(ok)
                    if ok:
                        eligible_cnt += 1
                        mat[r, c] = 0.25
            stats = (
                f"{active_spec.name} (₹{active_spec.cost_lakhs}L): "
                f"{eligible_cnt} eligible target(s) highlighted."
            )
        else:
            specs = all_specs or []
            for r in range(n):
                for c in range(n):
                    tile = city_state.grid[r][c]
                    ok_any = any(validate_intervention(city_state, tile, sp)[0] for sp in specs)
                    elig_map[(r, c)] = ok_any
                    if ok_any:
                        eligible_cnt += 1
                        mat[r, c] = 0.25
            stats = f"{eligible_cnt} tiles currently eligible across affordable interventions."
        return {
            "mode": OVERLAY_INTERVENTION_ELIGIBILITY,
            "label": label,
            "heatmap_matrix": None,
            "placement_eligibility": elig_map,
            "legend": [
                ("Eligible Target", COLORS.ACCENT_GREEN_BRIGHT),
                ("Unavailable / Locked", COLORS.TEXT_MUTED),
            ],
            "stats_line": stats,
            "source": "CITY_STATE_RULES",
        }

    sim_cache = cache or _DEFAULT_PLANNER_CACHE
    sim_res = sim_cache.run_isolated(city_state, steps=12)
    depth_grid: np.ndarray = sim_res["final_depth_grid_m"]
    summary: dict[str, Any] = sim_res["summary"]

    mat = np.full((n, n), -1.0, dtype=np.float32)

    if mode == OVERLAY_FLOOD_DEPTH:
        for r in range(n):
            for c in range(n):
                t = city_state.grid[r][c]
                if t.tile_type == "water":
                    mat[r, c] = 0.0
                else:
                    d = float(depth_grid[r, c])
                    if d < DRY_DEPTH_THRESHOLD_M:
                        mat[r, c] = 0.10
                    elif d < FLOOD_THRESHOLD_M:
                        mat[r, c] = 0.25 + (d - DRY_DEPTH_THRESHOLD_M) / max(0.01, FLOOD_THRESHOLD_M - DRY_DEPTH_THRESHOLD_M) * 0.20
                    else:
                        mat[r, c] = min(1.0, 0.50 + (d - FLOOD_THRESHOLD_M) / 0.70 * 0.50)
        mean_d, peak_d = _mean_and_peak_land_depth(city_state, depth_grid)
        return {
            "mode": OVERLAY_FLOOD_DEPTH,
            "label": label,
            "heatmap_matrix": mat,
            "placement_eligibility": None,
            "legend": [
                ("Dry (<0.12m)", COLORS.ACCENT_GREEN),
                ("Moderate (0.12–0.45m)", COLORS.WARNING),
                ("Flooded (>=0.45m)", COLORS.DANGER),
            ],
            "stats_line": (
                f"Simulator {city_state.rainfall_mm:.0f} mm: {summary['flooded_tiles']} flooded tiles • "
                f"Mean {mean_d:.2f}m / Peak {peak_d:.2f}m"
            ),
            "source": sim_res["source"],
        }

    if mode == OVERLAY_HOUSEHOLD_EXPOSURE:
        exposed_tiles = 0
        total_exposed_hh = 0
        evacuated_hh = 0
        max_hh = max(
            (t.households for row in city_state.grid for t in row if t.tile_type == "residential"),
            default=1,
        )
        for r in range(n):
            for c in range(n):
                t = city_state.grid[r][c]
                if t.tile_type != "residential":
                    continue
                if t.residents_relocated:
                    evacuated_hh += t.households
                    mat[r, c] = 0.15  # Safely evacuated
                    continue
                d = float(depth_grid[r, c])
                hh_factor = float(t.households) / float(max(1, max_hh))
                if d >= FLOOD_THRESHOLD_M:
                    exposed_tiles += 1
                    total_exposed_hh += t.households
                    mat[r, c] = min(1.0, 0.68 + 0.32 * hh_factor)
                elif d >= DRY_DEPTH_THRESHOLD_M:
                    mat[r, c] = 0.42 + 0.18 * hh_factor
                else:
                    mat[r, c] = 0.12
        return {
            "mode": OVERLAY_HOUSEHOLD_EXPOSURE,
            "label": label,
            "heatmap_matrix": mat,
            "placement_eligibility": None,
            "legend": [
                ("Safe / Evacuated", COLORS.ACCENT_GREEN),
                ("Near Threshold", COLORS.WARNING),
                ("Flooded Occupied Homes", COLORS.DANGER),
            ],
            "stats_line": (
                f"Occupied Homes at >=0.45m: {total_exposed_hh:,} ({exposed_tiles} blocks) • "
                f"Relocated: {evacuated_hh:,}"
            ),
            "source": sim_res["source"],
        }

    if mode == OVERLAY_CLOGGED_DRAINAGE:
        clogged_cnt = 0
        clean_cnt = 0
        pond_cnt = 0
        for r in range(n):
            for c in range(n):
                t = city_state.grid[r][c]
                if t.has_retention_pond:
                    pond_cnt += 1
                    mat[r, c] = 0.15
                elif t.tile_type == "drainage":
                    if t.drain_clogged:
                        clogged_cnt += 1
                        mat[r, c] = 0.90
                    else:
                        clean_cnt += 1
                        mat[r, c] = 0.18
        return {
            "mode": OVERLAY_CLOGGED_DRAINAGE,
            "label": label,
            "heatmap_matrix": mat,
            "placement_eligibility": None,
            "legend": [
                ("Clean Drain / Pond", COLORS.ACCENT_GREEN),
                ("Clogged Drain (<=40% cap)", COLORS.DANGER),
            ],
            "stats_line": (
                f"Clogged Drains: {clogged_cnt} • Clean Drains: {clean_cnt} • Retention Ponds: {pond_cnt}"
            ),
            "source": "CITY_STATE+SIMULATOR",
        }

    # OVERLAY_ROAD_VULNERABILITY
    flooded_roads = 0
    watch_roads = 0
    raised_roads = 0
    for r in range(n):
        for c in range(n):
            t = city_state.grid[r][c]
            if t.tile_type != "road":
                continue
            d = float(depth_grid[r, c])
            if t.road_raised:
                raised_roads += 1
                mat[r, c] = 0.92 if d >= DEEP_FLOOD_THRESHOLD_M else 0.18
            elif d >= FLOOD_THRESHOLD_M:
                flooded_roads += 1
                mat[r, c] = min(1.0, 0.72 + (d - FLOOD_THRESHOLD_M) * 0.4)
            elif d >= DRY_DEPTH_THRESHOLD_M:
                watch_roads += 1
                mat[r, c] = 0.48
            else:
                mat[r, c] = 0.16
    return {
        "mode": OVERLAY_ROAD_VULNERABILITY,
        "label": label,
        "heatmap_matrix": mat,
        "placement_eligibility": None,
        "legend": [
            ("Passable / Raised", COLORS.ACCENT_GREEN),
            ("Shallow Watch (0.12–0.45m)", COLORS.WARNING),
            ("Submerged Corridor (>=0.45m)", COLORS.DANGER),
        ],
        "stats_line": (
            f"Flooded Roads (>=0.45m): {flooded_roads} • Wet Watch: {watch_roads} • Raised Corridors: {raised_roads}"
        ),
        "source": sim_res["source"],
    }


def evaluate_intervention_counterfactual(
    city_state: CityState,
    row: int,
    col: int,
    spec: InterventionSpec,
    *,
    cache: Optional[PlannerSimulatorCache] = None,
) -> dict[str, Any]:
    """Run an isolated counterfactual A/B comparison for placing `spec` at `(row, col)`.

    Never mutates `city_state`, never deducts budget, and uses the authoritative
    12-step Numerical Simulator for both State A (current) and State B (with fix).
    """
    tile = city_state.get_tile(row, col)
    valid, reason = validate_intervention(city_state, tile, spec)
    if not valid or tile is None:
        return {
            "valid": False,
            "reason": reason,
            "row": int(row),
            "col": int(col),
            "district": tile.district_id if tile is not None else "",
            "intervention_id": spec.id,
            "intervention_name": spec.name,
            "cost_lakhs": int(spec.cost_lakhs),
        }

    sim_cache = cache or _DEFAULT_PLANNER_CACHE
    sim_a = sim_cache.run_isolated(city_state, steps=12)

    proposed_city = clone_city_state_isolated(city_state)
    applied_ok, apply_msg = apply_tile_intervention(proposed_city, row, col, spec)
    if not applied_ok:
        return {
            "valid": False,
            "reason": apply_msg,
            "row": int(row),
            "col": int(col),
            "district": tile.district_id,
            "intervention_id": spec.id,
            "intervention_name": spec.name,
            "cost_lakhs": int(spec.cost_lakhs),
        }
    sim_b = sim_cache.run_isolated(proposed_city, steps=12)

    sum_a = sim_a["summary"]
    sum_b = sim_b["summary"]
    grid_a = sim_a["final_depth_grid_m"]
    grid_b = sim_b["final_depth_grid_m"]

    mean_a, peak_a = _mean_and_peak_land_depth(city_state, grid_a)
    mean_b, peak_b = _mean_and_peak_land_depth(proposed_city, grid_b)

    cur_hh = int(sum_a["households_affected"])
    proj_hh = int(sum_b["households_affected"])
    hh_protected = cur_hh - proj_hh

    cur_homes = int(sum_a["flooded_buildings"])
    proj_homes = int(sum_b["flooded_buildings"])
    cur_roads = int(sum_a["flooded_roads"])
    proj_roads = int(sum_b["flooded_roads"])
    cur_tiles = int(sum_a["flooded_tiles"])
    proj_tiles = int(sum_b["flooded_tiles"])

    mean_red = round(mean_a - mean_b, 3)
    peak_red = round(peak_a - peak_b, 3)
    tiles_red = cur_tiles - proj_tiles
    roads_red = cur_roads - proj_roads

    is_relocation = spec.id == "relocate_residents"
    hh_relocated = int(tile.households) if is_relocation else 0
    ppl_relocated = int(tile.population) if is_relocation else 0

    budget_before = int(city_state.budget_lakhs)
    budget_after = budget_before - int(spec.cost_lakhs)

    if hh_protected > 0:
        eff_val: Optional[float] = round(float(spec.cost_lakhs) / float(hh_protected), 2)
        eff_label = f"₹{eff_val:.2f}L / home protected (comparison metric)"
    else:
        eff_val = None
        eff_label = "No measurable household exposure reduction at this rainfall"

    has_phys_reduction = (
        tiles_red > 0
        or roads_red > 0
        or mean_red >= 0.005
        or peak_red >= 0.01
    )
    has_benefit = hh_protected > 0 or has_phys_reduction

    if is_relocation:
        if hh_protected > 0:
            summary_note = (
                f"Evacuates {hh_relocated} homes ({ppl_relocated} ppl); exposure drops by {hh_protected} "
                f"while physical water depth changes by {mean_b - mean_a:+.2f}m mean (evacuation does not lower floodwater)."
            )
        else:
            summary_note = (
                f"Evacuates {hh_relocated} homes ({ppl_relocated} ppl), though plot ({row},{col}) depth "
                f"({float(grid_a[row, col]):.2f}m) is below the 0.45m flood threshold at {city_state.rainfall_mm:.0f}mm."
            )
    elif has_benefit:
        parts: list[str] = []
        if hh_protected > 0:
            parts.append(f"-{hh_protected} exposed homes")
        if tiles_red != 0:
            parts.append(f"{-tiles_red:+d} flooded tiles")
        if roads_red != 0:
            parts.append(f"{-roads_red:+d} flooded roads")
        if abs(mean_red) >= 0.005:
            parts.append(f"{-mean_red:+.2f}m mean depth")
        summary_note = f"12-step simulator delta: {', '.join(parts)}."
    else:
        summary_note = (
            f"No measurable flood or household change at ({row},{col}) under {city_state.rainfall_mm:.0f} mm storm."
        )

    return {
        "valid": True,
        "reason": "Evaluated with 12-step Numerical Simulator",
        "source": sim_b["source"],
        "is_demo": bool(sim_b["is_demo"]),
        "rainfall_mm": float(city_state.rainfall_mm),
        "row": int(row),
        "col": int(col),
        "district": tile.district_id,
        "tile_type": tile.display_type,
        "tile_depth_before_m": round(float(grid_a[row, col]), 3),
        "tile_depth_after_m": round(float(grid_b[row, col]), 3),
        "intervention_id": spec.id,
        "intervention_name": spec.name,
        "cost_lakhs": int(spec.cost_lakhs),
        "budget_before_lakhs": budget_before,
        "budget_remaining_lakhs": budget_after,
        "current_affected_households": cur_hh,
        "projected_affected_households": proj_hh,
        "projected_households_protected": hh_protected,
        "current_flooded_homes": cur_homes,
        "projected_flooded_homes": proj_homes,
        "current_flooded_roads": cur_roads,
        "projected_flooded_roads": proj_roads,
        "roads_reduced": roads_red,
        "current_flooded_tiles": cur_tiles,
        "projected_flooded_tiles": proj_tiles,
        "tiles_reduced": tiles_red,
        "current_mean_depth_m": mean_a,
        "projected_mean_depth_m": mean_b,
        "mean_depth_reduction_m": mean_red,
        "current_peak_depth_m": peak_a,
        "projected_peak_depth_m": peak_b,
        "peak_depth_reduction_m": peak_red,
        "is_relocation": is_relocation,
        "households_relocated": hh_relocated,
        "people_relocated": ppl_relocated,
        "efficiency_lakhs_per_household": eff_val,
        "efficiency_label": eff_label,
        "has_measurable_benefit": has_benefit,
        "has_physical_reduction": has_phys_reduction,
        "summary_note": summary_note,
    }


def _candidate_rank_key(ev: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(ev.get("projected_households_protected", 0)),
        float(ev.get("tiles_reduced", 0) + ev.get("roads_reduced", 0)),
        float(ev.get("mean_depth_reduction_m", 0.0)),
        float(ev.get("peak_depth_reduction_m", 0.0)),
    )


def compare_candidate_locations(
    city_state: CityState,
    locations: list[tuple[int, int]],
    spec: InterventionSpec,
    *,
    max_locations: int = 3,
    cache: Optional[PlannerSimulatorCache] = None,
) -> dict[str, Any]:
    """Compare up to `max_locations` (default 3) candidate coordinates via real counterfactuals."""
    deduped: list[tuple[int, int]] = []
    for coord in locations:
        pair = (int(coord[0]), int(coord[1]))
        if pair not in deduped:
            deduped.append(pair)
        if len(deduped) >= max_locations:
            break

    evaluations: list[dict[str, Any]] = [
        evaluate_intervention_counterfactual(city_state, r, c, spec, cache=cache)
        for r, c in deduped
    ]

    best_idx: Optional[int] = None
    best_key: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    for idx, ev in enumerate(evaluations):
        if not ev.get("valid") or not ev.get("has_measurable_benefit"):
            continue
        k = _candidate_rank_key(ev)
        if best_idx is None or k > best_key:
            best_idx = idx
            best_key = k

    for idx, ev in enumerate(evaluations):
        ev["is_best"] = (idx == best_idx)

    if best_idx is not None:
        winner = evaluations[best_idx]
        headline = (
            f"Best simulator outcome: ({winner['row']},{winner['col']}) [{winner['district']}] — "
            f"+{winner['projected_households_protected']} homes protected, "
            f"{winner['mean_depth_reduction_m']:+.3f}m depth delta."
        )
    elif evaluations:
        headline = (
            f"No measurable reduction across {len(evaluations)} compared location(s) "
            f"at {city_state.rainfall_mm:.0f} mm."
        )
    else:
        headline = "Select up to 3 eligible tiles on the map to run counterfactual comparison."

    return {
        "intervention_id": spec.id,
        "intervention_name": spec.name,
        "cost_lakhs": int(spec.cost_lakhs),
        "rainfall_mm": float(city_state.rainfall_mm),
        "evaluations": evaluations,
        "best_index": best_idx,
        "best_location": (
            (evaluations[best_idx]["row"], evaluations[best_idx]["col"])
            if best_idx is not None
            else None
        ),
        "headline": headline,
        "source": "NUMERICAL_SIMULATOR_V1",
    }


def suggest_top_eligible_candidates(
    city_state: CityState,
    spec: InterventionSpec,
    limit: int = 3,
    *,
    cache: Optional[PlannerSimulatorCache] = None,
) -> list[tuple[int, int]]:
    """Return up to `limit` high-priority eligible coordinates using live simulator depths."""
    sim_cache = cache or _DEFAULT_PLANNER_CACHE
    sim_res = sim_cache.run_isolated(city_state, steps=12)
    depth_grid: np.ndarray = sim_res["final_depth_grid_m"]
    n = city_state.grid_size

    scored: list[tuple[tuple[float, float, int, int], tuple[int, int]]] = []
    for r in range(n):
        for c in range(n):
            tile = city_state.grid[r][c]
            ok, _ = validate_intervention(city_state, tile, spec)
            if not ok:
                continue
            local_depth = float(depth_grid[r, c])
            nbr_max = max(
                float(depth_grid[nr, nc])
                for nr in range(max(0, r - 1), min(n, r + 2))
                for nc in range(max(0, c - 1), min(n, c + 2))
            )
            exposure_hint = float(tile.households) if spec.id == "relocate_residents" else nbr_max
            scored.append(((local_depth, exposure_hint, -r, -c), (r, c)))

    scored.sort(reverse=True)
    return [coord for _, coord in scored[:max(1, int(limit))]]


def build_structured_advisor_report(
    city_state: CityState,
    active_prediction: Optional[dict[str, Any]] = None,
    *,
    model_mode: str = "simulator",
    cache: Optional[PlannerSimulatorCache] = None,
) -> dict[str, Any]:
    """Build structured advisor findings distinguishing SIMULATOR, HEURISTIC, and ADVISORY CNN."""
    sim_cache = cache or _DEFAULT_PLANNER_CACHE
    sim_res = sim_cache.run_isolated(city_state, steps=12)
    sim_grid: np.ndarray = sim_res["final_depth_grid_m"]
    sim_summary: dict[str, Any] = sim_res["summary"]
    dm_all = sim_summary.get("district_metrics", {})

    # 1. District with highest simulator-measured household exposure
    top_exp_did = "SOUTH"
    top_exp_hh = -1
    for d in city_state.districts:
        hh = int((dm_all.get(d.id) or {}).get("households_affected", 0))
        if hh > top_exp_hh:
            top_exp_hh = hh
            top_exp_did = d.id
    top_exp_name = city_state.get_district_info(top_exp_did).name.title()

    # 2. Residential blocks facing greatest simulated flood depths
    res_hotspots: list[tuple[float, int, int, int, str]] = []
    clogged_drains: list[tuple[int, int, str]] = []
    vuln_roads: list[tuple[float, int, int, str]] = []
    for row in city_state.grid:
        for t in row:
            d = float(sim_grid[t.row, t.col])
            if t.tile_type == "residential" and not t.residents_relocated:
                res_hotspots.append((d, t.households, t.row, t.col, t.district_id))
            elif t.tile_type == "drainage" and t.drain_clogged:
                clogged_drains.append((t.row, t.col, t.district_id))
            elif t.tile_type == "road" and not t.road_raised and d >= FLOOD_THRESHOLD_M:
                vuln_roads.append((d, t.row, t.col, t.district_id))

    res_hotspots.sort(reverse=True)
    vuln_roads.sort(reverse=True)

    if res_hotspots:
        d_top, hh_top, rr, rc, rdid = res_hotspots[0]
        res_phrase = f"deepest homes at ({rr},{rc}) [{rdid}] ({d_top:.2f}m, {hh_top} homes)"
    else:
        res_phrase = "no occupied homes currently flooded"

    drain_coords = ", ".join(f"({r},{c})" for r, c, _ in clogged_drains[:4])
    drain_phrase = (
        f"{len(clogged_drains)} clogged drain(s) incl. {drain_coords}"
        if clogged_drains
        else "0 clogged drains remaining"
    )
    road_coords = ", ".join(f"({r},{c})" for _, r, c, _ in vuln_roads[:3])
    road_phrase = (
        f"{len(vuln_roads)} submerged road(s) incl. {road_coords}"
        if vuln_roads
        else "0 submerged road segments"
    )

    entries: list[dict[str, str]] = [
        {
            "category": "SIMULATOR",
            "badge": "SIMULATOR-MEASURED",
            "text": (
                f"Highest household exposure: {top_exp_name} ({top_exp_hh:,} homes >=0.45m); "
                f"{res_phrase}."
            ),
        },
        {
            "category": "SIMULATOR",
            "badge": "SIMULATOR-MEASURED",
            "text": f"Infrastructure hotspots: {drain_phrase}; {road_phrase}.",
        },
    ]

    # 3. Heuristic intervention suggestions clearly separated from measured deltas
    consider: list[str] = []
    if clogged_drains:
        dr, dc, _ = clogged_drains[0]
        consider.append(f"Clean Drains at ({dr},{dc}) ₹8L")
    if res_hotspots and res_hotspots[0][0] >= FLOOD_THRESHOLD_M:
        _, _, rr, rc, _ = res_hotspots[0]
        consider.append(f"Relocate Residents at ({rr},{rc}) ₹15L")
    if vuln_roads:
        _, vr, vc, _ = vuln_roads[0]
        consider.append(f"Raise Road at ({vr},{vc}) ₹12L")
    if not consider:
        consider.append("Retention Pond ₹18L on low plots")
    entries.append(
        {
            "category": "HEURISTIC",
            "badge": "HEURISTIC SUGGESTION",
            "text": (
                f"Consider: {'; '.join(consider[:3])}. "
                f"Use City Prep 'Compare 3' to verify actual 12-step simulator benefit first."
            ),
        }
    )

    # 4. Advisory CNN prediction note (never presented as official simulator outcome)
    if model_mode != "simulator" and isinstance(active_prediction, dict):
        cnn_grid_raw = active_prediction.get("depth_grid_m")
        if cnn_grid_raw is not None:
            try:
                cnn_arr = np.asarray(cnn_grid_raw, dtype=np.float32)
                if cnn_arr.shape == (city_state.grid_size, city_state.grid_size):
                    cnn_peak = float(cnn_arr.max())
                    cnn_cnt = int((cnn_arr >= FLOOD_THRESHOLD_M).sum())
                    entries.append(
                        {
                            "category": "CNN",
                            "badge": "ADVISORY CNN ONLY",
                            "text": (
                                f"CNN advisory estimate ({active_prediction.get('source', model_mode)}): "
                                f"{cnn_cnt} flooded cells, peak {cnn_peak:.2f}m (advisory only; not official storm outcome)."
                            ),
                        }
                    )
            except (TypeError, ValueError):
                pass

    return {
        "highest_exposure_district": top_exp_did,
        "highest_exposure_households": top_exp_hh,
        "deepest_residential": res_hotspots[:3],
        "clogged_drains": clogged_drains,
        "vulnerable_roads": vuln_roads[:5],
        "entries": entries,
    }
