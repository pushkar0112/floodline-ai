"""City state, district metadata, tile model, and scenario persistence for FLOODLINE AI."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Optional
import numpy as np

from game.settings import (
    CITY_CONFIG_FILE,
    DEFAULT_BUDGET_LAKHS,
    DEFAULT_PREP_TIME_SECONDS,
    DEFAULT_RAINFALL_MM,
    GRID_SIZE,
    SAVE_FILE,
)

TILE_TYPES = ("residential", "road", "park", "drainage", "empty", "water")

MAX_RAINFALL_MM: float = 600.0

RAINFALL_PRESETS: tuple[tuple[float, str], ...] = (
    (100.0, "Light"),
    (145.0, "Forecast"),
    (195.0, "Severe"),
    (300.0, "Heavy"),
    (450.0, "Extreme"),
    (600.0, "Catastrophic"),
)


def classify_rainfall_forecast(rainfall_mm: float) -> tuple[str, str, str]:
    """Return ``(severity_label, weather_label, alert_level)`` for a forecast in ``[0, 600]`` mm."""
    rain = float(rainfall_mm)
    if rain < 120.0:
        return ("Light", "Light Monsoon Showers", "BLUE")
    if rain < 170.0:
        return ("Forecast", "Pre-Monsoon Squall Watch", "ORANGE")
    if rain < 240.0:
        return ("Severe", "Severe Monsoon Warning", "ORANGE")
    if rain < 375.0:
        return ("Heavy", "Heavy Monsoon Downpour", "RED")
    if rain < 525.0:
        return ("Extreme", "Extreme Monsoon Surge", "RED")
    return ("Catastrophic", "Catastrophic Deluge Alert", "CRITICAL")

TILE_LABELS = {
    "residential": "Residential Building",
    "road": "Urban Road",
    "park": "Park & Green Space",
    "drainage": "Drainage System",
    "empty": "Empty Construction Plot",
    "water": "Water Channel",
}


@dataclass
class DistrictInfo:
    """Metadata for one of the three city districts."""

    id: str
    name: str
    subtitle: str
    row_start: int
    row_end: int
    base_elevation_m: float
    description: str


@dataclass
class TileState:
    """State of a single tile on the 15x15 city grid."""

    row: int
    col: int
    district_id: str
    tile_type: str
    elevation_m: float
    drainage_capacity: float
    drain_clogged: bool = False
    households: int = 0
    population: int = 0
    road_raised: bool = False
    has_retention_pond: bool = False
    residents_relocated: bool = False
    interventions_applied: list[str] = field(default_factory=list)
    water_depth_m: float = 0.0

    @property
    def display_type(self) -> str:
        if self.has_retention_pond:
            return "Retention Pond"
        return TILE_LABELS.get(self.tile_type, self.tile_type.title())

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "district_id": self.district_id,
            "tile_type": self.tile_type,
            "elevation_m": round(self.elevation_m, 2),
            "drainage_capacity": round(self.drainage_capacity, 2),
            "drain_clogged": self.drain_clogged,
            "households": self.households,
            "population": self.population,
            "road_raised": self.road_raised,
            "has_retention_pond": self.has_retention_pond,
            "residents_relocated": self.residents_relocated,
            "interventions_applied": list(self.interventions_applied),
            "water_depth_m": round(self.water_depth_m, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TileState":
        return cls(
            row=int(data["row"]),
            col=int(data["col"]),
            district_id=str(data["district_id"]),
            tile_type=str(data["tile_type"]),
            elevation_m=float(data["elevation_m"]),
            drainage_capacity=float(data["drainage_capacity"]),
            drain_clogged=bool(data.get("drain_clogged", False)),
            households=int(data.get("households", 0)),
            population=int(data.get("population", 0)),
            road_raised=bool(data.get("road_raised", False)),
            has_retention_pond=bool(data.get("has_retention_pond", False)),
            residents_relocated=bool(data.get("residents_relocated", False)),
            interventions_applied=list(data.get("interventions_applied", [])),
            water_depth_m=float(data.get("water_depth_m", 0.0)),
        )


class CityState:
    """Complete mutable state of the city, budget, countdown, and baseline snapshot."""

    def __init__(self, config_path: Path = CITY_CONFIG_FILE) -> None:
        self.config_path = config_path
        self.city_name: str = "Navapur"
        self.grid_size: int = GRID_SIZE
        self.districts: list[DistrictInfo] = []
        self.grid: list[list[TileState]] = []

        self.initial_budget_lakhs: int = DEFAULT_BUDGET_LAKHS
        self.budget_lakhs: int = DEFAULT_BUDGET_LAKHS
        self.countdown_seconds: float = float(DEFAULT_PREP_TIME_SECONDS)
        self.weather_label: str = "Pre-Monsoon Squall Watch"
        self.rainfall_mm: float = DEFAULT_RAINFALL_MM
        self.alert_level: str = "ORANGE"

        self.selected_tile: Optional[tuple[int, int]] = (6, 7)
        self.action_log: list[str] = []
        self.intervention_history: list[dict[str, Any]] = []
        self.baseline_grid_snapshot: list[list[dict[str, Any]]] = []
        self.storm_results: Optional[dict[str, Any]] = None
        self.plan_locked: bool = False
        self.active_mission_id: Optional[str] = None
        self.active_mission_title: str = "Navapur • Commissioner Desk"
        self.active_mission_objective: str = "Protect exposed households within ₹120L budget."
        self.baseline_affected_households: Optional[int] = None
        self.revision: int = 0

        self.load_from_config(config_path)

    def load_from_config(self, config_path: Path = CITY_CONFIG_FILE) -> None:
        """Initialize a fresh city scenario from JSON configuration."""
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)

        self.city_name = cfg.get("city_name", "Navapur")
        self.grid_size = int(cfg.get("grid_size", GRID_SIZE))
        self.initial_budget_lakhs = int(cfg.get("initial_budget_lakhs", DEFAULT_BUDGET_LAKHS))
        self.budget_lakhs = self.initial_budget_lakhs
        self.countdown_seconds = float(cfg.get("preparation_seconds", DEFAULT_PREP_TIME_SECONDS))

        forecast = cfg.get("forecast", {})
        self.weather_label = forecast.get("weather", "Pre-Monsoon Squall Watch")
        self.rainfall_mm = float(forecast.get("rainfall_mm", DEFAULT_RAINFALL_MM))
        self.alert_level = forecast.get("alert_level", "ORANGE")

        self.districts = [
            DistrictInfo(
                id=d["id"],
                name=d["name"],
                subtitle=d["subtitle"],
                row_start=int(d["row_start"]),
                row_end=int(d["row_end"]),
                base_elevation_m=float(d["base_elevation_m"]),
                description=d["description"],
            )
            for d in cfg["districts"]
        ]

        code_map = cfg["tile_codes"]
        layout = cfg["grid_layout"]
        self.grid = []

        for r in range(self.grid_size):
            row_tiles: list[TileState] = []
            district = self._district_for_row(r)
            for c in range(self.grid_size):
                code = layout[r][c]
                tile_type = code_map.get(code, "empty")
                tile = self._build_initial_tile(r, c, district, tile_type)
                row_tiles.append(tile)
            self.grid.append(row_tiles)

        self.selected_tile = (6, 7)
        self.action_log = ["Mission started: Inspect districts and deploy flood defences."]
        self.intervention_history = []
        self.storm_results = None
        self.plan_locked = False
        self.active_mission_id = None
        self.active_mission_title = "Navapur • Commissioner Desk"
        self.active_mission_objective = "Protect exposed households within ₹120L budget."
        self.baseline_affected_households = None
        self.baseline_grid_snapshot = [
            [tile.to_dict() for tile in row] for row in self.grid
        ]
        self.revision += 1

    def _district_for_row(self, row: int) -> DistrictInfo:
        for d in self.districts:
            if d.row_start <= row <= d.row_end:
                return d
        return self.districts[-1]

    def _build_initial_tile(
        self,
        row: int,
        col: int,
        district: DistrictInfo,
        tile_type: str,
    ) -> TileState:
        """Create deterministic, realistic tile properties based on district & tile role."""
        # Slight depression near the central water channel (cols 6..9)
        channel_dist = abs(col - 7.5)
        topo_offset = max(-0.85, (channel_dist - 2.5) * 0.16)
        wave_offset = ((row * 3 + col * 5) % 7 - 3) * 0.08
        elevation = max(0.5, round(district.base_elevation_m + topo_offset + wave_offset, 2))

        if tile_type == "water":
            elevation = max(0.2, round(district.base_elevation_m - 1.3, 2))

        households = 0
        population = 0
        drain_clogged = False
        drainage_capacity = 0.35

        if tile_type == "residential":
            base_hh = 24 if district.id == "CENTRAL" else (20 if district.id == "SOUTH" else 16)
            households = base_hh + ((row + col) % 4) * 3
            population = households * 4
            drainage_capacity = 0.30
        elif tile_type == "road":
            drainage_capacity = 0.40
        elif tile_type == "park":
            drainage_capacity = 0.72
        elif tile_type == "drainage":
            # Roughly 60% of initial drains are clogged before monsoon cleaning
            drain_clogged = ((row + col) % 5) in (0, 2, 3)
            drainage_capacity = 0.32 if drain_clogged else 0.78
        elif tile_type == "empty":
            drainage_capacity = 0.45
        elif tile_type == "water":
            drainage_capacity = 0.85

        return TileState(
            row=row,
            col=col,
            district_id=district.id,
            tile_type=tile_type,
            elevation_m=elevation,
            drainage_capacity=drainage_capacity,
            drain_clogged=drain_clogged,
            households=households,
            population=population,
        )

    def get_tile(self, row: int, col: int) -> Optional[TileState]:
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            return self.grid[row][col]
        return None

    def get_selected_tile(self) -> Optional[TileState]:
        if self.selected_tile is None:
            return None
        return self.get_tile(*self.selected_tile)

    def get_district_info(self, district_id: str) -> DistrictInfo:
        for d in self.districts:
            if d.id == district_id:
                return d
        return self.districts[0]

    def get_district_tiles(self, district_id: str) -> list[TileState]:
        return [
            tile
            for row in self.grid
            for tile in row
            if tile.district_id == district_id
        ]

    def get_district_stats(self, district_id: str) -> dict[str, Any]:
        tiles = self.get_district_tiles(district_id)
        residential = [t for t in tiles if t.tile_type == "residential"]
        drains = [t for t in tiles if t.tile_type == "drainage"]
        clogged = sum(1 for t in drains if t.drain_clogged)
        ponds = sum(1 for t in tiles if t.has_retention_pond)
        raised_roads = sum(1 for t in tiles if t.road_raised)
        relocated_hh = sum(t.households for t in residential if t.residents_relocated)
        total_hh = sum(t.households for t in residential)
        active_pop = sum(t.population for t in residential if not t.residents_relocated)
        avg_elev = sum(t.elevation_m for t in tiles) / max(1, len(tiles))
        avg_drain = sum(t.drainage_capacity for t in tiles) / max(1, len(tiles))

        return {
            "district_id": district_id,
            "tile_count": len(tiles),
            "total_households": total_hh,
            "relocated_households": relocated_hh,
            "active_population": active_pop,
            "drain_count": len(drains),
            "clogged_drains": clogged,
            "retention_ponds": ponds,
            "raised_roads": raised_roads,
            "avg_elevation_m": round(avg_elev, 2),
            "avg_drainage_capacity": round(avg_drain, 2),
        }

    def get_infrastructure_status(self) -> dict[str, Any]:
        all_tiles = [t for row in self.grid for t in row]
        drains = [t for t in all_tiles if t.tile_type == "drainage"]
        roads = [t for t in all_tiles if t.tile_type == "road"]
        residential = [t for t in all_tiles if t.tile_type == "residential"]
        clogged = sum(1 for t in drains if t.drain_clogged)
        cleaned = len(drains) - clogged
        ponds = sum(1 for t in all_tiles if t.has_retention_pond)
        raised_roads = sum(1 for t in roads if t.road_raised)
        relocated_tiles = sum(1 for t in residential if t.residents_relocated)
        total_pop = sum(t.population for t in residential)
        relocated_pop = sum(t.population for t in residential if t.residents_relocated)
        readiness = int(
            min(
                100,
                round(
                    (cleaned / max(1, len(drains))) * 45
                    + min(1.0, ponds / 5.0) * 25
                    + min(1.0, raised_roads / 6.0) * 15
                    + min(1.0, relocated_tiles / 4.0) * 15
                ),
            )
        )
        return {
            "total_drains": len(drains),
            "clean_drains": cleaned,
            "clogged_drains": clogged,
            "retention_ponds": ponds,
            "raised_roads": raised_roads,
            "total_roads": len(roads),
            "relocated_tiles": relocated_tiles,
            "relocated_population": relocated_pop,
            "total_population": total_pop,
            "readiness_pct": readiness,
        }

    def get_intervention_summary(self) -> dict[str, int]:
        """Return counts of each intervention type performed and total budget spent."""
        counts = {
            "clean_drains": 0,
            "build_retention_pond": 0,
            "raise_road": 0,
            "relocate_residents": 0,
        }
        if self.intervention_history:
            for item in self.intervention_history:
                iid = item.get("intervention_id")
                if iid in counts:
                    counts[iid] += 1
        else:
            # Fallback if loaded from an older snapshot without intervention_history
            for row in self.grid:
                for t in row:
                    for applied in t.interventions_applied:
                        if applied == "Clean Drains":
                            counts["clean_drains"] += 1
                        elif applied == "Build Retention Pond":
                            counts["build_retention_pond"] += 1
                        elif applied == "Raise Road":
                            counts["raise_road"] += 1
                        elif applied == "Relocate Residents":
                            counts["relocate_residents"] += 1

        counts["total"] = sum(
            counts[k]
            for k in ("clean_drains", "build_retention_pond", "raise_road", "relocate_residents")
        )
        counts["budget_spent_lakhs"] = max(0, self.initial_budget_lakhs - self.budget_lakhs)
        return counts

    def get_protection_ledger(self) -> dict[str, Any]:
        """Authoritative budget & intervention deployment ledger derived from CityState."""
        entries: list[dict[str, Any]] = []
        ledger_spent = 0
        for item in self.intervention_history:
            cost = int(item.get("cost_lakhs", 0))
            ledger_spent += cost
            entries.append(
                {
                    "intervention_id": str(item.get("intervention_id", "")),
                    "name": str(item.get("intervention_type", "Intervention")),
                    "row": int(item.get("row", 0)),
                    "col": int(item.get("col", 0)),
                    "district": str(item.get("district", "")),
                    "cost_lakhs": cost,
                    "effect_applied": str(item.get("effect_applied", "")),
                    "status": "Deployed",
                }
            )
        state_spent = max(0, int(self.initial_budget_lakhs) - int(self.budget_lakhs))
        return {
            "starting_budget_lakhs": int(self.initial_budget_lakhs),
            "total_spent_lakhs": state_spent,
            "ledger_entries_cost_lakhs": ledger_spent,
            "remaining_budget_lakhs": int(self.budget_lakhs),
            "total_interventions": len(entries),
            "entries": entries,
            "plan_locked": bool(self.plan_locked),
            "is_consistent": (ledger_spent == state_spent) and (self.budget_lakhs >= 0),
        }

    def get_elevation_matrix(self) -> np.ndarray:
        return np.array(
            [[t.elevation_m for t in row] for row in self.grid],
            dtype=np.float32,
        )

    def get_water_depth_matrix(self) -> np.ndarray:
        return np.array(
            [[t.water_depth_m for t in row] for row in self.grid],
            dtype=np.float32,
        )

    def touch_revision(self) -> None:
        """Increment state revision counter when city state mutates."""
        self.revision += 1

    def set_rainfall(self, rainfall_mm: float) -> None:
        """Set the mission's authoritative rainfall forecast and invalidate scenario caches."""
        rain = float(rainfall_mm)
        if not math.isfinite(rain) or rain < 0.0 or rain > MAX_RAINFALL_MM:
            raise ValueError(
                f"rainfall_mm must be finite and within [0, {int(MAX_RAINFALL_MM)}] mm, got {rainfall_mm!r}"
            )
        if abs(self.rainfall_mm - rain) > 1e-6:
            self.storm_results = None
            self.reset_water_depths()
        self.rainfall_mm = rain
        _, weather_lbl, alert_lvl = classify_rainfall_forecast(rain)
        self.weather_label = weather_lbl
        self.alert_level = alert_lvl
        self.touch_revision()

    def reset_water_depths(self) -> None:
        for row in self.grid:
            for tile in row:
                tile.water_depth_m = 0.0

    def to_baseline_city_state_dict(self) -> dict[str, Any]:
        """Return the original city state prior to any player interventions."""
        return {
            "city_name": self.city_name,
            "grid_size": self.grid_size,
            "budget_lakhs": self.initial_budget_lakhs,
            "rainfall_mm": self.rainfall_mm,
            "districts": [d.__dict__ for d in self.districts],
            "grid": deepcopy(self.baseline_grid_snapshot),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full city state into a JSON-compatible dictionary."""
        return {
            "city_name": self.city_name,
            "grid_size": self.grid_size,
            "initial_budget_lakhs": self.initial_budget_lakhs,
            "budget_lakhs": self.budget_lakhs,
            "countdown_seconds": round(self.countdown_seconds, 1),
            "weather_label": self.weather_label,
            "rainfall_mm": self.rainfall_mm,
            "alert_level": self.alert_level,
            "selected_tile": list(self.selected_tile) if self.selected_tile else None,
            "districts": [d.__dict__ for d in self.districts],
            "grid": [[tile.to_dict() for tile in row] for row in self.grid],
            "baseline_grid_snapshot": self.baseline_grid_snapshot,
            "action_log": list(self.action_log),
            "intervention_history": list(self.intervention_history),
            "storm_results": self.storm_results,
            "plan_locked": bool(self.plan_locked),
            "active_mission_id": self.active_mission_id,
            "active_mission_title": self.active_mission_title,
            "active_mission_objective": self.active_mission_objective,
            "baseline_affected_households": self.baseline_affected_households,
        }

    def load_from_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError("Saved mission root must be a JSON object")
        grid_size = int(data.get("grid_size", GRID_SIZE))
        raw_districts = data.get("districts")
        raw_grid = data.get("grid")
        if not isinstance(raw_districts, list) or not raw_districts:
            raise ValueError("Saved mission missing districts")
        if not isinstance(raw_grid, list) or len(raw_grid) != grid_size:
            raise ValueError("Saved mission grid dimensions are invalid")
        for row in raw_grid:
            if not isinstance(row, list) or len(row) != grid_size:
                raise ValueError("Saved mission grid row has invalid length")

        parsed_districts = [DistrictInfo(**d) for d in raw_districts]
        parsed_grid = [[TileState.from_dict(t) for t in row] for row in raw_grid]

        self.city_name = str(data.get("city_name", "Navapur"))
        self.grid_size = grid_size
        self.initial_budget_lakhs = int(data.get("initial_budget_lakhs", DEFAULT_BUDGET_LAKHS))
        self.budget_lakhs = max(0, int(data.get("budget_lakhs", self.initial_budget_lakhs)))
        self.countdown_seconds = max(0.0, float(data.get("countdown_seconds", DEFAULT_PREP_TIME_SECONDS)))
        self.weather_label = str(data.get("weather_label", "Pre-Monsoon Squall Watch"))
        rain_val = float(data.get("rainfall_mm", DEFAULT_RAINFALL_MM))
        if not math.isfinite(rain_val) or rain_val < 0.0 or rain_val > MAX_RAINFALL_MM:
            raise ValueError(
                f"Saved mission rainfall_mm must be finite and within [0, {int(MAX_RAINFALL_MM)}] mm"
            )
        self.rainfall_mm = rain_val
        self.alert_level = str(data.get("alert_level", "ORANGE"))
        sel = data.get("selected_tile")
        if isinstance(sel, (list, tuple)) and len(sel) == 2:
            sr, sc = int(sel[0]), int(sel[1])
            self.selected_tile = (sr, sc) if (0 <= sr < grid_size and 0 <= sc < grid_size) else (6, 7)
        else:
            self.selected_tile = None
        self.districts = parsed_districts
        self.grid = parsed_grid
        self.baseline_grid_snapshot = data.get(
            "baseline_grid_snapshot",
            [[tile.to_dict() for tile in row] for row in self.grid],
        )
        self.action_log = list(data.get("action_log", []))
        self.intervention_history = list(data.get("intervention_history", []))
        self.storm_results = data.get("storm_results")
        self.plan_locked = bool(data.get("plan_locked", False))
        raw_mid = data.get("active_mission_id")
        self.active_mission_id = str(raw_mid) if raw_mid else None
        self.active_mission_title = str(data.get("active_mission_title", "Navapur • Commissioner Desk"))
        self.active_mission_objective = str(
            data.get("active_mission_objective", "Protect exposed households within ₹120L budget.")
        )
        raw_base_hh = data.get("baseline_affected_households")
        self.baseline_affected_households = int(raw_base_hh) if raw_base_hh is not None else None
        self.revision += 1

    def save_to_file(self, path: Optional[Path] = None) -> None:
        target = path or SAVE_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    def load_from_file(self, path: Optional[Path] = None) -> bool:
        target = path or SAVE_FILE
        if not target.exists():
            return False
        try:
            with open(target, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.load_from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return False
        return True
