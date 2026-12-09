"""Glue between the 3D client and the existing simulation / AI code.

Two compatible modes exist, and each model runs only on the city generator it
was trained on:

* ``expanded`` - ``expanded.terrain.build_city`` (12-channel contract, wet
  initial states allowed) with the expanded OpenVINO model.
* ``v1`` - ``game.CityMap`` (10-channel contract, dry initial state) with the
  deployed V1 OpenVINO model.

If a model cannot load, the next safe option is used and the HUD says so:
expanded -> V1 -> numerical simulator.  No depth value is invented here.
"""

from __future__ import annotations

import os
import threading

import numpy as np

from advisor import recommend
from ai.flood_predictor import FloodPredictor, SimulatorPredictor
from game import settings
from game.budget import Budget
from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

FLOOD_THRESHOLD = 0.45
MODEL_CHOICES = ("expanded", "v1")
BELLANDUR = "bellandur"


class ExpandedCity:
    """City built by the expanded generator, with the V1 tile interface."""

    def __init__(self, terrain_id: int = 2, city_id: int = 12, seed: int = 42) -> None:
        from expanded.terrain import CITY_FAMILIES, TERRAIN_FAMILIES, build_city

        self.terrain_id = int(terrain_id)
        self.city_id = int(city_id)
        self.seed = int(seed)
        self.tiles = build_city(self.terrain_id, self.city_id, self.seed)
        self.terrain_name = TERRAIN_FAMILIES[self.terrain_id]["name"]
        self.label = (f"Expanded terrain {self.terrain_id} "
                      f"({self.terrain_name}) / layout {self.city_id}")
        self._families = CITY_FAMILIES

    def export_grid(self):
        from expanded.terrain import export_grid

        return export_grid(self.tiles)

    def get_tile(self, x: int, y: int):
        if 0 <= x < 15 and 0 <= y < 15:
            return self.tiles[y][x]
        return None

    def count_interventions(self) -> int:
        return sum(1 for row in self.tiles for tile in row if tile.has_intervention)


class ScenarioController:
    """Owns the scenario state that the 3D view and the HUD read."""

    def __init__(self, rainfall: float = 600.0, model: str = "expanded",
                 terrain_id: int = 2, city_id: int = 12,
                 device: str | None = None, precision: str | None = None,
                 bellandur: bool = False) -> None:
        self.seed = 42
        self.bellandur = bool(bellandur)
        if self.bellandur:
            self.model_kind = "bellandur"
        else:
            self.model_kind = model if model in MODEL_CHOICES else "expanded"
        self.terrain_id = terrain_id
        self.city_id = city_id
        self.device = device or os.environ.get("FLOODLINE_DEVICE", "CPU")
        self.precision = precision or os.environ.get("FLOODLINE_PRECISION", "FP32")
        self.city = None
        self.baseline_city = None
        self.budget = Budget()
        self.rainfall = float(rainfall)
        self.rain_source = "Synthetic 3-hour storm"
        self.lock = threading.Lock()
        self.predictor = None
        self.backend = "unavailable"
        self.model_label = "unavailable"
        self.device_name = ""
        self.parameters = 0
        self.current = None
        self.baseline = None
        self._baseline_rain = None
        self.view_baseline = False
        self.show_flood = True
        self.advisor_state = "idle"
        self.advisor_plan: list[dict] = []
        self.advisor_message = "Press AI advise"
        self._advisor_thread = None
        self._frames_cache = None
        self._frames_key = None
        self._frames_running = False
        self.historical_index = 0
        self.historical_label = "ERA5 storm (Sep 2022)"
        self.last_inference_ms = 0.0
        self.build_city()
        self.load_model(self.model_kind)

    # ------------------------------------------------------------------ #
    def build_city(self) -> None:
        if self.bellandur or self.model_kind == "bellandur":
            from city3d.bellandur import BellandurCity

            self.city = BellandurCity(seed=self.seed)
            self.baseline_city = BellandurCity(seed=self.seed)
        elif self.model_kind == "expanded":
            self.city = ExpandedCity(self.terrain_id, self.city_id, self.seed)
            self.baseline_city = ExpandedCity(self.terrain_id, self.city_id, self.seed)
        else:
            self.city = CityMap(seed=self.seed)
            self.baseline_city = CityMap(seed=self.seed)
        self.budget = Budget()

    @property
    def city_label(self) -> str:
        return getattr(self.city, "label", f"V1 city (seed {self.seed})")

    # ------------------------------------------------------------------ #
    def load_model(self, kind: str | None = None) -> None:
        """Load the requested model, then fall back in a documented order."""
        kind = kind or self.model_kind
        if self.bellandur or kind == "bellandur":
            from city3d.bellandur import BellandurPredictor

            self.predictor = BellandurPredictor()
            self.model_kind = "bellandur"
            self.backend = self.predictor.backend_name
            self.model_label = "Bellandur (estimated)"
            self.device_name = "n/a"
            self.parameters = 0
            print("FLOODLINE AI 3D: predictor = Bellandur (no model)")
            return
        if kind == "expanded":
            try:
                from ai.expanded_predictor import ExpandedPredictor

                self.predictor = ExpandedPredictor(device=self.device,
                                                   precision=self.precision)
                self.model_kind = "expanded"
                self.backend = self.predictor.backend_name
                self.model_label = "Advanced Expanded AI"
                self.device_name = self.predictor.device_name
                self.parameters = 77409
                print(f"FLOODLINE AI 3D: predictor = {self.backend}")
                return
            except Exception as exc:  # missing IR, runtime or driver problem
                print(f"FLOODLINE AI 3D: expanded model unavailable "
                      f"({type(exc).__name__}: {exc}); using V1")
                kind = "v1"
        try:
            self.predictor = FloodPredictor()
            self.model_kind = "v1"
            self.backend = self.predictor.backend_name
            self.model_label = "V1 Classic"
            self.device_name = "CPU"
            self.parameters = 76833
        except Exception as exc:  # missing IR, runtime or driver problem
            self.predictor = SimulatorPredictor()
            self.model_kind = "v1"
            self.backend = f"Simulator fallback ({type(exc).__name__})"
            self.model_label = "Numerical simulator"
            self.device_name = "CPU"
            self.parameters = 0
        print(f"FLOODLINE AI 3D: predictor = {self.backend}")

    def set_model(self, kind: str) -> str:
        """Switch model and its matching city generator, then refresh."""
        if self.bellandur:
            return "Bellandur mode: model switching disabled"
        if kind not in MODEL_CHOICES:
            return f"Unknown model {kind}"
        self.model_kind = kind
        self.build_city()
        self.load_model(kind)
        self.view_baseline = False
        self.advisor_state = "idle"
        self.advisor_plan = []
        self.advisor_message = "City changed - advise again"
        self._frames_cache = None
        self._frames_key = None
        self.refresh()
        return f"Model: {self.model_label}"

    # ------------------------------------------------------------------ #
    def predict(self, city, rainfall: float) -> dict:
        with self.lock:
            result = self.predictor.predict(city, rainfall)
        self.last_inference_ms = float(result["performance"]["inference_ms"])
        return result

    def refresh(self) -> None:
        self.current = self.predict(self.city, self.rainfall)
        if self._baseline_rain != self.rainfall or self.baseline is None:
            self.baseline = self.predict(self.baseline_city, self.rainfall)
            self._baseline_rain = self.rainfall

    # ------------------------------------------------------------------ #
    def set_rainfall(self, mm: float, source: str | None = None) -> None:
        mm = max(0.0, min(1000.0, round(float(mm) / 25.0) * 25.0))
        if mm != self.rainfall:
            self.rainfall = mm
        if source is not None:
            self.rain_source = source
        self.refresh()

    def cycle_historical(self) -> str:
        from scenario_tools import historical_peak

        events = ("sep2022", "oct2024")
        event = events[self.historical_index % len(events)]
        self.historical_index += 1
        try:
            mm, end = historical_peak(event)
        except Exception as exc:  # missing CSV or bad window
            self.rain_source = f"Historical rainfall unavailable ({exc})"
            return self.rain_source
        label = "ERA5 Sep 2022" if event == "sep2022" else "ERA5 Oct 2024"
        self.set_rainfall(mm, f"{label} window ending {end[:13]}Z (ERA5 reanalysis)")
        self.historical_label = f"{label} - {mm:.0f} mm / 3 h"
        return self.rain_source

    # ------------------------------------------------------------------ #
    def apply_intervention(self, x: int, y: int, iv_id: str) -> tuple[bool, str]:
        from game.interventions import get_intervention, is_valid_placement

        tile = self.city.get_tile(x, y)
        if tile is None:
            return False, "Outside the city."
        valid, reason = is_valid_placement(iv_id, tile, self.budget.current)
        if not valid:
            return False, reason
        iv = get_intervention(iv_id)
        self.budget.deduct(iv.cost)
        tile.apply_intervention(iv_id)
        self.budget.record_intervention()
        self.advisor_state = "idle"
        self.advisor_message = "City changed - advise again"
        self.refresh()
        return True, f"{iv.name} applied at ({x}, {y})"

    def reset(self) -> None:
        self.build_city()
        self.rainfall = 600.0
        self.rain_source = "Synthetic 3-hour storm"
        self.view_baseline = False
        self.show_flood = True
        self.advisor_state = "idle"
        self.advisor_plan = []
        self.advisor_message = "Press AI advise"
        self._frames_cache = None
        self._frames_key = None
        self.historical_label = "ERA5 storm (Sep 2022)"
        self.historical_index = 0
        self.refresh()

    # ------------------------------------------------------------------ #
    def advisor(self) -> None:
        if self.advisor_state == "running":
            return
        if self.budget.current <= 0:
            self.advisor_state = "done"
            self.advisor_plan = []
            self.advisor_message = "No budget left"
            return
        self.advisor_state = "running"
        self.advisor_message = f"Searching with {self.model_label}..."

        def work() -> None:
            try:
                plan = recommend(self.city, self.rainfall, self.budget.current,
                                 self.predictor)
                self.advisor_plan = plan
                self.advisor_message = (
                    f"{len(plan)} actions - Rs "
                    f"{sum(a['cost'] for a in plan):,}"
                )
            except Exception as exc:  # keep the UI alive
                self.advisor_plan = []
                self.advisor_message = f"Advisor error: {type(exc).__name__}"
            self.advisor_state = "done"

        self._advisor_thread = threading.Thread(target=work, daemon=True)
        self._advisor_thread.start()

    # ------------------------------------------------------------------ #
    def simulator_frames(self) -> dict | None:
        """Real numerical-simulator frames for the current scenario."""
        key = (self.rainfall, self.budget.intervention_count,
               self.city.count_interventions(), self.seed)
        if self._frames_key == key and self._frames_cache is not None:
            return self._frames_cache
        if self._frames_running:
            return None
        self._frames_running = True
        grid = self.city.export_grid()
        rain = self.rainfall

        def work() -> None:
            try:
                result = run_flood_simulation(grid, rain)
                self._frames_cache = result
                self._frames_key = key
            except Exception as exc:
                print(f"FLOODLINE AI 3D: simulator replay failed: {exc}")
            finally:
                self._frames_running = False

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        return None

    # ------------------------------------------------------------------ #
    @property
    def displayed(self) -> dict:
        if self.view_baseline and self.baseline is not None:
            return self.baseline
        return self.current

    def depth_grid(self) -> np.ndarray:
        return np.asarray(self.displayed["final_depth_grid_m"], dtype=np.float64)

    def total_population(self) -> int:
        return sum(t.population for row in self.city.tiles for t in row)

    def stats(self) -> dict:
        current = self.current
        before = self.baseline
        summary = current["summary"]
        change_pop = summary["affected_population"] - before["summary"]["affected_population"]
        flooded_pct = summary["flooded_percentage"]
        if flooded_pct < 2:
            severity, colour = "LOW", (0.34, 0.82, 0.62)
        elif flooded_pct < 8:
            severity, colour = "MODERATE", (0.96, 0.80, 0.34)
        elif flooded_pct < 18:
            severity, colour = "HIGH", (0.96, 0.60, 0.30)
        else:
            severity, colour = "SEVERE", (0.92, 0.34, 0.38)
        return {
            "summary": summary,
            "before": before["summary"],
            "change_pop": change_pop,
            "severity": severity,
            "severity_colour": colour,
            "population": self.total_population(),
            "budget": self.budget.current,
            "spent": self.budget.total_spent,
            "interventions": self.budget.intervention_count,
            "rainfall": self.rainfall,
            "source": self.rain_source,
            "backend": self.backend,
            "model": self.model_label,
            "device": self.device_name,
            "parameters": self.parameters,
            "city": self.city_label,
            "latency_ms": self.last_inference_ms,
            "threshold": FLOOD_THRESHOLD,
        }

    # ------------------------------------------------------------------ #
    def tile_info(self, x: int, y: int) -> dict | None:
        tile = self.city.get_tile(x, y)
        if tile is None:
            return None
        grid = self.depth_grid()
        return {
            "x": x, "y": y,
            "type": tile.tile_type,
            "district": tile.district,
            "elevation": tile.elevation,
            "drainage": tile.drainage_capacity,
            "blockage": tile.drainage_blockage,
            "permeability": tile.surface_permeability,
            "population": tile.population,
            "water": float(grid[y][x]),
            "intervention": settings.INTERVENTION_NAMES.get(tile.intervention or "", tile.intervention or "none"),
        }
