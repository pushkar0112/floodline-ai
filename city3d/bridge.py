"""Glue between the 3D client and the existing simulation / AI code.

No model, label or game rule is reimplemented here: the city comes from
``game.CityMap``, depths from ``ai.FloodPredictor`` (OpenVINO), replay frames
from ``simulation.flood_engine`` and plans from ``advisor.recommend``.
"""

from __future__ import annotations

import threading

import numpy as np

from ai.flood_predictor import FloodPredictor, SimulatorPredictor
from advisor import recommend
from game import settings
from game.budget import Budget
from game.city_map import CityMap
from simulation.flood_engine import run_flood_simulation

FLOOD_THRESHOLD = 0.45


class ScenarioController:
    """Owns the scenario state that the 3D view and the HUD read."""

    def __init__(self, rainfall: float = 600.0) -> None:
        self.seed = 42
        self.city = CityMap(seed=self.seed)
        self.baseline_city = CityMap(seed=self.seed)
        self.budget = Budget()
        self.rainfall = float(rainfall)
        self.rain_source = "Synthetic 3-hour storm"
        self.lock = threading.Lock()
        self.predictor = None
        self.backend = "unavailable"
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
        self.load_model()

    # ------------------------------------------------------------------ #
    def load_model(self) -> None:
        try:
            self.predictor = FloodPredictor()
            self.backend = self.predictor.backend_name
        except Exception as exc:  # missing IR, runtime or driver problem
            self.predictor = SimulatorPredictor()
            self.backend = f"Simulator fallback ({type(exc).__name__})"
        print(f"FLOODLINE AI 3D: predictor = {self.backend}")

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
        self.historical_label = f"{label} · {mm:.0f} mm / 3 h"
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
        self.advisor_message = "City changed — advise again"
        self.refresh()
        return True, f"{iv.name} applied at ({x}, {y})"

    def reset(self) -> None:
        self.city = CityMap(seed=self.seed)
        self.budget = Budget()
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
        self.advisor_message = "Searching with OpenVINO..."

        def work() -> None:
            try:
                plan = recommend(self.city, self.rainfall, self.budget.current,
                                 self.predictor)
                self.advisor_plan = plan
                self.advisor_message = (
                    f"{len(plan)} actions · Rs "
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
