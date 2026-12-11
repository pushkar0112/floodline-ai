"""Entry point and main game loop for FLOODLINE AI – Monsoon Survival Challenge."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pygame

from ai.predictor_router import get_configured_model_mode, validate_model_mode
from game.audio_manager import AudioManager
from game.campaign import CampaignManager
from game.campaign_screen import CampaignSelectionScreen
from game.dashboard import CityPreparationScreen
from game.full_map_mode import FullMapController
from game.game_state import CityState
from game.guidance import (
    GuidedSessionTracker,
    StageGuidance,
    get_commissioner_stage_guidance,
)
from game.intelligence_centre import IntelligenceCentreScreen
from game.interventions_ui import InterventionsPanel
from game.map_renderer import get_configured_map_renderer
from game.menu import MainMenuScreen
from game.preferences import UserPreferences
from game.results_screen import ResultsScreen
from game.storm_screen import StormSimulationScreen
from game.what_if_screen import WhatIfComparisonScreen
from game.settings import (
    FPS,
    GAME_TITLE,
    SCREEN_CAMPAIGN,
    SCREEN_INTELLIGENCE,
    SCREEN_MENU,
    SCREEN_PREPARATION,
    SCREEN_RESULTS,
    SCREEN_STORM,
    SCREEN_WHAT_IF,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
)
from game.ui_components import ToastManager, TopNavBar


class FloodlineGame:
    """Top-level game controller managing Pygame initialization, screens, and the 60 FPS loop."""

    def __init__(self, headless: bool = False) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        pygame.init()
        clear_font_cache()
        pygame.display.set_caption(GAME_TITLE)
        try:
            # Render at 1:1 native display pixels (no SDL SCALED buffer stretching)
            self.screen = pygame.display.set_mode(
                (WINDOW_WIDTH, WINDOW_HEIGHT),
                pygame.RESIZABLE,
            )
        except pygame.error:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self._last_window_size: tuple[int, int] = self.screen.get_size()
        self.clock = pygame.time.Clock()
        self.running = True

        self.toast = ToastManager()
        self.city_state = CityState()
        self.campaign_manager = CampaignManager()
        self.preferences = UserPreferences.load()
        self.audio_manager = AudioManager()
        self.model_mode = get_configured_model_mode()
        self.map_renderer_mode = get_configured_map_renderer()
        self.current_screen_id = SCREEN_MENU
        self.active_session_started = False
        self.inspected_tile_manually = False
        self.visited_intelligence = False
        self.visited_what_if = False
        self.guided_tracker = GuidedSessionTracker(enabled=self.preferences.guided_mode_enabled)

        self.menu_screen = MainMenuScreen(
            on_start_new=self.open_campaign_selection,
            on_continue=self.continue_mission,
            on_exit=self.quit_game,
            has_saved_game_fn=self.has_saved_or_active_game,
            on_apply_preferences=self.apply_preferences,
            preferences=self.preferences,
            map_renderer_mode=self.map_renderer_mode,
            on_play_sfx=self.play_sfx,
        )
        self.campaign_screen = CampaignSelectionScreen(
            campaign_manager=self.campaign_manager,
            toast=self.toast,
            on_start_mission=self.start_new_mission,
            on_navigate=self.switch_screen,
            on_play_sfx=self.play_sfx,
        )
        self.full_map = FullMapController()
        self.full_map_nav = TopNavBar(on_navigate=self.switch_screen, on_save=self.save_mission)

        self.prep_screen = CityPreparationScreen(
            city_state=self.city_state,
            toast=self.toast,
            on_navigate=self.switch_screen,
            on_save=self.save_mission,
            map_renderer_mode=self.map_renderer_mode,
            on_play_sfx=self.play_sfx,
            get_stage_guidance_fn=self.get_stage_guidance,
            guided_tracker=self.guided_tracker,
            on_toggle_guided_fn=self.toggle_guided_mode,
            on_tile_inspected_fn=self._mark_tile_inspected,
            on_expand_map=self.enter_prep_full_map,
        )
        self.interventions_panel = InterventionsPanel(
            city_state=self.city_state,
            toast=self.toast,
            on_play_sfx=self.play_sfx,
            on_launch_storm=lambda: self.switch_screen(SCREEN_STORM),
        )
        self.prep_screen.attach_interventions_panel(self.interventions_panel)
        self.intelligence_screen = IntelligenceCentreScreen(
            city_state=self.city_state,
            toast=self.toast,
            on_navigate=self.switch_screen,
            on_save=self.save_mission,
            get_model_mode=self.get_model_mode,
            set_model_mode=self.set_model_mode,
            map_renderer_mode=self.map_renderer_mode,
            on_play_sfx=self.play_sfx,
            on_expand_map=self.enter_intelligence_full_map,
        )
        self.what_if_screen = WhatIfComparisonScreen(
            city_state=self.city_state,
            toast=self.toast,
            on_navigate=self.switch_screen,
            on_save=self.save_mission,
            get_model_mode=self.get_model_mode,
            map_renderer_mode=self.map_renderer_mode,
            on_expand_map=self.enter_what_if_full_map,
        )
        self.storm_screen = StormSimulationScreen(
            city_state=self.city_state,
            toast=self.toast,
            on_navigate=self.switch_screen,
            on_save=self.save_mission,
            map_renderer_mode=self.map_renderer_mode,
            on_play_sfx=self.play_sfx,
            on_start_rain_ambience=self.audio_manager.start_rain_ambience,
            on_stop_rain_ambience=self.audio_manager.stop_rain_ambience,
            on_expand_map=self.enter_storm_full_map,
        )
        self.results_screen = ResultsScreen(
            city_state=self.city_state,
            on_new_mission=self.start_new_mission,
            on_navigate=self.switch_screen,
            on_play_sfx=self.play_sfx,
            campaign_manager=self.campaign_manager,
            on_retry_mission=self.retry_current_mission,
            on_next_mission=self.start_next_campaign_mission,
        )
        self.screens: dict[str, object] = {
            SCREEN_MENU: self.menu_screen,
            SCREEN_CAMPAIGN: self.campaign_screen,
            SCREEN_PREPARATION: self.prep_screen,
            SCREEN_INTELLIGENCE: self.intelligence_screen,
            SCREEN_WHAT_IF: self.what_if_screen,
            SCREEN_STORM: self.storm_screen,
            SCREEN_RESULTS: self.results_screen,
        }
        self.apply_preferences(self.preferences, save=False)

    def _mark_tile_inspected(self) -> None:
        self.inspected_tile_manually = True

    def get_stage_guidance(self) -> StageGuidance:
        active_spec = self.interventions_panel.get_active_spec()
        return get_commissioner_stage_guidance(
            self.city_state,
            self.current_screen_id,
            storm_is_running=bool(self.storm_screen.is_running),
            storm_is_complete=bool(self.storm_screen.is_complete),
            active_placement_name=active_spec.name if active_spec else None,
            active_placement_cost=active_spec.cost_lakhs if active_spec else None,
            inspected_tile_manually=self.inspected_tile_manually,
            visited_intelligence=self.visited_intelligence,
            visited_what_if=self.visited_what_if,
        )

    def toggle_guided_mode(self) -> None:
        if self.guided_tracker.enabled and not self.guided_tracker.skipped:
            self.guided_tracker.skip()
            self.preferences.guided_mode_enabled = False
            self.toast.show("Guided tips skipped. Click Replay Guide anytime to restore.", kind="info")
        else:
            self.guided_tracker.replay()
            self.preferences.guided_mode_enabled = True
            self.toast.show("Guided tips active — step-by-step hints enabled.", kind="info")
        self.preferences.save()
        self.play_sfx("click")

    def play_sfx(self, name: str) -> None:
        """Play a sound effect via the isolated AudioManager without blocking gameplay."""
        self.audio_manager.play(name)

    def apply_preferences(self, prefs: UserPreferences, save: bool = True) -> None:
        """Apply presentation-only audio, animation, and renderer preferences cleanly."""
        self.preferences = prefs.sanitized()
        self.audio_manager.set_master_volume(self.preferences.master_volume)
        self.audio_manager.set_ambient_volume(self.preferences.ambient_volume)
        self.audio_manager.set_sfx_volume(self.preferences.sfx_volume)
        self.audio_manager.set_sfx_enabled(self.preferences.sfx_enabled)
        self.audio_manager.set_ambient_enabled(self.preferences.ambient_enabled)
        self.audio_manager.set_muted(self.preferences.muted)

        env_override = os.environ.get("FLOODLINE_MAP_RENDERER", "").strip().lower()
        target_mode = (
            env_override
            if env_override in ("isometric", "orthographic")
            else self.preferences.map_renderer
        )
        if target_mode != self.map_renderer_mode:
            self.map_renderer_mode = target_mode
            self.prep_screen.set_map_renderer_mode(target_mode)
            self.intelligence_screen.set_map_renderer_mode(target_mode)
            self.what_if_screen.set_map_renderer_mode(target_mode)
            self.storm_screen.set_map_renderer_mode(target_mode)

        self.menu_screen.set_preferences(self.preferences, map_renderer_mode=self.map_renderer_mode)
        for view in (
            self.prep_screen.map_view,
            self.intelligence_screen.map_view,
            self.what_if_screen.before_map,
            self.what_if_screen.after_map,
            self.storm_screen.map_view,
        ):
            if hasattr(view, "set_ambient_options"):
                view.set_ambient_options(
                    traffic_enabled=self.preferences.traffic_enabled,
                    env_animation_enabled=self.preferences.env_animation_enabled,
                    weather_enabled=self.preferences.weather_enabled,
                )
        if save:
            self.preferences.save()

    def get_model_mode(self) -> str:
        """Return currently selected optional AI/simulator prediction mode."""
        return self.model_mode

    def set_model_mode(self, mode: str) -> None:
        """Switch prediction mode cleanly without mutating CityState or mission saves."""
        self.model_mode = validate_model_mode(mode)

    def has_saved_or_active_game(self) -> bool:
        from game.settings import SAVE_FILE

        return self.active_session_started or SAVE_FILE.exists()

    def _active_model_label(self) -> str:
        from ai.predictor_router import MODEL_MODE_LABELS

        return MODEL_MODE_LABELS.get(self.model_mode, "Numerical Simulator")

    def enter_prep_full_map(self) -> None:
        self.full_map.enter(
            screen_name=SCREEN_PREPARATION,
            map_view=self.prep_screen.map_view,
            city_state=self.city_state,
            source_label="City Preparation",
            get_heatmap=self.prep_screen.get_overlay_heatmap,
            get_placement_eligibility=self.prep_screen.get_overlay_placement_eligibility,
            get_deployment_flash=self.interventions_panel.get_deployment_flash,
            on_tile_click=self._on_full_map_prep_tile_click,
            has_open_modal=self.interventions_panel.has_open_modal,
            handle_modal_event=self.interventions_panel.handle_modal_event,
            draw_modal=self.interventions_panel.draw_modals,
            get_model_label=self._active_model_label,
            on_cycle_overlay=self.prep_screen.cycle_risk_overlay,
            get_overlay_label=self.prep_screen.get_active_overlay_label,
            get_comparison_markers=self.interventions_panel.get_comparison_markers,
            win_size=self.screen.get_size(),
        )

    def _on_full_map_prep_tile_click(self, row: int, col: int) -> None:
        self._mark_tile_inspected()
        if self.interventions_panel.is_placement_mode():
            self.interventions_panel.request_tile_deployment(row, col)
            return
        self.play_sfx("tile_select")

    def enter_intelligence_full_map(self) -> None:
        self.full_map.enter(
            screen_name=SCREEN_INTELLIGENCE,
            map_view=self.intelligence_screen.map_view,
            city_state=self.city_state,
            source_label="AI Intelligence",
            get_heatmap=self.intelligence_screen.get_heatmap_matrix,
            get_model_label=self._active_model_label,
            win_size=self.screen.get_size(),
        )

    def enter_what_if_full_map(self, variant: str = "prepared") -> None:
        if variant == "original":
            mv = self.what_if_screen.before_map
            cs = self.what_if_screen.get_baseline_city_state()
            hm_fn = self.what_if_screen.get_before_heatmap
            label = "Original City"
        else:
            mv = self.what_if_screen.after_map
            cs = self.city_state
            hm_fn = self.what_if_screen.get_after_heatmap
            label = "Prepared City"
        self.full_map.enter(
            screen_name=SCREEN_WHAT_IF,
            map_view=mv,
            city_state=cs,
            source_label=label,
            budget_city_state=self.city_state,
            get_heatmap=hm_fn,
            get_model_label=self._active_model_label,
            win_size=self.screen.get_size(),
        )

    def enter_storm_full_map(self) -> None:
        self.full_map.enter(
            screen_name=SCREEN_STORM,
            map_view=self.storm_screen.map_view,
            city_state=self.city_state,
            source_label="Storm Simulation",
            get_water=self.storm_screen.get_water_matrix,
            draw_weather_overlay=self.storm_screen.draw_weather_in_bounds,
            get_model_label=self._active_model_label,
            win_size=self.screen.get_size(),
        )

    def set_window_size(self, width: int, height: int) -> None:
        """Resize native window/surface cleanly without buffer scaling and relayout screens."""
        w = max(1080, int(width))
        h = max(700, int(height))
        try:
            self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        except pygame.error:
            self.screen = pygame.Surface((w, h))
        self._apply_window_resize(w, h)

    def _apply_window_resize(self, width: int, height: int) -> None:
        w = max(1080, int(width))
        h = max(700, int(height))
        self._last_window_size = (w, h)
        self.full_map_nav.set_width(w)
        self.full_map.layout(w, h)
        for scr in self.screens.values():
            if hasattr(scr, "on_resize"):
                scr.on_resize(w, h)
        if hasattr(self.interventions_panel, "on_resize"):
            self.interventions_panel.on_resize(w, h)

    def switch_screen(self, screen_id: str) -> None:
        if screen_id not in self.screens:
            self.toast.show(f"Unknown screen: {screen_id}", kind="error")
            return
        if self.full_map.active:
            self.full_map.exit()
        if screen_id != self.current_screen_id:
            self.toast.timer = 0.0
            if self.current_screen_id == SCREEN_STORM:
                self.audio_manager.stop_rain_ambience()
            if self.current_screen_id == SCREEN_STORM and screen_id in (
                SCREEN_PREPARATION,
                SCREEN_INTELLIGENCE,
                SCREEN_WHAT_IF,
            ):
                # Clear transient playback depths before running pre-storm predictions or prep
                self.city_state.reset_water_depths()
                self.city_state.touch_revision()
        if screen_id == SCREEN_WHAT_IF:
            self.visited_what_if = True
            self.what_if_screen.ensure_fresh()
        elif screen_id == SCREEN_INTELLIGENCE:
            self.visited_intelligence = True
            self.intelligence_screen.ensure_fresh()
        elif screen_id == SCREEN_RESULTS:
            self.results_screen.on_enter()
        elif screen_id == SCREEN_STORM and self.current_screen_id != SCREEN_STORM:
            self.storm_screen.reset_view()
        self.current_screen_id = screen_id

    def go_to_menu(self) -> None:
        self.switch_screen(SCREEN_MENU)

    def open_campaign_selection(self) -> None:
        self.switch_screen(SCREEN_CAMPAIGN)

    def start_new_mission(
        self,
        mission_id: Optional[str] = None,
        custom_rainfall_mm: Optional[float] = None,
    ) -> None:
        self.city_state.load_from_config()
        if mission_id is not None:
            mission = self.campaign_manager.get_mission(mission_id)
            if mission is not None:
                if not self.campaign_manager.is_mission_unlocked(mission.id):
                    self.toast.show(
                        f"{mission.title} is locked. Complete prerequisite mission with Bronze+ first.",
                        kind="warning",
                    )
                    self.switch_screen(SCREEN_CAMPAIGN)
                    return
                self.campaign_screen.selected_mission_id = mission.id
                rain = (
                    float(custom_rainfall_mm)
                    if (mission.custom_rainfall and custom_rainfall_mm is not None)
                    else float(mission.rainfall_mm)
                )
                rain = max(100.0, min(600.0, rain)) if mission.custom_rainfall else rain
                self.city_state.set_rainfall(rain)
                self.city_state.initial_budget_lakhs = int(mission.budget_lakhs)
                self.city_state.budget_lakhs = int(mission.budget_lakhs)
                baseline = self.campaign_manager.compute_baseline_metrics(
                    mission.id,
                    rain,
                    city_state=self.city_state,
                )
                self.city_state.active_mission_id = mission.id
                self.city_state.active_mission_title = mission.title
                self.city_state.active_mission_objective = mission.objective
                self.city_state.baseline_affected_households = int(baseline["baseline_affected_households"])
                self.city_state.action_log = [
                    f"{mission.short_title} started ({rain:.0f} mm) — baseline at risk: {self.city_state.baseline_affected_households:,} homes."
                ]
        self.interventions_panel.reset_ui_state()
        self.inspected_tile_manually = False
        self.visited_intelligence = False
        self.visited_what_if = False
        if not self.guided_tracker.skipped and self.preferences.guided_mode_enabled:
            self.guided_tracker.replay()
        self.prep_screen.reset_for_new_mission(show_briefing=True)
        self.what_if_screen.refresh_comparison(force_baseline=True)
        self.intelligence_screen.refresh_prediction()
        self.storm_screen.reset_view()
        self.active_session_started = True
        self.switch_screen(SCREEN_PREPARATION)
        self.toast.show(
            f"{self.city_state.active_mission_title} initialized — ₹{self.city_state.budget_lakhs}L ready.",
            kind="success",
        )

    def retry_current_mission(self) -> None:
        mid = self.city_state.active_mission_id
        rain = self.city_state.rainfall_mm if mid == "challenge" else None
        self.start_new_mission(mission_id=mid, custom_rainfall_mm=rain)

    def start_next_campaign_mission(self) -> None:
        next_id = self.campaign_manager.get_next_mission_id(self.city_state.active_mission_id)
        if next_id is None:
            self.switch_screen(SCREEN_CAMPAIGN)
            return
        self.start_new_mission(mission_id=next_id)

    def save_mission(self) -> None:
        try:
            self.city_state.save_to_file()
            self.toast.show("Scenario saved to data/saved_mission.json.", kind="success")
        except OSError as exc:
            self.toast.show(f"Failed to save scenario: {exc}", kind="error")

    def continue_mission(self) -> None:
        if not self.has_saved_or_active_game():
            self.toast.show("No saved mission found yet. Start a new mission first.", kind="warning")
            return
        if not self.active_session_started:
            loaded = self.city_state.load_from_file()
            if not loaded:
                self.toast.show(
                    "Saved mission file is invalid or incomplete. Please start a new mission.",
                    kind="error",
                )
                return
            self.interventions_panel.reset_ui_state()
            self.prep_screen.reset_for_new_mission(show_briefing=False)
            self.what_if_screen.refresh_comparison(force_baseline=True)
            self.intelligence_screen.refresh_prediction()
            self.storm_screen.reset_view()
            self.active_session_started = True
        self.switch_screen(SCREEN_PREPARATION)
        self.toast.show("Resuming mission.", kind="info")

    def quit_game(self) -> None:
        self.audio_manager.stop_rain_ambience()
        self.running = False

    def handle_events(self) -> None:
        current = self.screens[self.current_screen_id]
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.VIDEORESIZE:
                self._apply_window_resize(event.w, event.h)
                continue
            if self.full_map.active and self.full_map.handle_event(event, self.full_map_nav):
                continue
            current.handle_event(event)

    def update(self, dt: float) -> None:
        self.toast.update(dt)
        self.guided_tracker.sync_from_state(
            inspected=self.inspected_tile_manually,
            visited_intel=self.visited_intelligence,
            in_placement=self.interventions_panel.is_placement_mode(),
            deployed_count=len(self.city_state.intervention_history),
            visited_what_if=self.visited_what_if,
            plan_locked=bool(self.city_state.plan_locked),
            storm_complete=bool(self.storm_screen.is_complete),
        )
        cur_size = self.screen.get_size()
        if cur_size != self._last_window_size:
            self._apply_window_resize(cur_size[0], cur_size[1])
        if self.full_map.active:
            if self.current_screen_id == SCREEN_STORM:
                self.storm_screen.update_simulation_only(dt)
            self.full_map.update(dt, self.full_map_nav)
            return
        self.screens[self.current_screen_id].update(dt)

    def draw(self) -> None:
        cur_size = self.screen.get_size()
        if cur_size != self._last_window_size:
            self._apply_window_resize(cur_size[0], cur_size[1])
        if self.full_map.active:
            self.full_map.draw(self.screen, self.full_map_nav)
        else:
            self.screens[self.current_screen_id].draw(self.screen)
        self.toast.draw(self.screen)
        pygame.display.flip()

    def run(self, max_frames: Optional[int] = None) -> int:
        """Run the main non-blocking game loop. Returns number of rendered frames."""
        frames = 0
        try:
            while self.running:
                dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
                self.handle_events()
                self.update(dt)
                self.draw()
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            self.audio_manager.cleanup()
            clear_font_cache()
            pygame.quit()
        return frames


def main() -> None:
    game = FloodlineGame()
    game.run()


if __name__ == "__main__":
    main()
