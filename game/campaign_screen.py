"""Strategy Campaign Selection Screen for FLOODLINE AI (Phase 4.6)."""

from __future__ import annotations

from typing import Callable, Optional
import pygame

from game.campaign import (
    CampaignManager,
    CampaignMission,
    MEDAL_BRONZE,
    MEDAL_FAILED,
    MEDAL_GOLD,
    MEDAL_SILVER,
)
from game.settings import (
    COLORS,
    SCREEN_MENU,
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
)


MEDAL_STYLES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    MEDAL_GOLD: ((78, 60, 14), (250, 204, 21)),
    MEDAL_SILVER: ((44, 58, 84), (203, 213, 225)),
    MEDAL_BRONZE: ((72, 42, 22), (251, 146, 60)),
    MEDAL_FAILED: ((72, 22, 28), COLORS.DANGER),
}


class CampaignSelectionScreen:
    """Interactive Campaign Mode selector: Practice, Missions 1-3, and Commissioner's Challenge."""

    def __init__(
        self,
        campaign_manager: CampaignManager,
        toast: ToastManager,
        on_start_mission: Callable[[str, Optional[float]], None],
        on_navigate: Callable[[str], None],
        on_play_sfx: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.campaign_manager = campaign_manager
        self.toast = toast
        self.on_start_mission = on_start_mission
        self.on_navigate = on_navigate
        self.on_play_sfx = on_play_sfx

        self.selected_mission_id: str = "mission_1"
        self.challenge_rainfall_mm: float = float(self.campaign_manager.challenge_last_rainfall_mm)
        self._hover_idx: Optional[int] = None

        self.list_panel = pygame.Rect(40, 96, 684, 624)
        self.detail_panel = pygame.Rect(742, 96, 498, 624)

        self.card_rects: list[pygame.Rect] = []
        card_y = self.list_panel.y + 48
        for _ in self.campaign_manager.missions:
            self.card_rects.append(pygame.Rect(self.list_panel.x + 18, card_y, 648, 102))
            card_y += 112

        # Challenge custom rainfall controls (only visible/enabled when challenge unlocked & selected)
        ctrl_y = self.detail_panel.y + 392
        self.challenge_presets = (100.0, 195.0, 300.0, 450.0, 600.0)
        self.btn_challenge_presets: list[Button] = []
        for idx, rain in enumerate(self.challenge_presets):
            self.btn_challenge_presets.append(
                Button(
                    rect=pygame.Rect(self.detail_panel.x + 20 + idx * 92, ctrl_y, 84, 32),
                    text=f"{int(rain)} mm",
                    on_click=lambda r=rain: self._set_challenge_rainfall(r),
                    font_size=12,
                    radius=7,
                )
            )
        self.btn_rain_minus = Button(
            rect=pygame.Rect(self.detail_panel.x + 20, ctrl_y + 42, 74, 32),
            text="-25 mm",
            on_click=lambda: self._adjust_challenge_rainfall(-25.0),
            font_size=12,
            radius=7,
        )
        self.btn_rain_plus = Button(
            rect=pygame.Rect(self.detail_panel.right - 94, ctrl_y + 42, 74, 32),
            text="+25 mm",
            on_click=lambda: self._adjust_challenge_rainfall(25.0),
            font_size=12,
            radius=7,
        )

        self.btn_launch = Button(
            rect=pygame.Rect(self.detail_panel.x + 20, self.detail_panel.bottom - 70, self.detail_panel.width - 40, 50),
            text="Start Selected Mission",
            on_click=self._launch_selected,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=16,
        )
        self.btn_back = Button(
            rect=pygame.Rect(WINDOW_WIDTH - 210, 26, 170, 40),
            text="Back to Menu",
            on_click=lambda: self.on_navigate(SCREEN_MENU),
            font_size=13,
        )

    def _emit_sfx(self, name: str) -> None:
        if self.on_play_sfx is not None:
            self.on_play_sfx(name)

    def select_mission(self, mission_id: str) -> bool:
        mission = self.campaign_manager.get_mission(mission_id)
        if mission is None:
            return False
        if not self.campaign_manager.is_mission_unlocked(mission_id):
            reqs = ", ".join(
                (self.campaign_manager.get_mission(rid).short_title if self.campaign_manager.get_mission(rid) else rid)
                for rid in mission.requires_completed_ids
            )
            self._emit_sfx("warning")
            self.toast.show(
                f"{mission.title} is locked. Earn Bronze or better in {reqs} to unlock.",
                kind="warning",
                duration=2.6,
            )
            return False
        self.selected_mission_id = mission_id
        self._emit_sfx("click")
        return True

    def _set_challenge_rainfall(self, rainfall_mm: float) -> None:
        self.challenge_rainfall_mm = max(100.0, min(600.0, float(rainfall_mm)))
        self._emit_sfx("click")

    def _adjust_challenge_rainfall(self, delta: float) -> None:
        self._set_challenge_rainfall(self.challenge_rainfall_mm + delta)

    def _selected_mission(self) -> CampaignMission:
        return (
            self.campaign_manager.get_mission(self.selected_mission_id)
            or self.campaign_manager.missions[1]
        )

    def _launch_selected(self) -> None:
        mission = self._selected_mission()
        if not self.campaign_manager.is_mission_unlocked(mission.id):
            self.select_mission(mission.id)
            return
        self._emit_sfx("click")
        rain = self.challenge_rainfall_mm if mission.custom_rainfall else None
        self.on_start_mission(mission.id, rain)

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.on_navigate(SCREEN_MENU)
                return
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._launch_selected()
                return

        self.btn_back.handle_event(event)
        self.btn_launch.handle_event(event)

        selected = self._selected_mission()
        if selected.custom_rainfall and self.campaign_manager.is_mission_unlocked(selected.id):
            for btn in (*self.btn_challenge_presets, self.btn_rain_minus, self.btn_rain_plus):
                btn.handle_event(event)

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            for mission, rect in zip(self.campaign_manager.missions, self.card_rects):
                if rect.collidepoint(event.pos):
                    self.select_mission(mission.id)
                    return

    def update(self, dt: float) -> None:
        mouse_pos = pygame.mouse.get_pos()
        self._hover_idx = None
        for idx, rect in enumerate(self.card_rects):
            if rect.collidepoint(mouse_pos):
                self._hover_idx = idx

        selected = self._selected_mission()
        unlocked = self.campaign_manager.is_mission_unlocked(selected.id)
        self.btn_launch.enabled = unlocked
        self.btn_launch.text = f"Start {selected.short_title}" if unlocked else "Locked Mission"

        self.btn_back.update(dt, mouse_pos)
        self.btn_launch.update(dt, mouse_pos)
        if selected.custom_rainfall and unlocked:
            for btn, rain in zip(self.btn_challenge_presets, self.challenge_presets):
                btn.active = abs(self.challenge_rainfall_mm - rain) < 0.5
                btn.update(dt, mouse_pos)
            self.btn_rain_minus.update(dt, mouse_pos)
            self.btn_rain_plus.update(dt, mouse_pos)

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(COLORS.BG_DEEP)

        # Header
        surface.blit(
            get_font(28, bold=True).render("CAMPAIGN SELECTION — NAVAPUR", True, COLORS.TEXT_PRIMARY),
            (40, 22),
        )
        surface.blit(
            get_font(13).render(
                "Protect maximum households under ₹120L budgets. Earn Bronze (5%+) on each mission to unlock escalating storms.",
                True,
                COLORS.TEXT_SECONDARY,
            ),
            (40, 58),
        )
        self.btn_back.draw(surface)

        # Left Mission List Panel
        draw_panel(
            surface,
            self.list_panel,
            header_title="Campaign Stages & Drills",
            accent_color=COLORS.ACCENT_BLUE,
        )

        for idx, (mission, rect) in enumerate(zip(self.campaign_manager.missions, self.card_rects)):
            unlocked = self.campaign_manager.is_mission_unlocked(mission.id)
            selected = mission.id == self.selected_mission_id
            hovered = idx == self._hover_idx

            bg = (
                (22, 54, 92)
                if selected
                else COLORS.PANEL_HOVER
                if (hovered and unlocked)
                else COLORS.PANEL_ALT
                if unlocked
                else (14, 19, 32)
            )
            border = (
                COLORS.ACCENT_BLUE
                if selected
                else COLORS.ACCENT_GREEN
                if unlocked
                else COLORS.BORDER
            )
            pygame.draw.rect(surface, bg, rect, border_radius=12)
            pygame.draw.rect(surface, border, rect, width=2 if selected else 1, border_radius=12)

            title_col = COLORS.TEXT_PRIMARY if unlocked else COLORS.TEXT_MUTED
            surface.blit(
                get_font(16, bold=True).render(mission.title, True, title_col),
                (rect.x + 16, rect.y + 14),
            )
            rain_lbl = (
                f"Custom {int(mission.min_rainfall_mm)}–{int(mission.max_rainfall_mm)} mm"
                if mission.custom_rainfall
                else f"{mission.rainfall_mm:.0f} mm Monsoon"
            )
            surface.blit(
                get_font(12).render(
                    f"{mission.subtitle}   •   Budget: ₹{mission.budget_lakhs}L   •   {rain_lbl}",
                    True,
                    COLORS.TEXT_SECONDARY if unlocked else COLORS.TEXT_MUTED,
                ),
                (rect.x + 16, rect.y + 42),
            )

            # Right status badge (Medal / Practice / Challenge / Locked)
            if not unlocked:
                badge_bg, badge_fg = (42, 28, 36), COLORS.TEXT_MUTED
                badge_txt = "LOCKED"
            elif mission.id == "practice":
                badge_bg, badge_fg = (18, 52, 76), COLORS.ACCENT_BLUE
                badge_txt = f"PRACTICE ({self.campaign_manager.practice_runs} runs)"
            elif mission.id == "challenge":
                badge_bg, badge_fg = (50, 32, 82), COLORS.DISTRICT_CENTRAL
                badge_txt = f"UNLOCKED ({self.campaign_manager.challenge_runs} runs)"
            else:
                rec = self.campaign_manager.get_mission_record(mission.id)
                if rec.best_medal in MEDAL_STYLES:
                    badge_bg, badge_fg = MEDAL_STYLES[rec.best_medal]
                    badge_txt = f"{rec.best_medal} • {rec.best_protection_rate:.1f}%"
                else:
                    badge_bg, badge_fg = (18, 62, 48), COLORS.ACCENT_GREEN_BRIGHT
                    badge_txt = "READY"

            b_font = get_font(12, bold=True)
            bw = b_font.size(badge_txt)[0] + 20
            draw_badge(surface, (rect.right - bw - 16, rect.y + 14), badge_txt, badge_bg, badge_fg, font_size=12)

            if mission.scored and unlocked:
                rec = self.campaign_manager.get_mission_record(mission.id)
                stat_txt = (
                    f"Best: {rec.best_households_protected:,} households protected ({rec.best_protection_rate:.1f}%) • {rec.attempts} attempt(s)"
                    if rec.attempts > 0
                    else "Not attempted yet — earn Bronze (5%+) to advance."
                )
                surface.blit(get_font(12).render(stat_txt, True, COLORS.ACCENT_GREEN_BRIGHT if rec.completed else COLORS.TEXT_SECONDARY), (rect.x + 16, rect.y + 70))
            elif not unlocked:
                reqs = ", ".join(
                    (self.campaign_manager.get_mission(r).short_title if self.campaign_manager.get_mission(r) else r)
                    for r in mission.requires_completed_ids
                )
                surface.blit(get_font(12).render(f"Requires Bronze or better in: {reqs}", True, COLORS.WARNING), (rect.x + 16, rect.y + 70))
            else:
                surface.blit(get_font(12).render("Unscored mode — separate from scored campaign medals.", True, COLORS.ACCENT_BLUE), (rect.x + 16, rect.y + 70))

        # Right Detail & Briefing Preview Panel
        m = self._selected_mission()
        unlocked = self.campaign_manager.is_mission_unlocked(m.id)
        active_rain = self.challenge_rainfall_mm if m.custom_rainfall else m.rainfall_mm
        baseline = self.campaign_manager.compute_baseline_metrics(m.id, active_rain)

        draw_panel(
            surface,
            self.detail_panel,
            header_title="Mission Briefing Preview",
            accent_color=COLORS.ACCENT_GREEN if unlocked else COLORS.WARNING,
        )
        surface.blit(get_font(20, bold=True).render(m.title, True, COLORS.TEXT_PRIMARY), (self.detail_panel.x + 20, self.detail_panel.y + 48))
        surface.blit(get_font(13).render(m.subtitle, True, COLORS.ACCENT_BLUE), (self.detail_panel.x + 20, self.detail_panel.y + 78))

        draw_text_wrapped(
            surface,
            m.objective,
            get_font(13),
            COLORS.TEXT_SECONDARY,
            pygame.Rect(self.detail_panel.x + 20, self.detail_panel.y + 108, self.detail_panel.width - 40, 62),
            line_spacing=3,
        )

        # Simulator baseline facts card
        facts = [
            ("Rainfall Forecast", f"{active_rain:.0f} mm (3-hour storm)"),
            ("Preparedness Budget", f"₹{m.budget_lakhs} Lakhs (fresh unlocked plan)"),
            ("Baseline Affected Homes", f"{baseline['baseline_affected_households']:,} households ({baseline['baseline_flooded_tiles']} flooded tiles)"),
        ]
        fy = self.detail_panel.y + 178
        for lbl, val in facts:
            row_box = pygame.Rect(self.detail_panel.x + 20, fy, self.detail_panel.width - 40, 34)
            pygame.draw.rect(surface, COLORS.PANEL_ALT, row_box, border_radius=8)
            pygame.draw.rect(surface, COLORS.BORDER, row_box, width=1, border_radius=8)
            surface.blit(get_font(12, bold=True).render(lbl, True, COLORS.TEXT_SECONDARY), (row_box.x + 12, row_box.y + 9))
            surface.blit(get_font(12, bold=True).render(val, True, COLORS.TEXT_PRIMARY), (row_box.x + 190, row_box.y + 9))
            fy += 40

        # Medals or Custom Rainfall Selector
        if m.scored and m.medals is not None:
            medal_box = pygame.Rect(self.detail_panel.x + 20, fy + 8, self.detail_panel.width - 40, 118)
            draw_panel(surface, medal_box, bg_color=COLORS.BG_NAVY, header_title="Official Household Protection Medals", radius=10)
            lines = [
                (f"GOLD Medal: >= {m.medals.gold_pct:.0f}% households protected", (250, 204, 21)),
                (f"SILVER Medal: {m.medals.silver_pct:.0f}%–{m.medals.gold_pct - 0.01:.2f}% protected", (203, 213, 225)),
                (f"BRONZE Medal: {m.medals.bronze_pct:.0f}%–{m.medals.silver_pct - 0.01:.2f}% protected (Pass)", (251, 146, 60)),
            ]
            ly = medal_box.y + 38
            for txt, col in lines:
                surface.blit(get_font(12, bold=True).render(txt, True, col), (medal_box.x + 14, ly))
                ly += 22
            if m.medal_note:
                draw_text_wrapped(
                    surface,
                    m.medal_note,
                    get_font(12),
                    COLORS.TEXT_MUTED,
                    pygame.Rect(self.detail_panel.x + 20, medal_box.bottom + 8, self.detail_panel.width - 40, 48),
                    line_spacing=2,
                )
        elif m.custom_rainfall:
            surface.blit(
                get_font(13, bold=True).render(f"Custom Challenge Rainfall: {self.challenge_rainfall_mm:.0f} mm", True, COLORS.ACCENT_GREEN_BRIGHT),
                (self.detail_panel.x + 20, self.detail_panel.y + 364),
            )
            for btn in (*self.btn_challenge_presets, self.btn_rain_minus, self.btn_rain_plus):
                btn.draw(surface)
        else:
            note_box = pygame.Rect(self.detail_panel.x + 20, fy + 10, self.detail_panel.width - 40, 86)
            pygame.draw.rect(surface, (16, 44, 66), note_box, border_radius=10)
            pygame.draw.rect(surface, COLORS.ACCENT_BLUE, note_box, width=1, border_radius=10)
            draw_text_wrapped(
                surface,
                "Practice Mode is unscored with calm 145 mm baseline rainfall (0 baseline flooded households). Complete it anytime to practice tools before Mission 1 (300 mm).",
                get_font(12),
                COLORS.TEXT_PRIMARY,
                pygame.Rect(note_box.x + 12, note_box.y + 12, note_box.width - 24, 62),
                line_spacing=3,
            )

        self.btn_launch.draw(surface)
