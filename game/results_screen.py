"""Screen 7: Post-Storm Mission Evaluation, Medals, and City Resilience Results."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
import pygame

from game.campaign import (
    CampaignManager,
    MEDAL_BRONZE,
    MEDAL_CHALLENGE,
    MEDAL_FAILED,
    MEDAL_GOLD,
    MEDAL_PRACTICE,
    MEDAL_SILVER,
    MEDAL_UNSCORED,
)
from game.city_map import DISTRICT_ACCENTS
from game.game_state import CityState
from game.settings import COLORS, SCREEN_CAMPAIGN, SCREEN_MENU, SCREEN_PREPARATION, WINDOW_WIDTH, get_font
from game.ui_components import Button, draw_badge, draw_panel, draw_text_wrapped
from simulation.flood_engine import run_flood_simulation


MEDAL_BADGE_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    MEDAL_GOLD: ((78, 60, 14), (250, 204, 21)),
    MEDAL_SILVER: ((44, 58, 84), (203, 213, 225)),
    MEDAL_BRONZE: ((72, 42, 22), (251, 146, 60)),
    MEDAL_FAILED: ((84, 24, 30), COLORS.DANGER),
    MEDAL_PRACTICE: ((18, 54, 78), COLORS.ACCENT_BLUE),
    MEDAL_CHALLENGE: ((52, 32, 84), COLORS.DISTRICT_CENTRAL),
    MEDAL_UNSCORED: ((32, 42, 62), COLORS.TEXT_SECONDARY),
}


class ResultsScreen:
    """Mission outcome & resilience screen backed strictly by the numerical simulator."""

    def __init__(
        self,
        city_state: CityState,
        on_new_mission: Callable[[], None],
        on_navigate: Callable[[str], None],
        on_play_sfx: Optional[Callable[[str], None]] = None,
        campaign_manager: Optional[CampaignManager] = None,
        on_retry_mission: Optional[Callable[[], None]] = None,
        on_next_mission: Optional[Callable[[], None]] = None,
    ) -> None:
        self.city_state = city_state
        self.on_new_mission = on_new_mission
        self.on_navigate = on_navigate
        self.on_play_sfx = on_play_sfx
        self.campaign_manager = campaign_manager or CampaignManager()
        self.on_retry_mission = on_retry_mission
        self.on_next_mission = on_next_mission

        self._anim_score = 0.0
        self._baseline_summary: Optional[dict[str, Any]] = None
        self._baseline_cache_key: Optional[tuple[int, float]] = None
        self._evaluation: Optional[dict[str, Any]] = None
        self._recorded_storm_id: Optional[int] = None

        self.btn_retry_mission = Button(
            rect=pygame.Rect(24, 676, 186, 48),
            text="Retry Mission",
            on_click=self._handle_retry_mission,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=14,
        )
        self.btn_next_mission = Button(
            rect=pygame.Rect(224, 676, 216, 48),
            text="Next Mission",
            on_click=self._handle_next_mission,
            bg_color=(18, 92, 68),
            hover_color=(24, 122, 92),
            border_color=COLORS.ACCENT_GREEN_BRIGHT,
            font_size=14,
        )
        self.btn_campaign = Button(
            rect=pygame.Rect(454, 676, 186, 48),
            text="Campaign Map",
            on_click=lambda: self.on_navigate(SCREEN_CAMPAIGN),
            font_size=13,
        )
        self.btn_retry = Button(
            rect=pygame.Rect(654, 676, 196, 48),
            text="Adjust City Strategy",
            on_click=lambda: self.on_navigate(SCREEN_PREPARATION),
            bg_color=COLORS.PANEL_ALT,
            hover_color=COLORS.PANEL_HOVER,
            font_size=13,
        )
        self.btn_new = Button(
            rect=pygame.Rect(864, 676, 190, 48),
            text="New Freeplay",
            on_click=self.on_new_mission,
            font_size=13,
        )
        self.btn_menu = Button(
            rect=pygame.Rect(1068, 676, 188, 48),
            text="Main Menu",
            on_click=lambda: self.on_navigate(SCREEN_MENU),
            font_size=13,
        )
        self.buttons = [
            self.btn_retry_mission,
            self.btn_next_mission,
            self.btn_campaign,
            self.btn_retry,
            self.btn_new,
            self.btn_menu,
        ]
        self._win_w = WINDOW_WIDTH
        self._win_h = 760

    def on_resize(self, win_w: int, win_h: int) -> None:
        self._win_w = max(1080, int(win_w))
        self._win_h = max(700, int(win_h))
        by = self._win_h - 68
        gap = 12
        avail = self._win_w - 48 - gap * 5
        weights = [0.15, 0.18, 0.15, 0.17, 0.17, 0.18]
        x = 24
        for btn, w_frac in zip(self.buttons, weights):
            bw = int(avail * w_frac)
            btn.rect = pygame.Rect(x, by, bw, 48)
            x += bw + gap

    @property
    def evaluation(self) -> Optional[dict[str, Any]]:
        return self._evaluation

    def _handle_retry_mission(self) -> None:
        if self.on_retry_mission is not None:
            self.on_retry_mission()
        else:
            self.on_new_mission()

    def _handle_next_mission(self) -> None:
        if self.on_next_mission is not None:
            self.on_next_mission()
        else:
            self.on_navigate(SCREEN_CAMPAIGN)

    def on_enter(self) -> None:
        """Reset animation, evaluate mission medal & household stats, and record progression once."""
        self._anim_score = 0.0
        self._baseline_summary = None
        self._baseline_cache_key = None
        self._evaluation = None
        self._refresh_baseline_summary()
        self._evaluate_and_record(record_progress=True)
        if self.on_play_sfx is not None and isinstance(self.city_state.storm_results, dict):
            ev = self._evaluation or {}
            medal = str(ev.get("medal", "")).upper()
            score = float(self.city_state.storm_results.get("resilience_score", 0))
            if medal in (MEDAL_GOLD, MEDAL_SILVER) or score >= 65.0:
                cue = "success"
            elif medal == MEDAL_FAILED or score < 45.0:
                cue = "critical"
            else:
                cue = "warning"
            self.on_play_sfx(cue)

    def _refresh_baseline_summary(self) -> None:
        key = (id(self.city_state.baseline_grid_snapshot), self.city_state.rainfall_mm)
        if self._baseline_summary is not None and self._baseline_cache_key == key:
            return
        try:
            sim = run_flood_simulation(
                self.city_state.to_baseline_city_state_dict(),
                rainfall_mm=self.city_state.rainfall_mm,
                steps=12,
            )
            self._baseline_summary = sim.get("summary")
            self._baseline_cache_key = key
        except Exception:
            self._baseline_summary = None

    def _evaluate_and_record(self, record_progress: bool = False) -> dict[str, Any]:
        summary = self._get_summary()
        base = self._baseline_summary
        baseline_metrics = (
            {
                "rainfall_mm": self.city_state.rainfall_mm,
                "baseline_affected_households": int(base["households_affected"]),
                "baseline_flooded_tiles": int(base["flooded_tiles"]),
                "baseline_flooded_buildings": int(base["flooded_buildings"]),
                "baseline_flooded_roads": int(base["flooded_roads"]),
                "baseline_resilience_score": int(base["resilience_score"]),
            }
            if isinstance(base, dict)
            else None
        )
        ev = self.campaign_manager.evaluate_mission_outcome(
            self.city_state.active_mission_id,
            self.city_state,
            summary,
            baseline_metrics=baseline_metrics,
        )
        self._evaluation = ev
        storm_key = (id(self.city_state.storm_results), int(self.city_state.revision))
        if (
            record_progress
            and isinstance(self.city_state.storm_results, dict)
            and self.city_state.active_mission_id
            and self._recorded_storm_id != storm_key
        ):
            self._recorded_storm_id = storm_key
            self.campaign_manager.record_mission_result(
                self.city_state.active_mission_id,
                ev,
                rainfall_mm=self.city_state.rainfall_mm,
            )
        return ev

    def handle_event(self, event: pygame.event.Event) -> None:
        for btn in self.buttons:
            btn.handle_event(event)

    def update(self, dt: float) -> None:
        summary = self._get_summary()
        target = float(summary["resilience_score"])
        self._anim_score += (target - self._anim_score) * min(1.0, dt * 6.0)

        next_id = self.campaign_manager.get_next_mission_id(self.city_state.active_mission_id)
        if next_id is not None:
            next_m = self.campaign_manager.get_mission(next_id)
            self.btn_next_mission.enabled = True
            self.btn_next_mission.text = f"Next: {next_m.short_title}" if next_m else "Next Mission"
        else:
            self.btn_next_mission.enabled = False
            self.btn_next_mission.text = "Next Mission Locked"
        self.btn_retry.text = "Inspect City Map" if self.city_state.plan_locked else "Adjust City Strategy"

        mouse_pos = pygame.mouse.get_pos()
        for btn in self.buttons:
            btn.update(dt, mouse_pos)

    def _get_summary(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "land_tiles": 202,
            "flooded_tiles": 0,
            "flooded_roads": 0,
            "flooded_buildings": 0,
            "total_households": 1431,
            "households_affected": 0,
            "total_population": 5724,
            "population_protected": 5724,
            "budget_remaining_lakhs": self.city_state.budget_lakhs,
            "infrastructure_damage_lakhs": 0.0,
            "resilience_score": 100,
            "district_metrics": {},
            "is_demo": True,
            "source": "DEMO_PLACEHOLDER",
            "fallback_reason": None,
        }
        if isinstance(self.city_state.storm_results, dict):
            merged = dict(defaults)
            for k, v in self.city_state.storm_results.items():
                if v is not None or k not in merged:
                    merged[k] = v
            return merged
        return defaults

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(COLORS.BG_DEEP)
        self._refresh_baseline_summary()
        summary = self._get_summary()
        base = self._baseline_summary
        ev = self._evaluate_and_record(record_progress=False)

        if surface.get_size() != (self._win_w, self._win_h):
            self.on_resize(*surface.get_size())
        score = int(summary["resilience_score"])
        grade, _, grade_color = self._score_grade(score)
        medal = str(ev["medal"])
        medal_bg, medal_fg = MEDAL_BADGE_COLORS.get(medal, ((32, 42, 62), COLORS.TEXT_SECONDARY))

        # Top Header Banner + Official Medal Badge
        header = pygame.Rect(24, 16, self._win_w - 48, 84)
        draw_panel(surface, header, bg_color=COLORS.BG_NAVY, border_color=COLORS.BORDER_BRIGHT, accent_color=medal_fg)
        surface.blit(
            get_font(22, bold=True).render(
                f"MONSOON IMPACT REPORT  •  {self.city_state.active_mission_title.upper()}",
                True,
                COLORS.TEXT_PRIMARY,
            ),
            (42, 28),
        )
        is_demo = bool(summary.get("is_demo", True))
        sub_msg = (
            "SIMULATED DEMO OUTCOME — Temporary demo values."
            if is_demo
            else f"OFFICIAL NUMERICAL SIMULATOR ({summary.get('source', 'ENGINE')}) • Rainfall: {self.city_state.rainfall_mm:.0f} mm"
        )
        surface.blit(
            get_font(12, bold=True).render(
                sub_msg,
                True,
                COLORS.WARNING if is_demo else COLORS.ACCENT_GREEN_BRIGHT,
            ),
            (42, 62),
        )

        if ev["scored"]:
            medal_label = f"{medal} MEDAL  •  {ev['protection_rate']:.1f}% PROTECTED"
        elif ev["zero_baseline"]:
            medal_label = "UNSCORED • ZERO BASELINE EXPOSURE"
        elif medal == MEDAL_PRACTICE:
            medal_label = "PRACTICE DRILL COMPLETE"
        elif medal == MEDAL_CHALLENGE:
            medal_label = f"CHALLENGE COMPLETE • {ev['protection_rate']:.1f}% PROTECTED"
        else:
            medal_label = "FREEPLAY EVALUATION"

        m_font = get_font(13, bold=True)
        mw = m_font.size(medal_label)[0] + 24
        draw_badge(surface, (header.right - mw - 18, header.y + 26), medal_label, medal_bg, medal_fg, font_size=13)

        # Left Hero Evaluation Panel (Resilience + Household Protection + Feedback/Risks)
        hero = pygame.Rect(24, 112, 412, 336)
        draw_panel(surface, hero, header_title="Mission Evaluation & Guidance", accent_color=medal_fg)

        center = (hero.x + 92, hero.y + 106)
        ring_radius = 52
        pygame.draw.circle(surface, COLORS.BG_DEEP, center, ring_radius)
        pygame.draw.circle(surface, COLORS.BORDER, center, ring_radius, width=8)
        self._draw_smooth_arc(surface, center, ring_radius - 4, self._anim_score / 100.0, grade_color, thickness=8)

        score_surf = get_font(30, bold=True).render(str(int(round(self._anim_score))), True, COLORS.TEXT_PRIMARY)
        surface.blit(score_surf, (center[0] - score_surf.get_width() // 2, center[1] - 20))
        of_surf = get_font(12, bold=True).render(f"GRADE {grade}", True, grade_color)
        surface.blit(of_surf, (center[0] - of_surf.get_width() // 2, center[1] + 12))

        stats_x = hero.x + 164
        surface.blit(get_font(12, bold=True).render("HOUSEHOLD PROTECTION RATE", True, COLORS.TEXT_SECONDARY), (stats_x, hero.y + 44))
        surface.blit(get_font(26, bold=True).render(f"{ev['protection_rate']:.1f}%", True, medal_fg), (stats_x, hero.y + 62))
        surface.blit(
            get_font(12, bold=True).render(
                f"Protected: {ev['households_protected']:,} / {ev['baseline_affected_households']:,}",
                True,
                COLORS.TEXT_PRIMARY,
            ),
            (stats_x, hero.y + 98),
        )
        surface.blit(
            get_font(12).render(
                f"Spent: ₹{ev['total_spent_lakhs']}L • Left: ₹{ev['remaining_budget_lakhs']}L",
                True,
                COLORS.ACCENT_GREEN_BRIGHT,
            ),
            (stats_x, hero.y + 122),
        )
        surface.blit(
            get_font(12).render(
                f"Relocated Homes: {ev['relocated_households']:,}",
                True,
                COLORS.ACCENT_BLUE,
            ),
            (stats_x, hero.y + 144),
        )

        # Remaining Risks + Commissioner Feedback boxes inside Hero
        risk_box = pygame.Rect(hero.x + 14, hero.y + 178, hero.width - 28, 66)
        pygame.draw.rect(surface, COLORS.PANEL_ALT, risk_box, border_radius=8)
        pygame.draw.rect(surface, COLORS.WARNING, risk_box, width=1, border_radius=8)
        surface.blit(get_font(12, bold=True).render("REMAINING FLOOD RISKS", True, COLORS.WARNING), (risk_box.x + 10, risk_box.y + 6))
        draw_text_wrapped(
            surface,
            str(ev["remaining_risks"]),
            get_font(12),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(risk_box.x + 10, risk_box.y + 24, risk_box.width - 20, 38),
            line_spacing=2,
        )

        fb_box = pygame.Rect(hero.x + 14, hero.y + 252, hero.width - 28, 72)
        pygame.draw.rect(surface, (16, 42, 58), fb_box, border_radius=8)
        pygame.draw.rect(surface, COLORS.ACCENT_BLUE, fb_box, width=1, border_radius=8)
        surface.blit(get_font(12, bold=True).render("COMMISSIONER FEEDBACK", True, COLORS.ACCENT_BLUE), (fb_box.x + 10, fb_box.y + 6))
        draw_text_wrapped(
            surface,
            str(ev["commissioner_feedback"]),
            get_font(12),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(fb_box.x + 10, fb_box.y + 24, fb_box.width - 20, 44),
            line_spacing=2,
        )

        # Right KPI Cards Grid: Row 1 = Household Protection Metrics; Row 2 = Physical Flood Metrics
        land_total = summary.get("land_tiles", 202)
        tiles_sub = (
            f"vs {base['flooded_tiles']} baseline ({ev['flooded_tiles'] - base['flooded_tiles']:+d} physical)"
            if base is not None
            else "Land tiles >= 0.45m depth"
        )
        hh_sub = f"Baseline {ev['baseline_affected_households']:,} -> Prepared {ev['prepared_affected_households']:,}"
        dmg_sub = (
            f"Infra damage: ₹{summary['infrastructure_damage_lakhs']:.1f}L (vs ₹{base['infrastructure_damage_lakhs']:.1f}L)"
            if base is not None
            else f"Infra damage: ₹{summary['infrastructure_damage_lakhs']:.1f}L"
        )

        kpis = [
            ("Households Protected", f"{ev['households_protected']:,}", hh_sub, COLORS.ACCENT_GREEN_BRIGHT, 26),
            ("Protection Percentage", f"{ev['protection_rate']:.1f}%", f"Medal: {medal} • Simulator basis", medal_fg, 26),
            ("Relocated Households", f"{ev['relocated_households']:,} Hms", f"Evacuated safely • {ev['flooded_homes']} homes flooded", COLORS.ACCENT_BLUE, 24),
            ("Flooded Land Tiles", f"{ev['flooded_tiles']} / {land_total}", tiles_sub, COLORS.ACCENT_BLUE, 25),
            ("Flooded Roads & Homes", f"{ev['flooded_roads']} Rds • {ev['flooded_homes']} Hms", dmg_sub, COLORS.WARNING, 21),
            ("Budget & Resilience", f"₹{ev['remaining_budget_lakhs']}L Left", f"Spent ₹{ev['total_spent_lakhs']}L • Score {score}/100", COLORS.ACCENT_TEAL, 24),
        ]
        kpis_avail_w = self._win_w - 450 - 24
        card_w = (kpis_avail_w - 28) // 3
        card_h = 160
        for idx, (label, val, sub, col, val_size) in enumerate(kpis):
            col_i = idx % 3
            row_i = idx // 3
            rect = pygame.Rect(450 + col_i * (card_w + 14), 112 + row_i * (card_h + 16), card_w, card_h)
            draw_panel(surface, rect, bg_color=COLORS.PANEL_ALT, radius=12, accent_color=col)
            surface.blit(get_font(13, bold=True).render(label, True, COLORS.TEXT_SECONDARY), (rect.x + 16, rect.y + 18))
            surface.blit(get_font(val_size, bold=True).render(val, True, col), (rect.x + 16, rect.y + 54))
            sub_font = get_font(12)
            sub_txt = sub
            while sub_font.size(sub_txt)[0] > rect.width - 32 and len(sub_txt) > 10:
                sub_txt = sub_txt[:-4] + "..."
            surface.blit(sub_font.render(sub_txt, True, COLORS.TEXT_MUTED), (rect.x + 16, rect.y + 114))

        # District Breakdown Strip
        dist_h = max(194, (self._win_h - 84) - 462)
        dist_panel = pygame.Rect(24, 462, self._win_w - 48, dist_h)
        draw_panel(surface, dist_panel, header_title="District-by-District Outcome", accent_color=COLORS.ACCENT_BLUE)
        dm_all = summary.get("district_metrics", {})
        b_dm_all = base.get("district_metrics", {}) if base is not None else {}
        dw = (dist_panel.width - 64) // 3
        for idx, d in enumerate(self.city_state.districts):
            card = pygame.Rect(dist_panel.x + 16 + idx * (dw + 16), dist_panel.y + 44, dw, 136)
            accent = DISTRICT_ACCENTS.get(d.id, COLORS.ACCENT_BLUE)
            draw_panel(surface, card, bg_color=COLORS.PANEL_ALT, radius=10, accent_color=accent)
            dm = dm_all.get(
                d.id,
                {"flooded_tiles": 0, "land_tiles": 75, "households_affected": 0, "max_depth_m": 0.0, "mean_depth_m": 0.0},
            )
            b_dm = b_dm_all.get(d.id)
            surface.blit(get_font(15, bold=True).render(d.name, True, accent), (card.x + 14, card.y + 12))
            tile_line = f"Submerged Land Cells: {dm['flooded_tiles']} / {dm.get('land_tiles', 75)}"
            if b_dm is not None:
                tile_line += f" (vs {b_dm['flooded_tiles']})"
            lines = [
                tile_line,
                f"Households Affected: {dm['households_affected']}",
                f"Mean / Peak Depth: {dm['mean_depth_m']:.2f}m / {dm['max_depth_m']:.2f}m",
            ]
            y = card.y + 44
            for ln in lines:
                surface.blit(get_font(13).render(ln, True, COLORS.TEXT_PRIMARY), (card.x + 14, y))
                y += 26

        for btn in self.buttons:
            btn.draw(surface)

    @staticmethod
    def _draw_smooth_arc(
        surface: pygame.Surface,
        center: tuple[int, int],
        radius: int,
        ratio: float,
        color: tuple[int, int, int],
        thickness: int = 8,
    ) -> None:
        """Draw a gap-free circular progress arc clockwise from 12 o'clock."""
        clamped = max(0.01, min(1.0, ratio))
        steps = max(12, int(72 * clamped))
        start_angle = -math.pi / 2.0
        end_angle = start_angle + clamped * 2.0 * math.pi
        points = []
        for i in range(steps + 1):
            ang = start_angle + (end_angle - start_angle) * (i / float(steps))
            px = int(round(center[0] + math.cos(ang) * radius))
            py = int(round(center[1] + math.sin(ang) * radius))
            points.append((px, py))
        if len(points) >= 2:
            pygame.draw.lines(surface, color, False, points, thickness)
            cap_r = max(2, thickness // 2)
            for pt in points[::3]:
                pygame.draw.circle(surface, color, pt, cap_r)
            pygame.draw.circle(surface, color, points[0], cap_r)
            pygame.draw.circle(surface, color, points[-1], cap_r)

    @staticmethod
    def _score_grade(score: int) -> tuple[str, str, tuple[int, int, int]]:
        if score >= 85:
            return "A+", "Exemplary Monsoon Resilience", COLORS.ACCENT_GREEN_BRIGHT
        if score >= 70:
            return "A", "Strong Flood Preparedness", COLORS.ACCENT_GREEN
        if score >= 55:
            return "B", "Moderate City Protection", COLORS.ACCENT_BLUE
        if score >= 40:
            return "C", "High Vulnerability Remaining", COLORS.WARNING
        return "D", "Severe Flood Impact", COLORS.DANGER
