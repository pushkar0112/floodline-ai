"""Interactive 10-step How-to-Play tutorial modal for FLOODLINE AI (Phase 4.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional
import pygame

from game.settings import COLORS, WINDOW_HEIGHT, WINDOW_WIDTH, get_font
from game.ui_components import (
    Button,
    draw_badge,
    draw_panel,
    draw_progress_bar,
    draw_text_wrapped,
)


@dataclass(frozen=True)
class TutorialStep:
    number: int
    title: str
    category: str
    summary: str
    bullets: tuple[str, ...]
    tip: str
    diagram_kind: str


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        number=1,
        title="Navapur's North, Central & South Districts",
        category="City Geography",
        summary=(
            "Navapur is a 15x15 urban basin divided into three districts along a central "
            "north-to-south drainage canal spine."
        ),
        bullets=(
            "North District (Rows 0-4): Higher upland headwaters with residential blocks & green buffers.",
            "Central District (Rows 5-9): Dense transit hub, commercial core, and bridge crossings.",
            "South District (Rows 10-14): Low-lying coastal basin where runoff collects fastest.",
        ),
        tip="Elevation drives gravity runoff: water drains downhill toward low-lying South blocks.",
        diagram_kind="districts",
    ),
    TutorialStep(
        number=2,
        title="City Inspection & Tile Selection",
        category="Controls",
        summary=(
            "Inspect any block in Navapur before spending your limited ₹120 Lakh budget."
        ),
        bullets=(
            "Click any 2.5D building, road, park, or drain tile on the isometric map.",
            "Drag with the mouse to pan; use scroll wheel or +/-/0 buttons to zoom and fit.",
            "Check the Tile Inspector for elevation, drain clog status, households, and cost.",
        ),
        tip="Only eligible tile types light up for each flood intervention.",
        diagram_kind="inspect",
    ),
    TutorialStep(
        number=3,
        title="Monsoon Rainfall Scenarios (100-600 mm)",
        category="Weather Threats",
        summary=(
            "Test your city against escalating 3-hour storm intensities from light showers "
            "to catastrophic cloudbursts."
        ),
        bullets=(
            "Presets: 100 mm (Light), 145 mm (Forecast), 195 mm (Severe).",
            "Heavy Monsoon Presets: 300 mm (Heavy), 450 mm (Extreme), 600 mm (Catastrophic).",
            "Custom Input: Enter any exact value from 0 to 600 mm in the AI Intelligence Centre.",
        ),
        tip="All screens (Intelligence, What-If, Storm, and Results) stay synced to one rainfall value.",
        diagram_kind="rainfall",
    ),
    TutorialStep(
        number=4,
        title="Numerical Simulator vs General V2.1 vs Navapur V2.2",
        category="AI & Simulation Engines",
        summary=(
            "Choose between the authoritative physics solver and two experimental ONNX/PyTorch "
            "convolutional flood predictors."
        ),
        bullets=(
            "Numerical Simulator (Default): Exact 12-step conservation & downhill runoff physics.",
            "General CNN V2.1: Multi-city surrogate baseline (faster preview, higher Navapur error).",
            "Navapur CNN V2.2: Navapur fine-tuned surrogate preserving low-rain false-positive guardrails.",
        ),
        tip="Storm scoring and results always use the authoritative Numerical Simulator.",
        diagram_kind="models",
    ),
    TutorialStep(
        number=5,
        title="Understanding the Flood Risk & Depth Map",
        category="Risk Analysis",
        summary=(
            "Read both risk zones and continuous floodwater depth layers before committing funds."
        ),
        bullets=(
            "Dry (< 0.12 m): Safe passable streets and normal ground cover.",
            "Shallow (0.12-0.44 m): Street pooling and curb overflow; mild disruption.",
            "Moderate/Deep (>= 0.45 m): Threshold counting flooded homes, roads, and households.",
        ),
        tip="Look closely around the central canal banks and low Central/South junctions at >= 300 mm.",
        diagram_kind="risk_map",
    ),
    TutorialStep(
        number=6,
        title="Clean Drains (₹8 Lakhs)",
        category="Intervention 1 • Shortcut [1]",
        summary=(
            "Clear sediment and monsoon debris from clogged drainage tiles to restore flow."
        ),
        bullets=(
            "Eligible tiles: Clogged Drainage tiles (marked blocked in the inspector).",
            "Effect: Unclogs drain tile and restores local drainage throughput.",
            "Best value quick fix: ₹8L per tile lets you clear key bottlenecks across neighborhoods.",
        ),
        tip="Cleaning clogged drains near Central/South basins slows early shallow pooling.",
        diagram_kind="clean_drains",
    ),
    TutorialStep(
        number=7,
        title="Build Retention Pond (₹18 Lakhs)",
        category="Intervention 2 • Shortcut [2]",
        summary=(
            "Excavate engineered surge basins on empty plots or parks to capture peak stormwater."
        ),
        bullets=(
            "Eligible tiles: Empty plots or Park tiles not already converted.",
            "Effect: Boosts local absorption & detention storage, cutting spillover downstream.",
            "Trade-off: Higher cost (₹18L), so place upstream of dense residential clusters.",
        ),
        tip="Retention ponds paired with clean drains reduce peak depths during 300-450 mm storms.",
        diagram_kind="retention_pond",
    ),
    TutorialStep(
        number=8,
        title="Raise Road (₹12 Lakhs)",
        category="Intervention 3 • Shortcut [3]",
        summary=(
            "Elevate vulnerable asphalt corridors so emergency transport routes stay above floodwater."
        ),
        bullets=(
            "Eligible tiles: Road tiles that have not already been elevated.",
            "Effect: Raises local road surface elevation (+0.45 m effective bed) against inundation.",
            "Watch downstream spillover: higher barriers protect transport while redirecting runoff.",
        ),
        tip="Prioritize bridges and main arterial corridors in Central and South districts.",
        diagram_kind="raise_road",
    ),
    TutorialStep(
        number=9,
        title="Relocate Residents (₹15 Lakhs)",
        category="Intervention 4 • Shortcut [4]",
        summary=(
            "Evacuate exposed households from high-hazard homes when physical defenses cannot hold back "
            "extreme 450-600 mm surges."
        ),
        bullets=(
            "Eligible tiles: Occupied Residential tiles not already evacuated.",
            "Effect: Moves vulnerable households to safety (water physics still floods the physical structure).",
            "Crucial trade-off: Protects lives & lowers affected household count directly.",
        ),
        tip="Combine physical protection on key assets with strategic relocation in South low-lands.",
        diagram_kind="relocate",
    ),
    TutorialStep(
        number=10,
        title="What-If Comparison, Storm Simulation & Results",
        category="Verification",
        summary=(
            "Audit every rupee spent before facing the storm, then watch live 3-hour progression."
        ),
        bullets=(
            "What-If Screen: Side-by-side Original vs Prepared map, peak depth, and households saved.",
            "Storm Simulation: 12-step progressive monsoon playback with live pause/resume & telemetry.",
            "Results Screen: Final resilience score, district breakdown, and saved mission replay.",
        ),
        tip="You can press Save Mission at any time and resume later via Continue Mission.",
        diagram_kind="storm_results",
    ),
)


class InteractiveTutorialModal:
    """10-step visual interactive walkthrough modal usable from the Main Menu."""

    def __init__(
        self,
        on_close: Callable[[], None],
        on_play_sfx: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.on_close = on_close
        self.on_play_sfx = on_play_sfx
        self.steps = TUTORIAL_STEPS
        self.current_index = 0
        self._anim_time = 0.0

        self.modal_rect = pygame.Rect(WINDOW_WIDTH // 2 - 470, 72, 940, 616)
        self.btn_prev = Button(
            rect=pygame.Rect(self.modal_rect.x + 28, self.modal_rect.bottom - 62, 134, 42),
            text="Previous",
            on_click=self.prev_step,
            font_size=14,
        )
        self.btn_skip = Button(
            rect=pygame.Rect(self.modal_rect.centerx - 88, self.modal_rect.bottom - 62, 176, 42),
            text="Skip Tutorial",
            on_click=self.close,
            bg_color=COLORS.PANEL_ALT,
            hover_color=COLORS.PANEL_HOVER,
            border_color=COLORS.BORDER_BRIGHT,
            font_size=14,
        )
        self.btn_next = Button(
            rect=pygame.Rect(self.modal_rect.right - 190, self.modal_rect.bottom - 62, 162, 42),
            text="Next Step",
            on_click=self._next_or_finish,
            bg_color=COLORS.PRIMARY_BLUE,
            hover_color=COLORS.PRIMARY_BLUE_HOVER,
            border_color=COLORS.ACCENT_BLUE,
            font_size=14,
        )
        self.step_pills: list[tuple[int, pygame.Rect]] = []
        pill_w = 64
        gap = 8
        start_px = self.modal_rect.x + 28
        pill_y = self.modal_rect.y + 58
        for idx in range(len(self.steps)):
            self.step_pills.append(
                (idx, pygame.Rect(start_px + idx * (pill_w + gap), pill_y, pill_w, 28))
            )

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def current_step(self) -> TutorialStep:
        return self.steps[self.current_index]

    def reset(self) -> None:
        self.current_index = 0
        self._sync_buttons()

    def _emit_sfx(self, name: str) -> None:
        if self.on_play_sfx is not None:
            self.on_play_sfx(name)

    def _sync_buttons(self) -> None:
        self.btn_prev.enabled = self.current_index > 0
        if self.current_index >= len(self.steps) - 1:
            self.btn_next.text = "Finish Tutorial"
            self.btn_next.bg_color = (18, 92, 68)
            self.btn_next.hover_color = (24, 122, 92)
            self.btn_next.border_color = COLORS.ACCENT_GREEN_BRIGHT
        else:
            self.btn_next.text = "Next Step"
            self.btn_next.bg_color = COLORS.PRIMARY_BLUE
            self.btn_next.hover_color = COLORS.PRIMARY_BLUE_HOVER
            self.btn_next.border_color = COLORS.ACCENT_BLUE

    def go_to_step(self, index: int) -> None:
        clamped = max(0, min(len(self.steps) - 1, int(index)))
        if clamped != self.current_index:
            self.current_index = clamped
            self._sync_buttons()
            self._emit_sfx("click")

    def next_step(self) -> None:
        if self.current_index < len(self.steps) - 1:
            self.current_index += 1
            self._sync_buttons()
            self._emit_sfx("click")

    def prev_step(self) -> None:
        if self.current_index > 0:
            self.current_index -= 1
            self._sync_buttons()
            self._emit_sfx("click")

    def _next_or_finish(self) -> None:
        if self.current_index >= len(self.steps) - 1:
            self.close()
        else:
            self.next_step()

    def close(self) -> None:
        self._emit_sfx("click")
        self.on_close()

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle modal input events; return True if consumed."""
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.close()
                return True
            if event.key in (pygame.K_RIGHT, pygame.K_RETURN, pygame.K_SPACE):
                self._next_or_finish()
                return True
            if event.key == pygame.K_LEFT:
                self.prev_step()
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for idx, rect in self.step_pills:
                if rect.collidepoint(event.pos):
                    self.go_to_step(idx)
                    return True

        for btn in (self.btn_prev, self.btn_skip, self.btn_next):
            if btn.handle_event(event):
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and not self.modal_rect.collidepoint(event.pos):
            self.close()
            return True
        return True

    def update(self, dt: float) -> None:
        self._anim_time += dt
        self._sync_buttons()
        mouse_pos = pygame.mouse.get_pos()
        for btn in (self.btn_prev, self.btn_skip, self.btn_next):
            btn.update(dt, mouse_pos)

    def draw(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 214))
        surface.blit(overlay, (0, 0))

        step = self.current_step
        draw_panel(
            surface,
            self.modal_rect,
            bg_color=COLORS.BG_NAVY,
            border_color=COLORS.ACCENT_BLUE,
            radius=16,
            header_title=f"Commissioner Field Guide — Step {step.number} of {self.total_steps}",
            accent_color=COLORS.ACCENT_GREEN,
        )

        # Top step pills
        mouse_pos = pygame.mouse.get_pos()
        pill_font = get_font(12, bold=True)
        for idx, rect in self.step_pills:
            active = idx == self.current_index
            completed = idx < self.current_index
            hovered = rect.collidepoint(mouse_pos)
            bg = (
                COLORS.PRIMARY_BLUE
                if active
                else (22, 76, 62)
                if completed
                else COLORS.PANEL_HOVER
                if hovered
                else COLORS.PANEL
            )
            border = (
                COLORS.ACCENT_BLUE
                if active
                else COLORS.ACCENT_GREEN
                if completed
                else COLORS.BORDER_BRIGHT
                if hovered
                else COLORS.BORDER
            )
            pygame.draw.rect(surface, bg, rect, border_radius=8)
            pygame.draw.rect(surface, border, rect, width=1, border_radius=8)
            txt = pill_font.render(f"{idx + 1}", True, COLORS.TEXT_PRIMARY)
            surface.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

        # Left text panel
        left_rect = pygame.Rect(self.modal_rect.x + 28, self.modal_rect.y + 102, 470, 428)
        draw_panel(
            surface,
            left_rect,
            bg_color=COLORS.PANEL,
            border_color=COLORS.BORDER,
            radius=12,
        )
        draw_badge(
            surface,
            (left_rect.x + 18, left_rect.y + 16),
            step.category.upper(),
            bg_color=(24, 52, 92),
            text_color=COLORS.ACCENT_BLUE,
            font_size=11,
        )
        title_end_y = draw_text_wrapped(
            surface,
            step.title,
            get_font(20, bold=True),
            COLORS.TEXT_PRIMARY,
            pygame.Rect(left_rect.x + 18, left_rect.y + 48, left_rect.width - 36, 56),
            line_spacing=3,
        )
        summary_y = max(left_rect.y + 104, title_end_y + 8)
        summary_end_y = draw_text_wrapped(
            surface,
            step.summary,
            get_font(13),
            COLORS.TEXT_SECONDARY,
            pygame.Rect(left_rect.x + 18, summary_y, left_rect.width - 36, 70),
            line_spacing=3,
        )
        bullet_y = summary_end_y + 10
        bullet_font = get_font(13)
        for line in step.bullets:
            pygame.draw.circle(surface, COLORS.ACCENT_GREEN, (left_rect.x + 24, bullet_y + 9), 4)
            end_y = draw_text_wrapped(
                surface,
                line,
                bullet_font,
                COLORS.TEXT_PRIMARY,
                pygame.Rect(left_rect.x + 36, bullet_y, left_rect.width - 54, 54),
                line_spacing=3,
            )
            bullet_y = end_y + 8

        tip_box = pygame.Rect(left_rect.x + 16, left_rect.bottom - 72, left_rect.width - 32, 56)
        pygame.draw.rect(surface, (16, 48, 62), tip_box, border_radius=10)
        pygame.draw.rect(surface, COLORS.ACCENT_TEAL, tip_box, width=1, border_radius=10)
        draw_text_wrapped(
            surface,
            f"TIP: {step.tip}",
            get_font(12, bold=True),
            COLORS.ACCENT_GREEN_BRIGHT,
            pygame.Rect(tip_box.x + 12, tip_box.y + 8, tip_box.width - 24, tip_box.height - 14),
            line_spacing=2,
        )

        # Right interactive visual preview panel
        right_rect = pygame.Rect(left_rect.right + 18, left_rect.y, 396, 428)
        draw_panel(
            surface,
            right_rect,
            bg_color=(13, 21, 39),
            border_color=COLORS.BORDER_BRIGHT,
            radius=12,
            header_title="Visual Demonstration",
            accent_color=COLORS.ACCENT_BLUE,
        )
        self._draw_visual_demo(surface, right_rect, step.diagram_kind)

        # Bottom navigation bar
        for btn in (self.btn_prev, self.btn_skip, self.btn_next):
            btn.draw(surface)

    def _draw_iso_diamond(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        w: int,
        h: int,
        fill: tuple[int, int, int],
        border: tuple[int, int, int],
        water_alpha: int = 0,
    ) -> None:
        pts = [(cx, cy - h // 2), (cx + w // 2, cy), (cx, cy + h // 2), (cx - w // 2, cy)]
        pygame.draw.polygon(surface, fill, pts)
        if water_alpha > 0:
            water = pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)
            local_pts = [(w // 2 + 2, 2), (w + 2, h // 2 + 2), (w // 2 + 2, h + 2), (2, h // 2 + 2)]
            pygame.draw.polygon(water, (44, 154, 244, water_alpha), local_pts)
            surface.blit(water, (cx - w // 2 - 2, cy - h // 2 - 2))
        pygame.draw.polygon(surface, border, pts, width=1)

    def _draw_visual_demo(self, surface: pygame.Surface, rect: pygame.Rect, kind: str) -> None:
        body = pygame.Rect(rect.x + 16, rect.y + 46, rect.width - 32, rect.height - 62)
        f_title = get_font(13, bold=True)
        f_small = get_font(12)
        pulse = 0.5 + 0.5 * math.sin(self._anim_time * 3.0)

        if kind == "districts":
            bands = [
                ("NORTH DISTRICT", "Rows 0-4 • Upland Headwaters", COLORS.DISTRICT_NORTH, (26, 62, 102)),
                ("CENTRAL DISTRICT", "Rows 5-9 • Dense Transit Core", COLORS.DISTRICT_CENTRAL, (52, 34, 88)),
                ("SOUTH DISTRICT", "Rows 10-14 • Low Coastal Basin", COLORS.DISTRICT_SOUTH, (18, 72, 62)),
            ]
            for idx, (name, desc, accent, bg) in enumerate(bands):
                card = pygame.Rect(body.x + 8, body.y + 12 + idx * 116, body.width - 16, 98)
                pygame.draw.rect(surface, bg, card, border_radius=10)
                pygame.draw.rect(surface, accent, card, width=2, border_radius=10)
                surface.blit(f_title.render(name, True, accent), (card.x + 14, card.y + 14))
                surface.blit(f_small.render(desc, True, COLORS.TEXT_PRIMARY), (card.x + 14, card.y + 40))
                elev = ["Avg 9.6 m", "Avg 6.1 m", "Avg 3.4 m"][idx]
                draw_badge(surface, (card.x + 14, card.y + 66), elev, bg_color=(14, 22, 40), text_color=COLORS.TEXT_PRIMARY, font_size=11)
            return

        if kind == "inspect":
            cx, cy = body.centerx, body.y + 125
            for r in range(3):
                for c in range(3):
                    sx = cx + (c - r) * 34
                    sy = cy + (r + c) * 17
                    selected = (r, c) == (1, 1)
                    fill = (48, 92, 148) if selected else (34, 54, 84)
                    border = COLORS.ACCENT_GREEN_BRIGHT if selected else COLORS.BORDER_BRIGHT
                    self._draw_iso_diamond(surface, sx, sy, 62, 31, fill, border)
                    if selected:
                        # Small 2.5D house block
                        pygame.draw.rect(surface, (218, 196, 158), (sx - 12, sy - 22, 24, 18), border_radius=3)
                        pygame.draw.polygon(surface, (194, 88, 72), [(sx - 15, sy - 22), (sx, sy - 33), (sx + 15, sy - 22)])
            card = pygame.Rect(body.x + 14, body.bottom - 122, body.width - 28, 110)
            pygame.draw.rect(surface, COLORS.PANEL, card, border_radius=10)
            pygame.draw.rect(surface, COLORS.ACCENT_GREEN, card, width=1, border_radius=10)
            surface.blit(f_title.render("Selected Tile (8, 5) — Central", True, COLORS.ACCENT_BLUE), (card.x + 12, card.y + 10))
            surface.blit(f_small.render("Type: Residential • Elev: 5.4 m • Pop: 420", True, COLORS.TEXT_PRIMARY), (card.x + 12, card.y + 38))
            surface.blit(f_small.render("Controls: Drag = Pan • Wheel/+/-/0 = Zoom", True, COLORS.TEXT_SECONDARY), (card.x + 12, card.y + 64))
            return

        if kind == "rainfall":
            tiers = [
                ("100 mm", "Light Monsoon", 0.17, COLORS.ACCENT_GREEN),
                ("145 mm", "Forecast Baseline", 0.24, COLORS.ACCENT_BLUE),
                ("195 mm", "Severe Warning", 0.33, (250, 204, 21)),
                ("300 mm", "Heavy Downpour", 0.50, COLORS.WARNING),
                ("450 mm", "Extreme Surge", 0.75, (249, 115, 22)),
                ("600 mm", "Catastrophic", 1.00, COLORS.DANGER),
            ]
            for idx, (mm, label, ratio, col) in enumerate(tiers):
                row_y = body.y + 14 + idx * 54
                surface.blit(f_title.render(mm, True, COLORS.TEXT_PRIMARY), (body.x + 10, row_y + 4))
                surface.blit(f_small.render(label, True, col), (body.x + 90, row_y + 5))
                draw_progress_bar(surface, pygame.Rect(body.x + 10, row_y + 28, body.width - 20, 12), ratio, fill_color=col)
            return

        if kind == "models":
            engines = [
                ("Numerical Simulator (Default)", "Exact physics solver • Authoritative for Storm & Score", COLORS.ACCENT_GREEN),
                ("General CNN V2.1", "Multi-city ONNX baseline • Faster AI contrast", COLORS.ACCENT_BLUE),
                ("Navapur CNN V2.2", "Navapur fine-tuned ONNX • Low-rain calibrated", (168, 85, 247)),
            ]
            for idx, (name, sub, accent) in enumerate(engines):
                card = pygame.Rect(body.x + 8, body.y + 18 + idx * 108, body.width - 16, 92)
                pygame.draw.rect(surface, (20, 32, 58), card, border_radius=10)
                pygame.draw.rect(surface, accent, card, width=2 if idx == 0 else 1, border_radius=10)
                surface.blit(f_title.render(name, True, accent), (card.x + 14, card.y + 16))
                draw_text_wrapped(surface, sub, f_small, COLORS.TEXT_SECONDARY, pygame.Rect(card.x + 14, card.y + 44, card.width - 28, 38), line_spacing=2)
            return

        if kind == "risk_map":
            layers = [
                ("Dry (< 0.12 m)", "Passable streets & dry ground", (40, 120, 82), 0),
                ("Shallow (0.12-0.44 m)", "Curb pooling, mild slowdown", (56, 152, 224), 105),
                ("Moderate (>= 0.45 m)", "Flooded tile / homes threshold", (32, 108, 210), 170),
                ("Deep (>= 0.90 m)", "Severe basin submersion", (18, 62, 152), 225),
            ]
            cx = body.centerx - 95
            for idx, (lvl, desc, col, alpha) in enumerate(layers):
                ry = body.y + 42 + idx * 80
                self._draw_iso_diamond(surface, cx, ry, 86, 42, (48, 68, 92), COLORS.BORDER_BRIGHT, water_alpha=alpha)
                surface.blit(f_title.render(lvl, True, COLORS.TEXT_PRIMARY), (cx + 62, ry - 16))
                surface.blit(f_small.render(desc, True, COLORS.TEXT_SECONDARY), (cx + 62, ry + 6))
            return

        if kind in ("clean_drains", "retention_pond", "raise_road", "relocate"):
            before_box = pygame.Rect(body.x + 10, body.y + 14, body.width - 20, 150)
            after_box = pygame.Rect(body.x + 10, body.y + 188, body.width - 20, 156)
            pygame.draw.rect(surface, (48, 24, 34), before_box, border_radius=10)
            pygame.draw.rect(surface, COLORS.DANGER, before_box, width=1, border_radius=10)
            pygame.draw.rect(surface, (16, 62, 54), after_box, border_radius=10)
            pygame.draw.rect(surface, COLORS.ACCENT_GREEN, after_box, width=2, border_radius=10)
            if kind == "clean_drains":
                b_txt, a_txt = "BEFORE: Clogged Storm Drain", "AFTER Clean Drains (₹8L): Unclogged"
                b_sub, a_sub = "Runoff backs up into nearby streets.", "Drainage capacity restored across cell."
                self._draw_iso_diamond(surface, before_box.centerx, before_box.y + 98, 96, 46, (88, 64, 52), COLORS.WARNING, water_alpha=145)
                self._draw_iso_diamond(surface, after_box.centerx, after_box.y + 102, 96, 46, (44, 96, 134), COLORS.ACCENT_GREEN_BRIGHT, water_alpha=35)
            elif kind == "retention_pond":
                b_txt, a_txt = "BEFORE: Untreated Empty / Park Plot", "AFTER Retention Pond (₹18L): Detention Basin"
                b_sub, a_sub = "Surface runoff spills into adjoining homes.", "Captures surge volume locally, cutting depth."
                self._draw_iso_diamond(surface, before_box.centerx, before_box.y + 98, 96, 46, (72, 114, 72), COLORS.BORDER_BRIGHT, water_alpha=135)
                self._draw_iso_diamond(surface, after_box.centerx, after_box.y + 102, 96, 46, (28, 118, 168), COLORS.ACCENT_BLUE, water_alpha=185)
            elif kind == "raise_road":
                b_txt, a_txt = "BEFORE: Low Asphalt Roadway", "AFTER Raise Road (₹12L): +0.45 m Embankment"
                b_sub, a_sub = "Floodwater submerges corridor above 0.45 m.", "Elevated deck keeps transit route passable."
                self._draw_iso_diamond(surface, before_box.centerx, before_box.y + 98, 96, 46, (52, 60, 74), COLORS.DANGER, water_alpha=175)
                self._draw_iso_diamond(surface, after_box.centerx, after_box.y + 98, 96, 46, (94, 108, 128), COLORS.ACCENT_GREEN_BRIGHT, water_alpha=20)
            else:
                b_txt, a_txt = "BEFORE: Exposed Flood-Prone Homes", "AFTER Relocate Residents (₹15L): Evacuated"
                b_sub, a_sub = "Families remain inside high-risk surge zone.", "0 active households exposed on this block."
                self._draw_iso_diamond(surface, before_box.centerx, before_box.y + 98, 96, 46, (108, 66, 62), COLORS.DANGER, water_alpha=160)
                self._draw_iso_diamond(surface, after_box.centerx, after_box.y + 102, 96, 46, (44, 88, 76), COLORS.ACCENT_GREEN_BRIGHT, water_alpha=85)
            surface.blit(f_title.render(b_txt, True, COLORS.WARNING), (before_box.x + 14, before_box.y + 12))
            surface.blit(f_small.render(b_sub, True, COLORS.TEXT_SECONDARY), (before_box.x + 14, before_box.y + 38))
            surface.blit(f_title.render(a_txt, True, COLORS.ACCENT_GREEN_BRIGHT), (after_box.x + 14, after_box.y + 12))
            surface.blit(f_small.render(a_sub, True, COLORS.TEXT_PRIMARY), (after_box.x + 14, after_box.y + 38))
            return

        # storm_results
        cards = [
            ("1. What-If Audit", "Verify Original vs Prepared depth & savings", COLORS.ACCENT_BLUE),
            ("2. 12-Step Storm Sim", "Live rain, pause/resume & progressive spread", COLORS.WARNING),
            ("3. Final Resilience Score", "Authoritative impact & district breakdown", COLORS.ACCENT_GREEN),
        ]
        for idx, (head, desc, col) in enumerate(cards):
            box = pygame.Rect(body.x + 10, body.y + 14 + idx * 88, body.width - 20, 74)
            pygame.draw.rect(surface, COLORS.PANEL, box, border_radius=10)
            pygame.draw.rect(surface, col, box, width=1, border_radius=10)
            surface.blit(f_title.render(head, True, col), (box.x + 14, box.y + 12))
            surface.blit(f_small.render(desc, True, COLORS.TEXT_PRIMARY), (box.x + 14, box.y + 38))
        bar_rect = pygame.Rect(body.x + 10, body.bottom - 58, body.width - 20, 20)
        surface.blit(f_title.render("Target Resilience Benchmark", True, COLORS.TEXT_PRIMARY), (bar_rect.x, bar_rect.y - 24))
        draw_progress_bar(surface, bar_rect, 0.72 + 0.14 * pulse, fill_color=COLORS.ACCENT_GREEN)
