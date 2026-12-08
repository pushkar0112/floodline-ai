"""Entry point and main loop for Intel Safe Bengaluru.

This file ties together the city map, budget, interventions, rendering and
event handling.  It is deliberately self-contained so that it can be
run directly with ``python -m main.py`` from the project root.
"""

from __future__ import annotations

import sys
import traceback
from typing import Optional, Tuple

import pygame

from ai.flood_predictor import FloodPredictor

from game import settings
from game.city_map import CityMap
from game.budget import Budget
from game.interventions import get_intervention, is_valid_placement, INTERVENTIONS
from game.renderer import (
    draw_grid,
    draw_top_bar,
    draw_left_panel,
    draw_right_panel,
    draw_bottom_panel,
    draw_help_overlay,
    draw_reset_confirm,
    grid_to_screen,
    screen_to_grid,
    left_panel_button_rects,
)
from game.ui import load_fonts, format_money as ui_format_money


def run_game() -> None:
    pygame.init()
    pygame.display.set_caption(settings.TITLE)

    screen = pygame.display.set_mode((settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT))
    clock = pygame.time.Clock()

    # Fonts
    fonts = load_fonts()

    # Core state
    city_map = CityMap(seed=42)
    budget = Budget()
    tick = 0
    running = True

    # AI state: predictions never mutate the dry city used by the encoder.
    predictor = FloodPredictor()
    baseline_city = CityMap(seed=42)
    rainfall_mm = 600
    show_flood = True
    show_baseline = False
    dashboard_visible = False
    prediction_dirty = True
    baseline_dirty = True
    current_prediction = None
    baseline_prediction = None
    flood_surface = None
    last_displayed_prediction = None
    ui_font = pygame.font.Font(None, 22)
    dashboard_font = pygame.font.Font(None, 26)

    # Selection state
    selected_intervention: Optional[str] = None  # e.g. "clean_drain"
    selected_tile: Optional[Tuple[int, int]] = None  # (gx, gy) or None
    hovered_tile: Optional[Tuple[int, int]] = None
    preview_intervention: Optional[str] = None
    valid_preview: Optional[bool] = None
    help_visible = False
    reset_confirm = False

    # Bottom-panel notifications queue
    notifications: list[str] = []

    def add_notification(msg: str) -> None:
        notifications.append(msg)
        if len(notifications) > 15:
            notifications.pop(0)

    def reset_city() -> None:
        nonlocal city_map, budget, selected_intervention, selected_tile
        nonlocal preview_intervention, valid_preview, prediction_dirty, show_baseline
        prediction_dirty = True
        show_baseline = False
        city_map = CityMap(seed=42)
        budget = Budget()
        selected_intervention = None
        selected_tile = None
        preview_intervention = None
        valid_preview = None
        add_notification("City reset. Budget returned to Rs. 50,000.")

    def invalidate_preview() -> None:
        nonlocal preview_intervention, valid_preview
        preview_intervention = None
        valid_preview = None

    def set_rainfall(value):
        nonlocal rainfall_mm, prediction_dirty, baseline_dirty
        value = max(0, min(1000, int(value)))
        if value != rainfall_mm:
            rainfall_mm = value
            prediction_dirty = True
            baseline_dirty = True

    def build_flood_surface(result):
        width = settings.GRID_PIXEL_WIDTH
        height = settings.GRID_PIXEL_HEIGHT
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        for y, row in enumerate(result["final_depth_grid_m"]):
            for x, depth in enumerate(row):
                if depth < 0.01:
                    continue
                x0, x1 = x * width // 15, (x + 1) * width // 15
                y0, y1 = y * height // 15, (y + 1) * height // 15
                rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0)
                if depth >= 0.45:
                    color = (20, 85, 220, min(205, 125 + int(depth * 65)))
                else:
                    color = (45, 190, 245, 40 + int(depth * 170))
                pygame.draw.rect(layer, color, rect.inflate(-2, -2))
                if depth >= 0.45:
                    pygame.draw.rect(layer, (90, 180, 255, 220), rect, 1)
        return layer

    def draw_ai_dashboard():
        before = baseline_prediction["summary"]
        after = current_prediction["summary"]
        lines = [
            "FLOODLINE AI | Intel OpenVINO",
            f"Rainfall: {rainfall_mm} mm over 3 hours | Threshold: 0.45 m",
            "Same storm: original city -> modified city",
            f"Flooded land cells: {before['flooded_cells']} -> {after['flooded_cells']}",
            f"Flooded roads: {before['flooded_roads']} -> {after['flooded_roads']}",
            f"Flooded buildings: {before['flooded_buildings']} -> {after['flooded_buildings']}",
            f"Affected residents: {before['affected_population']} -> {after['affected_population']}",
            f"Mean land depth: {before['mean_depth_m']:.3f} -> {after['mean_depth_m']:.3f} m",
            f"Unflooded land: {before['resilience_score']:.1f}% -> {after['resilience_score']:.1f}%",
            f"Current AI inference: {current_prediction['performance']['inference_ms']:.3f} ms",
            "Synthetic simulator-trained estimates, not real-world forecasts.",
            "D / Esc: close | Up/Down: rain | B: baseline/current | F: overlay",
        ]
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 165))
        screen.blit(shade, (0, 0))
        # Fit the panel to the window without depending on renderer internals.
        w, h = screen.get_size()
        panel = pygame.Rect(0, 0, min(740, w - 20), min(390, h - 20))
        panel.center = (w // 2, h // 2)
        pygame.draw.rect(screen, (15, 30, 50), panel, border_radius=12)
        pygame.draw.rect(screen, (95, 180, 245), panel, 2, border_radius=12)
        line_height = min(29, (panel.height - 24) // len(lines))
        for i, line in enumerate(lines):
            font = dashboard_font if i == 0 else ui_font
            rendered = font.render(line, True, (225, 240, 255))
            if rendered.get_width() > panel.width - 24:
                rendered = pygame.transform.smoothscale(rendered, (panel.width - 24, rendered.get_height()))
            screen.blit(rendered, (panel.x + 12, panel.y + 12 + i * line_height))

    add_notification("AI ready: Up/Down rain | F overlay | B compare | D dashboard")

    # Pre-compute left panel button rects
    left_btn_rects = left_panel_button_rects()

    while running:
        # ------------------------------------------------------------------
        # Event handling
        # ------------------------------------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                # Modal overlays must not permit hidden city edits.
                if reset_confirm and event.key not in (pygame.K_y, pygame.K_n, pygame.K_ESCAPE):
                    continue
                if dashboard_visible:
                    if event.key in (pygame.K_d, pygame.K_ESCAPE):
                        dashboard_visible = False
                    elif event.key == pygame.K_UP:
                        set_rainfall(rainfall_mm + 50)
                    elif event.key == pygame.K_DOWN:
                        set_rainfall(rainfall_mm - 50)
                    elif event.key == pygame.K_b:
                        show_baseline = not show_baseline
                    elif event.key == pygame.K_f:
                        show_flood = not show_flood
                    continue
                if help_visible and event.key not in (pygame.K_h, pygame.K_ESCAPE):
                    continue
                if event.key == pygame.K_UP:
                    set_rainfall(rainfall_mm + 50)
                    continue
                if event.key == pygame.K_DOWN:
                    set_rainfall(rainfall_mm - 50)
                    continue
                if event.key == pygame.K_f:
                    show_flood = not show_flood
                    continue
                if event.key == pygame.K_b:
                    show_baseline = not show_baseline
                    add_notification("Showing original flood depths." if show_baseline else "Showing modified flood depths.")
                    continue
                if event.key == pygame.K_d:
                    dashboard_visible = True
                    continue
                # Global keys
                if event.key == pygame.K_ESCAPE:
                    if reset_confirm:
                        reset_confirm = False
                        add_notification("Reset cancelled.")
                    elif help_visible:
                        help_visible = False
                    elif selected_intervention is not None:
                        # Cancel current selection
                        selected_intervention = None
                        selected_tile = None
                        preview_intervention = None
                        valid_preview = None
                        add_notification("Selection cancelled.")
                    else:
                        running = False

                elif event.key == pygame.K_h:
                    help_visible = not help_visible

                elif event.key == pygame.K_r:
                    reset_confirm = True

                elif event.key == pygame.K_y and reset_confirm:
                    reset_city()
                    reset_confirm = False

                elif event.key == pygame.K_n and reset_confirm:
                    reset_confirm = False
                    add_notification("Reset cancelled.")

                elif event.key == pygame.K_1:
                    selected_intervention = settings.INTERVENTION_CLEAN_DRAIN
                    selected_tile = None
                    preview_intervention = settings.INTERVENTION_CLEAN_DRAIN
                    valid_preview = None
                    add_notification("Selected: Clean Stormwater Drains.")

                elif event.key == pygame.K_2:
                    selected_intervention = settings.INTERVENTION_RETENTION_POND
                    selected_tile = None
                    preview_intervention = settings.INTERVENTION_RETENTION_POND
                    valid_preview = None
                    add_notification("Selected: Build Retention Pond.")

                elif event.key == pygame.K_3:
                    selected_intervention = settings.INTERVENTION_RAISE_ROAD
                    selected_tile = None
                    preview_intervention = settings.INTERVENTION_RAISE_ROAD
                    valid_preview = None
                    add_notification("Selected: Raise Road Elevation.")

                elif event.key == pygame.K_4:
                    selected_intervention = settings.INTERVENTION_RELOCATE
                    selected_tile = None
                    preview_intervention = settings.INTERVENTION_RELOCATE
                    valid_preview = None
                    add_notification("Selected: Relocate Vulnerable Residents.")

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if dashboard_visible or help_visible or reset_confirm:
                    continue
                mx, my = event.pos
                if event.button == 3:
                    selected_intervention = None
                    selected_tile = None
                    invalidate_preview()
                    add_notification("Selection cancelled.")
                    continue
                if event.button != 1:
                    continue
                # Check left panel button clicks first
                if 0 <= mx < settings.LEFT_PANEL_WIDTH:
                    for idx, btn_rect in enumerate(left_btn_rects):
                        if btn_rect.collidepoint(mx, my):
                            intervention_map = {
                                0: settings.INTERVENTION_CLEAN_DRAIN,
                                1: settings.INTERVENTION_RETENTION_POND,
                                2: settings.INTERVENTION_RAISE_ROAD,
                                3: settings.INTERVENTION_RELOCATE,
                            }
                            sel = intervention_map[idx]
                            selected_intervention = sel
                            selected_tile = None
                            preview_intervention = sel
                            valid_preview = None
                            add_notification(f"Selected: {get_intervention(sel).name}.")
                            break

                elif event.button == 1:  # Left click on grid
                    if my >= settings.WINDOW_HEIGHT - settings.BOTTOM_PANEL_HEIGHT:
                        # Bottom panel area, ignore for grid interaction
                        add_notification("Bottom panel clicked.")
                        continue

                    # Click on grid area
                    if (settings.GRID_ORIGIN_X <= mx < settings.GRID_ORIGIN_X + settings.GRID_PIXEL_WIDTH
                            and settings.GRID_ORIGIN_Y <= my < settings.GRID_ORIGIN_Y + settings.GRID_PIXEL_HEIGHT):
                        gx, gy = screen_to_grid(mx, my)
                        if gx is not None and gy is not None:
                            tile = city_map.get_tile(gx, gy)

                            if selected_intervention is not None:
                                # Try to apply the intervention
                                valid, reason = is_valid_placement(
                                    selected_intervention, tile, budget.current
                                )
                                if valid:
                                    budget.deduct(settings.INTERVENTION_COSTS[selected_intervention])
                                    tile.apply_intervention(selected_intervention)
                                    prediction_dirty = True
                                    show_baseline = False
                                    selected_tile = (gx, gy)
                                    applied_name = get_intervention(selected_intervention).name
                                    selected_intervention = None
                                    preview_intervention = None
                                    valid_preview = None
                                    budget.record_intervention()
                                    add_notification(
                                        f"Applied {applied_name} on ({gx},{gy})."
                                    )
                                    # recompute valid_preview on next hover
                                else:
                                    add_notification(f"Cannot place here: {reason}.")
                                    # No deduction on invalid
                            else:
                                # Just select the tile for inspection
                                selected_tile = (gx, gy)
                                # Don't change intervention
                                preview_intervention = None
                                valid_preview = None

        # ------------------------------------------------------------------
        # Logic updates
        # ------------------------------------------------------------------
        tick += 1
        if not running:
            break
        if baseline_dirty:
            baseline_prediction = predictor.predict(baseline_city, rainfall_mm)
            baseline_dirty = False
        if prediction_dirty:
            current_prediction = predictor.predict(city_map, rainfall_mm)
            prediction_dirty = False
        displayed_prediction = baseline_prediction if show_baseline else current_prediction
        # Cache the transparent overlay until the displayed prediction changes.
        if flood_surface is None or displayed_prediction is not last_displayed_prediction:
            flood_surface = build_flood_surface(displayed_prediction)
            last_displayed_prediction = displayed_prediction

        # Determine hovered tile and preview state
        mx, my = pygame.mouse.get_pos()
        hovered_tile: Optional[Tuple[int, int]] = None

        # Check if mouse is over the grid area
        in_grid = (settings.GRID_ORIGIN_X <= mx < settings.GRID_ORIGIN_X + settings.GRID_PIXEL_WIDTH
                   and settings.GRID_ORIGIN_Y <= my < settings.GRID_ORIGIN_Y + settings.GRID_PIXEL_HEIGHT)

        if in_grid and selected_intervention is not None:
            gx, gy = screen_to_grid(mx, my)
            if gx is not None and gy is not None:
                tile = city_map.get_tile(gx, gy)
                if tile is not None:
                    valid, reason = is_valid_placement(
                        selected_intervention, tile, budget.current
                    )
                    preview_intervention = selected_intervention
                    valid_preview = valid
                    hovered_tile = (gx, gy)
                else:
                    preview_intervention = None
                    valid_preview = None
                    hovered_tile = None
            else:
                preview_intervention = None
                valid_preview = None
                hovered_tile = None
        elif in_grid and selected_intervention is None:
            # No active selection, clear preview
            preview_intervention = None
            valid_preview = None
            hovered_tile = None
        else:
            # Mouse outside grid, clear preview
            preview_intervention = None
            valid_preview = None
            hovered_tile = None

        # Also determine which left panel button is hovered (for drawing)
        hovered_button_index: Optional[int] = None
        if 0 <= mx < settings.LEFT_PANEL_WIDTH:
            for idx, btn_rect in enumerate(left_btn_rects):
                if btn_rect.collidepoint(mx, my):
                    hovered_button_index = idx
                    break

        # ------------------------------------------------------------------
        # Rendering
        # ------------------------------------------------------------------
        screen.fill(settings.NAVY_DARK)

        # Top bar
        budget_str = ui_format_money(budget.current)
        day = budget.intervention_count
        weather = f"Rain: {rainfall_mm} mm"
        draw_top_bar(
            screen,
            fonts,
            title_text=settings.TITLE,
            budget_str=budget_str,
            day=day,
            weather=weather,
        )

        # Grid
        draw_grid(
            screen,
            city_map,
            tick,
            selected_tile=selected_tile,
            hovered_tile=hovered_tile,
            preview_intervention=preview_intervention,
            valid_preview=valid_preview,
        )

        if show_flood:
            screen.blit(flood_surface, (settings.GRID_ORIGIN_X, settings.GRID_ORIGIN_Y))
            # Keep selected and hovered tile borders visible above the overlay.
            for pos, color in ((selected_tile, (255, 225, 90)),
                               (hovered_tile, (120, 255, 160) if valid_preview else (255, 100, 100))):
                if pos is not None:
                    x, y = pos
                    w, h = settings.GRID_PIXEL_WIDTH, settings.GRID_PIXEL_HEIGHT
                    rect = pygame.Rect(settings.GRID_ORIGIN_X + x*w//15,
                                       settings.GRID_ORIGIN_Y + y*h//15,
                                       (x+1)*w//15-x*w//15, (y+1)*h//15-y*h//15)
                    pygame.draw.rect(screen, color, rect, 2)

        # Left panel (interventions) - pass hovered button index
        draw_left_panel(
            screen,
            fonts,
            INTERVENTIONS,
            selected_intervention,
            hovered_button_index,
        )

        # Right panel
        tile_to_show = city_map.get_tile(*selected_tile) if selected_tile else None
        draw_right_panel(
            screen,
            fonts,
            tile_to_show,
            budget,
        )

        # Bottom panel
        summary = displayed_prediction["summary"]
        mode = "BASE" if show_baseline else "CURRENT"
        status = (f"AI {mode} | {rainfall_mm} mm | Flooded: {summary['flooded_cells']} | "
                  f"Residents: {summary['affected_population']} | D: details")
        if selected_tile is not None:
            x, y = selected_tile
            depth = displayed_prediction["final_depth_grid_m"][y][x]
            status += f" | Tile: {depth:.3f} m"
        draw_bottom_panel(
            screen,
            fonts,
            notifications,
            status,
        )

        # Keep controls discoverable on the grid itself (no layout dependency).
        label = ui_font.render(f"{mode} | {'Flood ON' if show_flood else 'Flood OFF'} | Up/Down rain | F B D", True, (245, 250, 255))
        label_bg = label.get_rect(topleft=(settings.GRID_ORIGIN_X + 4, settings.GRID_ORIGIN_Y + 4)).inflate(8, 6)
        pygame.draw.rect(screen, (15, 30, 50), label_bg, border_radius=4)
        screen.blit(label, (label_bg.x + 4, label_bg.y + 3))
        if dashboard_visible:
            draw_ai_dashboard()

        # Help overlay
        if help_visible:
            draw_help_overlay(screen, fonts)

        # Reset confirm overlay
        if reset_confirm:
            draw_reset_confirm(screen, fonts)

        pygame.display.flip()
        clock.tick(settings.FPS_TARGET)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    try:
        run_game()
    except Exception as e:
        traceback.print_exc()
        print(f"\nFatal error: {e}")
        sys.exit(1)
