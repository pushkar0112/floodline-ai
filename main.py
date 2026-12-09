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

from ai.flood_predictor import FloodPredictor, SimulatorPredictor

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
    pygame.display.set_caption(f"{settings.TITLE} | T historical storm | A advise/export | G terrain")

    screen = pygame.display.set_mode((settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT))
    clock = pygame.time.Clock()

    # Fonts
    fonts = load_fonts()

    # Core state
    city_map = CityMap(seed=42)
    budget = Budget()
    geographic_preview = None
    tick = 0
    running = True

    # Bottom-panel notifications queue (declared early so startup warnings can use it).
    notifications: list[str] = []

    def add_notification(msg: str) -> None:
        notifications.append(msg)
        if len(notifications) > 15:
            notifications.pop(0)

    # AI state: predictions never mutate the dry city used by the encoder.
    try:
        predictor = FloodPredictor()
        ai_backend = predictor.backend_name
    except Exception as exc:  # missing IR file, unavailable runtime, driver error
        predictor = SimulatorPredictor()
        ai_backend = predictor.backend_name
        add_notification(
            f"OpenVINO unavailable ({type(exc).__name__}): simulator fallback active."
        )
        print(f"FLOODLINE AI: OpenVINO unavailable ({exc}); simulator fallback active")
    baseline_city = CityMap(seed=42)
    rainfall_source = "Game scenario"
    historical_index = 0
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
    small_font = pygame.font.Font(None, 19)
    # Use the unused strip between the map and the existing right panel.
    grid_right = settings.GRID_ORIGIN_X + settings.GRID_PIXEL_WIDTH
    panel_right = settings.WINDOW_WIDTH - getattr(settings, "RIGHT_PANEL_WIDTH", 260)
    ai_panel = pygame.Rect(grid_right + 8, settings.GRID_ORIGIN_Y,
                           max(0, panel_right - grid_right - 16),
                           settings.GRID_PIXEL_HEIGHT)
    rain_track = pygame.Rect(ai_panel.x + 12, ai_panel.y + 92,
                             max(1, ai_panel.width - 24), 12)
    ai_buttons = {
        "overlay": pygame.Rect(ai_panel.x + 8, ai_panel.y + 310, max(1, ai_panel.width - 16), 30),
        "compare": pygame.Rect(ai_panel.x + 8, ai_panel.y + 348, max(1, ai_panel.width - 16), 30),
        "dashboard": pygame.Rect(ai_panel.x + 8, ai_panel.y + 386, max(1, ai_panel.width - 16), 30),
    }
    slider_drag = False
    panel_enabled = ai_panel.width >= 115 and ai_panel.height >= 530

    # Selection state
    selected_intervention: Optional[str] = None  # e.g. "clean_drain"
    selected_tile: Optional[Tuple[int, int]] = None  # (gx, gy) or None
    hovered_tile: Optional[Tuple[int, int]] = None
    preview_intervention: Optional[str] = None
    valid_preview: Optional[bool] = None
    help_visible = False
    reset_confirm = False

    def reset_city() -> None:
        nonlocal city_map, budget, selected_intervention, selected_tile
        nonlocal preview_intervention, valid_preview, prediction_dirty, show_baseline
        nonlocal rainfall_mm, rainfall_source, historical_index, baseline_dirty
        prediction_dirty = True
        baseline_dirty = True
        show_baseline = False
        city_map = CityMap(seed=42)
        budget = Budget()
        selected_intervention = None
        selected_tile = None
        preview_intervention = None
        valid_preview = None
        rainfall_mm = 600
        rainfall_source = "Game scenario"
        historical_index = 0
        notifications.clear()
        pygame.display.set_caption(
            f"{settings.TITLE} | {rainfall_source} | T historical storm | A advise/export | G terrain"
        )
        add_notification("Reset: Rs. 50,000, 600 mm, original city restored.")

    def invalidate_preview() -> None:
        nonlocal preview_intervention, valid_preview
        preview_intervention = None
        valid_preview = None

    def set_rainfall(value, source="Game scenario"):
        nonlocal rainfall_mm, prediction_dirty, baseline_dirty
        nonlocal rainfall_source
        rainfall_source = source
        value = max(0, min(1000, value))
        pygame.display.set_caption(f"{settings.TITLE} | {source} | T historical storm | A advise/export | G terrain")
        if value != rainfall_mm:
            rainfall_mm = value
            prediction_dirty = True
            baseline_dirty = True

    def rain_from_mouse(mx):
        fraction = (mx - rain_track.left) / max(1, rain_track.width)
        set_rainfall(round(fraction * 1000 / 25) * 25)

    def depth_color(depth):
        if depth >= 0.75:
            return (120, 65, 210, 175)
        if depth >= 0.45:
            return (220, 75, 40, 160)
        if depth >= 0.15:
            return (30, 130, 230, 125)
        return (70, 200, 240, 85)

    def draw_ai_panel():
        if not panel_enabled:
            return
        pygame.draw.rect(screen, (15, 30, 50), ai_panel, border_radius=8)
        pygame.draw.rect(screen, (48, 80, 110), ai_panel, 1, border_radius=8)
        def text(value, offset, color=(225, 240, 255), font=small_font):
            surf = font.render(str(value), True, color)
            if surf.get_width() > ai_panel.width - 16:
                surf = pygame.transform.smoothscale(surf, (ai_panel.width - 16, surf.get_height()))
            screen.blit(surf, (ai_panel.x + 8, ai_panel.y + offset))
        text("FLOODLINE AI", 12, (125, 210, 255), ui_font)
        text(ai_backend, 34, (130, 220, 180))
        text(f"Rain: {rainfall_mm} mm / 3h", 65)
        pygame.draw.rect(screen, (48, 75, 100), rain_track, border_radius=5)
        fill = rain_track.copy()
        fill.width = int(rain_track.width * rainfall_mm / 1000)
        if fill.width:
            pygame.draw.rect(screen, (60, 160, 240), fill, border_radius=5)
        pygame.draw.circle(screen, (235, 245, 255), (rain_track.left + fill.width, rain_track.centery), 7)
        text("0                 1000", 110)
        summary = displayed_prediction["summary"]
        text("BASELINE" if show_baseline else "MODIFIED CITY", 140, (125, 210, 255))
        text(f"Flooded: {summary['flooded_cells']}/{summary['land_cells']}", 163)
        text(f"Roads: {summary['flooded_roads']}", 185)
        text(f"Residents: {summary['affected_population']:,}", 207)
        text(f"Mean: {summary['mean_depth_m']:.3f} m", 229)
        text(f"Unflooded: {summary['resilience_score']:.1f}%", 251)
        text(f"AI: {current_prediction['performance']['inference_ms']:.2f} ms", 273, (130, 220, 180))
        for key, title in (("overlay", "Hide flood" if show_flood else "Show flood"),
                           ("compare", "View modified" if show_baseline else "View baseline"),
                           ("dashboard", "Impact details")):
            rect = ai_buttons[key]
            pygame.draw.rect(screen, (32, 65, 95), rect, border_radius=5)
            label = small_font.render(title, True, (235, 245, 255))
            if label.get_width() > rect.width - 6:
                label = pygame.transform.smoothscale(label, (rect.width - 6, label.get_height()))
            screen.blit(label, label.get_rect(center=rect.center))
        text("Depth legend (m)", 430, (125, 210, 255))
        for i, (depth, label) in enumerate(((0.01,"0.01 - 0.15"), (0.15,"0.15 - 0.45"), (0.45,"0.45 - 0.75"), (0.75,"0.75+"))):
            y = ai_panel.y + 452 + i * 20
            if y + 16 > ai_panel.bottom:
                break
            pygame.draw.rect(screen, depth_color(depth)[:3], (ai_panel.x + 8, y, 12, 12))
            screen.blit(small_font.render(label, True, (225, 240, 255)), (ai_panel.x + 25, y))
        if selected_tile is not None and ai_panel.height >= 565:
            x, y = selected_tile
            text("Sim-trained depth", 532, (240, 190, 120))
            text("not a real forecast", 552, (240, 190, 120))
            text(f"AI tile: {displayed_prediction['final_depth_grid_m'][y][x]:.3f} m", 578)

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
                color = depth_color(depth)
                pygame.draw.rect(layer, color, rect.inflate(-2, -2))
                if depth >= 0.45:
                    pygame.draw.rect(layer, (255, 180, 100, 210), rect, 1)
        return layer

    def draw_ai_dashboard():
        before = baseline_prediction["summary"]
        after = current_prediction["summary"]
        lines = [
            "FLOODLINE AI | Intel OpenVINO",
            f"Rainfall: {rainfall_mm} mm / 3 h synthetic storm | Threshold: 0.45 m",
            f"Forcing: {rainfall_source}",
            "Same storm: original city -> modified city",
            f"Flooded land cells: {before['flooded_cells']} -> {after['flooded_cells']}",
            f"Flooded roads: {before['flooded_roads']} -> {after['flooded_roads']}",
            f"Flooded buildings: {before['flooded_buildings']} -> {after['flooded_buildings']}",
            f"Affected residents: {before['affected_population']} -> {after['affected_population']}",
            f"Mean land depth: {before['mean_depth_m']:.3f} -> {after['mean_depth_m']:.3f} m",
            f"Change: {(after['mean_depth_m']-before['mean_depth_m'])*1000:+.1f} mm | Residents: {after['affected_population']-before['affected_population']:+d}",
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

            elif geographic_preview is not None:
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_g, pygame.K_ESCAPE):
                    geographic_preview = None
                continue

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
                if event.key == pygame.K_g:
                    from pathlib import Path
                    try:
                        path = Path(__file__).resolve().parent / "results/bellandur_v1/geography.png"
                        geographic_preview = pygame.image.load(str(path)).convert()
                    except (OSError, pygame.error):
                        add_notification("Terrain preview unavailable. Run bellandur_pilot.py.")
                    continue
                if event.key == pygame.K_t:
                    from scenario_tools import historical_peak
                    event_id = ("sep2022", "oct2024")[historical_index % 2]
                    try:
                        mm, end = historical_peak(event_id)
                        set_rainfall(mm, f"ERA5 estimate ending {end} | fictional city")
                        historical_index += 1
                    except (OSError, ValueError, KeyError) as exc:
                        add_notification(f"Historical rainfall unavailable: {exc}")
                    continue
                if event.key == pygame.K_a:
                    from scenario_tools import export_plan
                    try:
                        actions, path = export_plan(city_map, rainfall_mm, budget.current, predictor, rainfall_source)
                        for item in actions:
                            add_notification(f"{item['action']} at ({item['x']},{item['y']}) Rs.{item['cost']}")
                        add_notification(f"{len(actions)} suggested actions. Saved {path.name}")
                    except OSError as exc:
                        add_notification(f"Report unavailable: {exc}")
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
                    add_notification(f"Selected: {get_intervention(settings.INTERVENTION_RELOCATE).name}.")

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    slider_drag = False
            elif event.type == pygame.MOUSEMOTION:
                if slider_drag and not (dashboard_visible or help_visible or reset_confirm):
                    rain_from_mouse(event.pos[0])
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
                if panel_enabled and ai_panel.collidepoint(mx, my):
                    if rain_track.inflate(12, 24).collidepoint(mx, my):
                        slider_drag = True
                        rain_from_mouse(mx)
                    elif ai_buttons["overlay"].collidepoint(mx, my):
                        show_flood = not show_flood
                    elif ai_buttons["compare"].collidepoint(mx, my):
                        show_baseline = not show_baseline
                    elif ai_buttons["dashboard"].collidepoint(mx, my):
                        dashboard_visible = True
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
        weather = f"{rainfall_mm} mm"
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
        status = f"AI {mode} | {rainfall_mm} mm"
        if selected_tile is not None:
            x, y = selected_tile
            depth = displayed_prediction["final_depth_grid_m"][y][x]
            status = f"AI tile: {depth:.3f} m ({mode})"
        draw_bottom_panel(
            screen,
            fonts,
            notifications,
            status,
            note="CNN depth = simulator-trained estimate. Not a real-world forecast.",
        )

        draw_ai_panel()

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

        if geographic_preview is not None:
            screen.fill((18, 28, 38))
            screen.blit(geographic_preview, geographic_preview.get_rect(center=screen.get_rect().center))
            screen.blit(ui_font.render("Bellandur | 25 m cells | Mapzen terrain + OpenStreetMap contributors | G to return", True, (255,255,255)), (20, 20))
            screen.blit(ui_font.render("Offline terrain preview only. Not a live flood forecast.", True, (240, 190, 120)), (20, 48))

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
