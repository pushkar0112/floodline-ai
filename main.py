"""Entry point and main loop for Intel Safe Bengaluru.

This file ties together the city map, budget, interventions, rendering and
event handling.  It is deliberately self-contained so that it can be
run directly with ``python -m main.py`` from the project root.
"""

from __future__ import annotations

import sys
import os
import traceback
from typing import Optional

import pygame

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
                # Global keys
                if event.key == pygame.K_ESCAPE:
                    if reset_confirm:
                        reset_confirm = False
                        add_notification("Reset cancelled.")
                    elif selected_intervention is not None:
                        # Cancel current selection
                        selected_intervention = None
                        selected_tile = None
                        preview_intervention = None
                        valid_preview = None
                        add_notification("Selection cancelled.")
                    elif help_visible:
                        help_visible = False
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
                mx, my = pygame.mouse.get_pos()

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

                elif event.button == 3:  # Right click - cancel
                    selected_intervention = None
                    selected_tile = None
                    preview_intervention = None
                    valid_preview = None
                    add_notification("Selection cancelled.")

        # ------------------------------------------------------------------
        # Logic updates
        # ------------------------------------------------------------------
        tick += 1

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
        weather = "Sunny"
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
        status = f"Budget: {budget_str} | Interventions placed: {budget.intervention_count}"
        draw_bottom_panel(
            screen,
            fonts,
            notifications,
            status,
        )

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