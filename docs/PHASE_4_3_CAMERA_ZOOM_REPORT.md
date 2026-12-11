# FLOODLINE AI — Phase 4.3: Isometric Camera Zoom & Navigation Report

## 1. Root-Cause Findings

Inspection of the Phase 4.2 event flow (`game/main.py`, `game/isometric_city_map.py`, `game/dashboard.py`, `game/intelligence_centre.py`, `game/what_if_screen.py`, `game/storm_screen.py`) identified three causes why zoom stayed stuck or felt unresponsive at `1.0x`:

1. **Missing clickable viewport zoom UI:** `IsometricCityMapView` previously drew only a non-interactive text badge (`ISO 1.0x • Drag/Wheel`), offering no `+`, `−`, `%`, or `Fit` buttons.
2. **Trackpad `MOUSEWHEEL` handling on macOS:** SDL2 smooth two-finger trackpad scrolling on macOS frequently delivers `pygame.MOUSEWHEEL` events with `y == 0` and fractional `precise_y` (as well as natural-scrolling `flipped` flags). The prior check `1.15 if event.y > 0 else 1.0 / 1.15` evaluated `y == 0` as zoom-out and ignored `precise_y`, while `pygame.mouse.get_pos()` dropped events whose synthetic/initial cursor was outside `bounds`.
3. **Dual-map routing on `WhatIfComparisonScreen`:** `before_map` and `after_map` shared overlapping `KEYDOWN`/`MOUSEWHEEL` routing without strict cursor-gating cleanly separating history scrolling from independent `before_map`/`after_map` camera controls.

---

## 2. Implemented Fixes

### Visible Viewport Zoom Toolbar & Input Handling ([game/isometric_city_map.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/isometric_city_map.py))
- Added compact clickable `Button` controls anchored inside the bottom-right corner of every `IsometricCityMapView.bounds` (including `255×255` What-If mini-maps):
  - `btn_zoom_out` (`-`)
  - `zoom_badge_rect` (live percentage readout, e.g. `100%`, `139%`)
  - `btn_zoom_in` (`+`)
  - `btn_zoom_reset` (`Fit` — resets to `1.0x`, centered `(0, 0)` pan)
- Button clicks are intercepted prior to drag/tile selection so clicking `+`, `-`, or `Fit` never alters `city_state.selected_tile` or triggers stray selection toasts.
- Upgraded `MOUSEWHEEL` handler to read `precise_y` (falling back to `y`), honor `flipped`, ignore zero-delta events, scale smoothly via `1.15 ** clamp(dy, -3, 3)`, and apply cursor-anchored zoom strictly when the cursor is inside `self.bounds`.
- Preserved legacy button `4` / `5` mouse-wheel events (strictly inside `self.bounds`), keyboard `+`/`=`/`-`/`0` (both `event.key` and `event.unicode`, anchored at cursor if inside `bounds` else viewport center), and bounded click-drag panning (`_clamp_pan` keeping the 15×15 grid within the viewport).

### Independent Screen Event Routing ([game/what_if_screen.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/game/what_if_screen.py))
- Routed `MOUSEWHEEL` over `history_panel_rect` strictly to Intervention History scrolling.
- Routed mouse/wheel/keyboard events between `before_map` and `after_map` strictly by cursor containment inside each map's `bounds`, ensuring completely independent cameras on all five integrated viewports (`CityPreparationScreen`, `IntelligenceCentreScreen`, `WhatIfComparisonScreen` before/after, and `StormSimulationScreen`).
- Verified `IntelligenceCentreScreen` still intercepts typing when `custom_rainfall_focused` is active so entering `0` or `-` in custom rainfall never alters the camera, and `FLOODLINE_MAP_RENDERER=orthographic` continues functioning cleanly.

---

## 3. Regression Verification

- Added [tests/test_phase43_camera_zoom.py](file:///Users/pushkarbhuyar/Documents/floodline-ai/tests/test_phase43_camera_zoom.py) testing clickable `+`/`-`/`Fit` buttons, cursor-gated trackpad `precise_y` & `MOUSEWHEEL`, legacy buttons 4/5, keyboard `+`/`-`/`0`, clamped drag-panning, post-zoom/pan ground tile selection, per-screen camera isolation across all integrated screens, focused-input protection in Intelligence Centre, and orthographic fallback compatibility.
- Rendered screenshots confirming `[ - | 139% | + | Fit ]` zoom controls inside `CityPreparationScreen` and independent `139%` vs `100%` framing on `WhatIfComparisonScreen`.

### Test Command & Outcome
```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/pytest -q
```
- Verified after final edits: **132 passed, 2 skipped** (2 skipped tests are pre-existing environment-conditional OpenVINO IR checks).
