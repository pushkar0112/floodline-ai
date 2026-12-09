# Presentation outline, slides and pitch scripts

## 10-slide outline

**Slide 1 — Title**
FLOODLINE AI · Intel Safe Bengaluru
*Fast, honest flood-depth surrogates and budget-aware intervention advice on Intel CPU.*
One-line disclaimer across the footer: "Simulator-trained estimates, not a
real-world forecast."

**Slide 2 — Problem**
Bengaluru's short intense storms exceed drainage; water finds the low tiles; a
limited municipal budget must be spent somewhere. Two questions: how deep, and
where. Physical flood models are too slow for an interactive "what if" loop, and most
quick demos quietly imply accuracy they do not have.

**Slide 3 — Proposed solution**
A playable 15 × 15 city where a CNN surrogate reproduces the numerical simulator in
~0.14 ms, interventions are budgeted and physically applied, and an advisor proposes
a verified plan that discloses its own tradeoffs. Plus a separate, clearly labelled
real-geography experiment at Bellandur.

**Slide 4 — System architecture**
`CityMap → export_grid → encode_city (10×15×15) → OpenVINO CNN → depth grid →
threshold metrics → advisor (shortlist + simulator verify) → JSON report`.
Two cached predictions (original / modified) at identical rainfall make comparisons
attributable. Diagram: `docs/ARCHITECTURE.md`.

**Slide 5 — AI training methodology**
5,000 samples from 500 procedural cities × 5 rainfall bands × {baseline, ≤10
interventions}; seed-grouped 3,500/750/750 split; 76,833-parameter FCN, AdamW,
50 epochs, 75 s CPU; labels are simulator output only.

**Slide 6 — Numerical simulation methodology**
3-hour storm, 12 steps, uniform rainfall, infiltration and drainage per tile,
single downhill transfer to the lowest neighbour, lakes as sinks, 0.45 m flood
threshold, 210 land cells. Determinism, non-negativity, conservation and timestep
convergence are tested. Uncalibrated game physics — stated, not hidden.

**Slide 7 — Intel technology integration**
ONNX → OpenVINO FP32 IR (318.2 KiB), CPU, latency hint, 4 threads. Bit-identical
output to 8 threads; FP16 measured and rejected (no speed gain, 1.3e-4 m deviation);
INT8 not attempted. OpenVINO also scores the advisor's candidate shortlist.

**Slide 8 — Measured performance and baselines**
MAE 5.872 mm · RMSE 9.369 mm · F1 0.9885 · IoU 0.9773 vs uniform-depth baseline
MAE 58.259 mm / IoU 0.7687. Latency 0.140 ms median, 6,117 inferences/s, P95
0.298 ms. Honest note: ONNX Runtime was faster (0.148 ms) in the retained 8-thread
benchmark.

**Slide 9 — Intervention optimisation and geographic data**
600 mm, Rs. 50,000 → drain (1,0) + relocate (6,0): Rs. 10,000, 436 exposed residents
avoided, largest local increase +5.449 mm; the rejected road-raise had +106.648 mm.
Bellandur: 750 m square, EPSG:32643, 25 m/50 m, Mapzen + Copernicus terrain, OSM +
WorldCover; peak depth 0.373→0.628 m by resolution, 0.168 m with a 1 mm/h loss.

**Slide 10 — Limitations and future development**
Circular supervision; no observed flood validation; uniform rainfall; fixed city
template; one geographic footprint; heuristic (not optimal) search. V2 gate stays
closed until there is a second catchment, a stable label contract and observed
depths. Next: gauge hyetographs, outfall survey, measured footprint.

---

## 60-second pitch

"Bengaluru floods in hours, and a city budget has to be spent before the next storm.
We built FLOODLINE AI: a 15-by-15 city where a neural network reproduces our flood
simulator in about a tenth of a millisecond on an Intel CPU — fast enough to redraw
the flood map every time you move the rainfall slider.

You can place real interventions under a fixed budget, compare the original and
modified city at the same storm, and ask for a recommendation. The advisor scores
candidates with OpenVINO, verifies the shortlist with the physics, and tells you what
it is not telling you: at 600 mm it saves 436 residents for ten thousand rupees, and
it rejected a road-raise that would have pushed 107 millimetres of water onto the
neighbours.

Two honest boundaries. The model is 98.85% F1 against our simulator, not against
reality — there is no observed flood validation yet. And the real-geography work at
Bellandur is a sensitivity study: peak depth moves from 0.37 to 0.63 metres just by
changing grid resolution. We would rather show you that than a number we cannot
defend."

## 3-minute pitch

**[0:00–0:30] Problem.** Intense short storms arrive faster than drainage can move
water, and the damage concentrates in low tiles. The operational question is not
"model the atmosphere" but "given this storm, where does the budget buy the most
safety?" Physical models are too slow and too data-hungry for that loop.

**[0:30–1:10] What we built.** A playable city of 225 tiles with three districts, a
deterministic simulator, and a 76,833-parameter CNN that reproduces the simulator in
0.14 ms on CPU. Because it is that fast, rainfall and interventions can be re-scored
interactively, and we keep two predictions — original and modified — under an
identical storm so any difference is attributable to the intervention.

**[1:10–1:50] Intel integration, measured.** ONNX to OpenVINO FP32 IR, latency hint,
CPU. We tuned threads instead of trusting defaults: four threads beat eight, fourteen
and the throughput hint on this i7, and the output is bit-identical to eight threads,
so no number changed. FP16 was generated and rejected because it was slower.
INT8 was not attempted. And the fair comparison: ONNX Runtime was faster than
OpenVINO in our earlier 8-thread run.

**[1:50–2:30] Decision support with disclosed tradeoffs.** At 600 mm and Rs. 50,000,
the search proposes cleaning the drain at (1,0) and relocating residents at (6,0):
Rs. 10,000, 436 residents out of harm, and it reports the largest local depth
increase, 5.4 mm. It rejected a road-raise with the same headline benefit that would
have added 107 mm to a neighbouring tile. Relocation is presented as exposure
reduction, never as flood mitigation.

**[2:30–3:00] Limits and next step.** The 98.85% F1 is agreement with our own
simulator on held-out layouts, not real-world accuracy. V2 training was deliberately
deferred: with one 750-metre footprint and labels that shift with resolution
(0.37 m at 50 m versus 0.63 m at 25 m) and assumed losses, we would be training on an
unstable target. The next milestone is measured data: gauge hyetographs, an outfall
survey, and a measured flood footprint.

## 5-minute pitch

Use `docs/DEMO_SCRIPT.md` verbatim: it is the same five minutes, with exact controls
and the expected numbers on screen for each beat. Timing there is
frame problem (25 s) → stress case (30 s) → threshold effect (25 s) → interventions
(35 s) → before/after dashboard (30 s) → recommendation (40 s) → historical rainfall
honesty beat (25 s) → geography (25 s) → Intel performance (30 s) → reset and close
(25 s).

## Delivery notes

- Say the limitation before a judge asks; it converts a weakness into evidence of
  rigour.
- Never say "accurate", "validated", "real-time" or "prediction of Bengaluru".
- Keep two numbers in your head: 0.140 ms (latency) and 5.872 mm (simulator MAE).
- If the projector crops the window, do not resize: the layout is fixed at
  1280 × 800 and resizing is not supported.
